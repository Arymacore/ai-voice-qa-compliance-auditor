"""
app.py

FastAPI backend: serves stored analysis results and analyzes newly uploaded calls.

Run locally (from the project root):
    python -m uvicorn src.api.app:create_app --factory --reload

Configuration (environment variables or the .env file):
    DASHBOARD_USER, DASHBOARD_PASSWORD   REQUIRED. The app refuses to start without
                                         them (secure by default).
    DATABASE_URL                         optional; defaults to a local SQLite file
    OPENAI_API_KEY                       optional; without it uploads use regex only
    ENABLE_API_DOCS=1                    optional; turns on /docs (off by default)

Endpoints (everything except /api/health requires HTTP Basic login):
    GET    /api/health                   liveness check, no login needed
    GET    /api/summary                  headline counts
    GET    /api/calls                    list; filters: needs_review, status, limit, offset
    GET    /api/calls/{call_id}          one full result, including the transcript
    POST   /api/calls/analyze            upload a call file, analyze it, store it
    DELETE /api/calls/{call_id}          remove a stored call

Note: HTTP Basic sends the password with every request, so it must only be used
over HTTPS once deployed (the cloud load balancer provides this).
"""

import hashlib
import hmac
import logging
import os
import re
import secrets
import tempfile
import time
import uuid
from pathlib import Path
from collections import deque
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel

from src.ingestion.file_validator import (
    MAX_FILE_SIZE_BYTES,
    SUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_TEXT_EXTENSIONS,
)
from src.ingestion.pipeline import IngestionError
from src.scoring.analysis import analyze_call
from src.storage import Store

import base64

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError


logger = logging.getLogger(__name__)

_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")

# Uploads call a paid API, so cap how many can be analyzed per hour.
UPLOADS_PER_HOUR = int(os.environ.get("UPLOADS_PER_HOUR", "20"))

# Browser sign-in: a signed cookie that lasts this many hours.
SESSION_SECONDS = int(os.environ.get("SESSION_HOURS", "8")) * 3600
SESSION_COOKIE = "qa_session"


class LoginBody(BaseModel):
    username: str
    password: str


class RegisterBody(BaseModel):
    username: str
    password: str

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#a78bfa"/><stop offset="1" stop-color="#6d28d9"/>'
    '</linearGradient></defs>'
    '<rect width="64" height="64" rx="16" fill="url(#g)"/>'
    '<path d="M32 12 L37 27 L52 32 L37 37 L32 52 L27 37 L12 32 L27 27 Z" fill="#fff"/>'
    '</svg>'
)

# Sent on every response. The dashboard loads only its own script and stylesheet,
# so scripts, styles, and connections are restricted to this origin; the page
# cannot be framed, and API responses (which contain transcripts) are never cached.
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def _clean_filename(filename: str | None) -> tuple[str, str]:
    """Return a safe (stem, extension) from a client-supplied filename.

    The client controls this string, so drop any directory parts and every
    character outside a small safe set before it is used anywhere.
    """
    name = Path((filename or "").replace("\\", "/")).name
    stem = _UNSAFE_NAME_CHARS.sub("_", Path(name).stem).strip("._")[:60] or "upload"
    return stem, Path(name).suffix.lower()


def create_app(
    store: Store | None = None,
    user: str | None = None,
    password: str | None = None,
    use_llm: bool = True,
    llm_client=None,
    enable_docs: bool | None = None,
) -> FastAPI:
    using_environment_credentials = user is None and password is None

    if using_environment_credentials:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

        user = os.environ.get("DASHBOARD_USER")
        password = os.environ.get("DASHBOARD_PASSWORD")
    if not user or not password:
        raise RuntimeError(
            "DASHBOARD_USER and DASHBOARD_PASSWORD must both be set (in .env or the "
            "environment). The app will not start without a login configured."
        )
    if enable_docs is None:
        enable_docs = os.environ.get("ENABLE_API_DOCS") == "1"

    store = store or Store()

    # The configured shared account owns the legacy/admin workspace.
    # Existing calls without a workspace are assigned here once.
    admin_workspace_id = store.get_or_create_admin_workspace(user)
    store.assign_legacy_calls_to_workspace(admin_workspace_id)

    app = FastAPI(
        title="AI Voice QA & Compliance Auditor",
        version="0.3.0",
        docs_url="/docs" if enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if enable_docs else None,
    )
    # auto_error=False: a missing Basic header must not trigger the browser popup.
    basic = HTTPBasic(auto_error=False)

    # Use an independent secret for signing browser sessions.
    # Explicitly configured test instances retain the legacy fallback.
    legacy_session_key = hashlib.sha256(
        b"qa-session|" + password.encode()
    ).digest()

    configured_session_secret = os.environ.get("SESSION_SECRET")

    if using_environment_credentials and not configured_session_secret:
        raise RuntimeError(
            "SESSION_SECRET must be set when using environment-based credentials."
        )

    if configured_session_secret and len(configured_session_secret) < 32:
        raise RuntimeError(
            "SESSION_SECRET must contain at least 32 characters."
        )

    session_key = (
        hashlib.sha256(configured_session_secret.encode()).digest()
        if configured_session_secret
        else legacy_session_key
    )

    # Verify old cookies during the transition, but sign all new cookies
    # with the independent SESSION_SECRET.
    session_verification_keys = (
        (session_key,)
        if session_key == legacy_session_key
        else (session_key, legacy_session_key)
    )
    password_hasher = PasswordHasher()

    def normalize_username(value: str) -> str:
        return value.strip().casefold()

    def authenticate_credentials(
        given_user: str,
        given_password: str,
    ) -> str | None:
        """Authenticate the configured admin or a registered user."""

        # Preserve the existing configured admin account.
        user_ok = secrets.compare_digest(
            given_user.encode(), user.encode()
        )
        pass_ok = secrets.compare_digest(
            given_password.encode(), password.encode()
        )

        if user_ok and pass_ok:
            return user

        # Check registered accounts.
        normalized = normalize_username(given_user)
        record = store.get_user_by_username(normalized)

        if record is None:
            return None

        try:
            password_hasher.verify(
                record["password_hash"], given_password
            )
        except (
            VerifyMismatchError,
            VerificationError,
            InvalidHashError,
        ):
            return None

        return record["username"]

    def make_session(username: str) -> str:
        """Create a signed session containing the authenticated username."""
        expires = str(int(time.time()) + SESSION_SECONDS)
        payload_text = f"{username}\n{expires}"
        payload = base64.urlsafe_b64encode(
            payload_text.encode()
        ).decode().rstrip("=")

        sig = hmac.new(
            session_key, payload.encode(), hashlib.sha256
        ).hexdigest()

        return f"{payload}.{sig}"

    def session_username(token: str | None) -> str | None:
        """Return the session username if the signed cookie is valid."""

        if not token or "." not in token:
            return None

        payload, _, sig = token.partition(".")
        signature_valid = False

        for key in session_verification_keys:
            expected = hmac.new(
                key, payload.encode(), hashlib.sha256
            ).hexdigest()

            signature_valid |= hmac.compare_digest(sig, expected)

        if not signature_valid:
            return None

        # Backward compatibility: old sessions contained only the
        # expiration timestamp and represented the configured admin.
        if payload.isdigit():
            return user if int(payload) > time.time() else None

        try:
            padded = payload + "=" * (-len(payload) % 4)
            decoded = base64.urlsafe_b64decode(padded).decode()
            username, expires = decoded.rsplit("\n", 1)

            if not username or not expires.isdigit():
                return None

            if int(expires) <= time.time():
                return None

            return username
        except (ValueError, UnicodeDecodeError):
            return None

    def get_current_username(
        request: Request,
        credentials: HTTPBasicCredentials | None,
    ) -> str | None:
        """Resolve the current identity from a session or HTTP Basic."""

        cookie_username = session_username(
            request.cookies.get(SESSION_COOKIE)
        )
        if cookie_username is not None:
            return cookie_username

        if credentials is not None:
            return authenticate_credentials(
                credentials.username, credentials.password
            )

        return None

    def is_authed(
        request: Request,
        credentials: HTTPBasicCredentials | None,
    ) -> bool:
        return get_current_username(request, credentials) is not None

    def require_login(
        request: Request,
        credentials: Annotated[
            HTTPBasicCredentials | None, Depends(basic)
        ],
    ) -> None:
        if not is_authed(request, credentials):
            raise HTTPException(status_code=401, detail="Not signed in.")

    def get_workspace_context(
        request: Request,
        credentials: Annotated[
            HTTPBasicCredentials | None, Depends(basic)
        ],
    ) -> dict:
        """
        Resolve the authenticated identity to a workspace.

        Workspace IDs are never accepted from the client.
        """
        username = get_current_username(request, credentials)

        if username is None:
            raise HTTPException(status_code=401, detail="Not signed in.")

        normalized = normalize_username(username)

        # The configured shared account always uses the admin workspace.
        if normalized == normalize_username(user):
            return {
                "username": user,
                "user_id": None,
                "workspace_id": admin_workspace_id,
                "role": "admin",
            }

        # Registered users must have a valid account and workspace membership.
        record = store.get_user_by_username(normalized)

        if record is None:
            raise HTTPException(status_code=401, detail="Account not found.")

        workspace = store.get_workspace_for_user(record["id"])

        if workspace is None:
            logger.error(
                "User %s has no workspace membership.",
                normalized,
            )
            raise HTTPException(
                status_code=403,
                detail="No workspace is assigned to this account.",
            )

        return {
            "username": record["username"],
            "user_id": record["id"],
            "workspace_id": workspace["id"],
            "role": workspace["role"],
        }

    def require_page_login(
        request: Request,
        credentials: Annotated[
            HTTPBasicCredentials | None, Depends(basic)
        ],
    ) -> None:
        if not is_authed(request, credentials):
            raise HTTPException(
                status_code=303,
                headers={"Location": "/login"},
            )


    api = APIRouter(prefix="/api", dependencies=[Depends(require_login)])

    upload_times: deque = deque()

    def limit_uploads() -> None:
        now = time.monotonic()
        while upload_times and now - upload_times[0] > 3600:
            upload_times.popleft()
        if len(upload_times) >= UPLOADS_PER_HOUR:
            raise HTTPException(status_code=429, detail="Upload limit reached. Try again later.")
        upload_times.append(now)

    @app.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers[name] = value
        return response

    def page(filename: str, media_type: str):
        return FileResponse(DASHBOARD_DIR / filename, media_type=media_type)

    @app.get("/", include_in_schema=False, dependencies=[Depends(require_page_login)])
    def dashboard_page():
        return page("index.html", "text/html")

    @app.get("/dashboard.css", include_in_schema=False, dependencies=[Depends(require_page_login)])
    def dashboard_css():
        return page("dashboard.css", "text/css")

    @app.get("/dashboard.js", include_in_schema=False, dependencies=[Depends(require_page_login)])
    def dashboard_js():
        return page("dashboard.js", "text/javascript")

    @app.get("/favicon.svg", include_in_schema=False)
    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(content=FAVICON_SVG, media_type="image/svg+xml")

    @app.get("/login", include_in_schema=False)
    def login_page():
        return page("login.html", "text/html")

    @app.get("/login.css", include_in_schema=False)
    def login_css():
        return page("login.css", "text/css")

    @app.get("/login.js", include_in_schema=False)
    def login_js():
        return page("login.js", "text/javascript")

    @app.get("/register", include_in_schema=False)
    def register_page():
        return page("register.html", "text/html")

    @app.get("/register.js", include_in_schema=False)
    def register_js():
        return page("register.js", "text/javascript")

    @app.post("/register", status_code=201, include_in_schema=False)
    def register(body: RegisterBody):
        username = body.username.strip()
        normalized = normalize_username(username)

        if not re.fullmatch(r"[A-Za-z0-9._-]{3,32}", username):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Username must be 3-32 characters and contain only "
                    "letters, numbers, periods, underscores, or hyphens."
                ),
            )

        if normalized == normalize_username(user):
            raise HTTPException(
                status_code=409,
                detail="That username is reserved.",
            )

        if len(body.password) < 12 or len(body.password) > 128:
            raise HTTPException(
                status_code=400,
                detail="Password must be between 12 and 128 characters.",
            )

        password_hash = password_hasher.hash(body.password)

        created = store.create_user(
            username=username,
            username_normalized=normalized,
            password_hash=password_hash,
        )

        if not created:
            raise HTTPException(
                status_code=409,
                detail="That username is already registered.",
            )

        return {"status": "created"}

    @app.post("/login", include_in_schema=False)
    def login(body: LoginBody, request: Request, response: Response):
        authenticated_username = authenticate_credentials(
            body.username, body.password
        )

        if authenticated_username is None:
            raise HTTPException(
                status_code=401,
                detail="Incorrect username or password.",
            )

        secure = (
            request.headers.get("x-forwarded-proto", request.url.scheme)
            == "https"
        )

        response.set_cookie(
            SESSION_COOKIE,
            make_session(authenticated_username),
            max_age=SESSION_SECONDS,
            httponly=True,
            samesite="strict",
            secure=secure,
        )

        return {"status": "ok"}

    @app.get("/logout", include_in_schema=False)
    def logout():
        redirect = RedirectResponse("/login", status_code=303)
        redirect.delete_cookie(SESSION_COOKIE)
        return redirect

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @api.get("/me")
    def me(
        request: Request,
        credentials: Annotated[
            HTTPBasicCredentials | None, Depends(basic)
        ],
    ):
        username = get_current_username(request, credentials)
        return {"username": username}

    @api.get("/summary")
    def summary(
        context: Annotated[dict, Depends(get_workspace_context)],
    ):
        return store.summary_for_workspace(context["workspace_id"])

    @api.get("/calls")
    def list_calls(
        context: Annotated[dict, Depends(get_workspace_context)],
        needs_review: bool | None = None,
        status_filter: Annotated[
            str | None, Query(alias="status", pattern="^(PASS|REVIEW|FAIL)$")
        ] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return store.list_in_workspace(
            context["workspace_id"],
            needs_review=needs_review,
            status=status_filter,
            limit=limit,
            offset=offset,
        )

    @api.get("/calls/{call_id}")
    def get_call(
        call_id: str,
        context: Annotated[dict, Depends(get_workspace_context)],
    ):
        result = store.get_in_workspace(
            call_id,
            context["workspace_id"],
        )
        if result is None:
            raise HTTPException(status_code=404, detail="Call not found.")
        return result

    @api.delete("/calls/{call_id}", status_code=204)
    def delete_call(
        call_id: str,
        context: Annotated[dict, Depends(get_workspace_context)],
    ):
        if not store.delete_in_workspace(
            call_id,
            context["workspace_id"],
        ):
            raise HTTPException(status_code=404, detail="Call not found.")
        return Response(status_code=204)

    @api.post(
        "/calls/analyze",
        status_code=201,
        dependencies=[Depends(limit_uploads)],
    )
    def analyze_upload(
        file: UploadFile,
        context: Annotated[dict, Depends(get_workspace_context)],
    ):
        stem, ext = _clean_filename(file.filename)
        supported = SUPPORTED_AUDIO_EXTENSIONS | SUPPORTED_TEXT_EXTENSIONS

        if ext not in supported:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{ext}'. Supported: {sorted(supported)}",
            )

        data = file.file.read(MAX_FILE_SIZE_BYTES + 1)

        if len(data) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(status_code=413, detail="File is too large.")

        # A random suffix keeps repeat uploads of the same name from overwriting each other.
        call_id = f"{stem}-{uuid.uuid4().hex[:6]}"

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{call_id}{ext}"
            path.write_bytes(data)

            try:
                result = analyze_call(
                    path,
                    use_llm=use_llm,
                    llm_client=llm_client,
                )
            except IngestionError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            except UnicodeDecodeError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="File is not valid UTF-8 text.",
                ) from exc
            except Exception as exc:
                logger.exception("Analysis failed for upload %s", call_id)
                raise HTTPException(status_code=500, detail="Analysis failed.") from exc

        result["source_file"] = f"{stem}{ext}"

        store.save_to_workspace(
            result,
            workspace_id=context["workspace_id"],
            uploaded_by=context["user_id"],
        )

        return result

    app.include_router(api)
    return app
