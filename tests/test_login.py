"""Tests for the browser login page and session cookie."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.app import create_app
from src.storage import Store

USER, PW = "reviewer", "test-password-only"


def make_client(tmp_path):
    store = Store(f"sqlite:///{(tmp_path / 'l.db').as_posix()}")
    return TestClient(create_app(store=store, user=USER, password=PW, use_llm=False)), store


def test_dashboard_redirects_to_login(tmp_path):
    client, store = make_client(tmp_path)
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/login"
    store.close()


def test_login_page_is_public(tmp_path):
    client, store = make_client(tmp_path)
    assert client.get("/login").status_code == 200
    assert client.get("/login.js").status_code == 200
    assert client.get("/login.css").status_code == 200
    store.close()


def test_api_without_login_is_401_without_popup_header(tmp_path):
    client, store = make_client(tmp_path)
    resp = client.get("/api/summary")
    assert resp.status_code == 401
    assert "www-authenticate" not in resp.headers
    store.close()


def test_wrong_password_rejected(tmp_path):
    client, store = make_client(tmp_path)
    resp = client.post("/login", json={"username": USER, "password": "nope"})
    assert resp.status_code == 401
    assert client.get("/api/summary").status_code == 401
    store.close()


def test_login_then_logout(tmp_path):
    client, store = make_client(tmp_path)
    assert client.post("/login", json={"username": USER, "password": PW}).status_code == 200
    assert client.get("/api/summary").status_code == 200
    assert client.get("/", follow_redirects=False).status_code == 200
    client.get("/logout", follow_redirects=False)
    assert client.get("/api/summary").status_code == 401
    store.close()


def test_tampered_cookie_rejected(tmp_path):
    client, store = make_client(tmp_path)
    client.cookies.set("qa_session", "9999999999.not-a-real-signature")
    assert client.get("/api/summary").status_code == 401
    store.close()


def test_basic_header_still_works(tmp_path):
    client, store = make_client(tmp_path)
    assert client.get("/api/summary", auth=(USER, PW)).status_code == 200
    store.close()


def test_dashboard_has_logout_link(tmp_path):
    client, store = make_client(tmp_path)
    client.post("/login", json={"username": USER, "password": PW})
    assert 'href="/logout"' in client.get("/").text
    store.close()


def test_me_requires_login_and_returns_username(tmp_path):
    client, store = make_client(tmp_path)
    assert client.get("/api/me").status_code == 401
    client.post("/login", json={"username": USER, "password": PW})
    resp = client.get("/api/me")
    assert resp.status_code == 200
    assert resp.json() == {"username": USER}
    store.close()


def test_dashboard_has_account_menu(tmp_path):
    client, store = make_client(tmp_path)
    client.post("/login", json={"username": USER, "password": PW})
    page = client.get("/").text
    assert 'id="user-menu-button"' in page
    assert 'href="/logout"' in page
    store.close()


def test_favicon_is_public(tmp_path):
    client, store = make_client(tmp_path)
    resp = client.get("/favicon.svg")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/svg+xml")
    assert client.get("/favicon.ico").status_code == 200
    store.close()


def test_registration_creates_user_with_argon2_hash(tmp_path):
    client, store = make_client(tmp_path)

    response = client.post(
        "/register",
        json={
            "username": "newreviewer",
            "password": "a-secure-password-123",
        },
    )

    assert response.status_code == 201
    assert response.json() == {"status": "created"}

    record = store.get_user_by_username("newreviewer")
    assert record is not None
    assert record["username"] == "newreviewer"
    assert record["password_hash"] != "a-secure-password-123"

    from argon2 import PasswordHasher

    assert PasswordHasher().verify(
        record["password_hash"], "a-secure-password-123"
    )

    store.close()


def test_registered_user_can_log_in(tmp_path):
    client, store = make_client(tmp_path)

    registration = client.post(
        "/register",
        json={
            "username": "newreviewer",
            "password": "a-secure-password-123",
        },
    )
    assert registration.status_code == 201

    login = client.post(
        "/login",
        json={
            "username": "newreviewer",
            "password": "a-secure-password-123",
        },
    )

    assert login.status_code == 200
    assert client.get("/api/summary").status_code == 200

    me = client.get("/api/me")
    assert me.status_code == 200
    assert me.json() == {"username": "newreviewer"}

    store.close()


def test_registered_user_wrong_password_rejected(tmp_path):
    client, store = make_client(tmp_path)

    client.post(
        "/register",
        json={
            "username": "newreviewer",
            "password": "a-secure-password-123",
        },
    )

    response = client.post(
        "/login",
        json={
            "username": "newreviewer",
            "password": "incorrect-password",
        },
    )

    assert response.status_code == 401
    assert client.get("/api/summary").status_code == 401

    store.close()


def test_registration_rejects_duplicate_username_case_insensitively(tmp_path):
    client, store = make_client(tmp_path)

    first = client.post(
        "/register",
        json={
            "username": "newreviewer",
            "password": "a-secure-password-123",
        },
    )

    duplicate = client.post(
        "/register",
        json={
            "username": "NEWREVIEWER",
            "password": "another-secure-password-123",
        },
    )

    assert first.status_code == 201
    assert duplicate.status_code == 409

    store.close()


def test_registration_rejects_admin_username(tmp_path):
    client, store = make_client(tmp_path)

    response = client.post(
        "/register",
        json={
            "username": USER.upper(),
            "password": "a-secure-password-123",
        },
    )

    assert response.status_code == 409

    store.close()


def test_registration_rejects_invalid_username(tmp_path):
    client, store = make_client(tmp_path)

    response = client.post(
        "/register",
        json={
            "username": "ab",
            "password": "a-secure-password-123",
        },
    )

    assert response.status_code == 400

    store.close()


def test_registration_rejects_short_password(tmp_path):
    client, store = make_client(tmp_path)

    response = client.post(
        "/register",
        json={
            "username": "newreviewer",
            "password": "short",
        },
    )

    assert response.status_code == 400

    store.close()


def test_registered_user_can_use_http_basic(tmp_path):
    client, store = make_client(tmp_path)

    client.post(
        "/register",
        json={
            "username": "newreviewer",
            "password": "a-secure-password-123",
        },
    )

    response = client.get(
        "/api/me",
        auth=("newreviewer", "a-secure-password-123"),
    )

    assert response.status_code == 200
    assert response.json() == {"username": "newreviewer"}

    store.close()

def test_registration_page_is_public(tmp_path):
    client, store = make_client(tmp_path)

    page = client.get("/register")
    script = client.get("/register.js")

    assert page.status_code == 200
    assert script.status_code == 200
    assert client.get("/login.css").status_code == 200

    assert 'src="/register.js"' in page.text
    assert 'href="/login.css"' in page.text
    assert 'id="register-form"' in page.text

    store.close()


def test_login_and_registration_pages_link_to_each_other(tmp_path):
    client, store = make_client(tmp_path)

    login_page = client.get("/login").text
    registration_page = client.get("/register").text

    assert 'href="/register"' in login_page
    assert 'href="/login"' in registration_page

    store.close()


def test_registration_page_has_required_fields_and_constraints(tmp_path):
    client, store = make_client(tmp_path)

    page = client.get("/register").text

    assert 'id="username"' in page
    assert 'minlength="3"' in page
    assert 'maxlength="32"' in page
    assert 'id="password"' in page
    assert 'minlength="12"' in page
    assert 'maxlength="128"' in page
    assert 'id="confirm-password"' in page
    assert 'id="error"' in page
    assert 'id="success"' in page

    store.close()


def test_registration_javascript_posts_to_register_endpoint(tmp_path):
    client, store = make_client(tmp_path)

    script = client.get("/register.js").text

    assert 'fetch("/register"' in script
    assert 'method: "POST"' in script
    assert 'JSON.stringify({ username, password })' in script
    assert 'password !== confirmPassword' in script

    store.close()
