"""
storage.py

Saves analysis results (the JSON contract from src/scoring/analysis.py) so the
API and dashboard can list, filter, and reopen them later.

Design: each call is one row. The fields the dashboard filters and sorts on
(status, needs_review, scores, dates) are real columns; the full result is kept
as JSON text in `result_json`, so the contract can grow without schema changes.
SQLAlchemy keeps this portable: SQLite for development, PostgreSQL at
deployment. Set DATABASE_URL and nothing else changes.

DATABASE_URL examples:
    sqlite:///data/calls.db                           (default if unset)
    postgresql+psycopg2://user:pass@host:5432/dbname  (deployment)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    inspect,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.exc import IntegrityError

ROOT = Path(__file__).resolve().parents[1]


class Base(DeclarativeBase):
    pass


class CallRecord(Base):
    __tablename__ = "calls"

    call_id: Mapped[str] = mapped_column(String(255), primary_key=True)

    # Tenant ownership. Nullable initially so existing records can be migrated.
    workspace_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    uploaded_by: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_file: Mapped[str] = mapped_column(Text, default="")
    analyzed_at: Mapped[str | None] = mapped_column(String(40), index=True, nullable=True)
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    review_reasons: Mapped[str] = mapped_column(Text, default="[]")  # JSON list
    compliance_status: Mapped[str | None] = mapped_column(String(10), index=True, nullable=True)
    compliance_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tone_flag: Mapped[str | None] = mapped_column(String(15), nullable=True)
    tone_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_json: Mapped[str] = mapped_column(Text)  # the full contract


class UserRecord(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(80), nullable=False)
    username_normalized: Mapped[str] = mapped_column(
        String(80), unique=True, index=True, nullable=False
    )
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)


class WorkspaceRecord(Base):
    __tablename__ = "workspaces"
    __table_args__ = (
        UniqueConstraint("owner_username", name="uq_workspace_owner_username"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    workspace_type: Mapped[str] = mapped_column(String(20), nullable=False)
    owner_user_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    owner_username: Mapped[str | None] = mapped_column(String(80), nullable=True)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)


class WorkspaceMemberRecord(Base):
    __tablename__ = "workspace_members"
    __table_args__ = (
        UniqueConstraint(
            "workspace_id",
            "user_id",
            name="uq_workspace_member",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    user_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(30), nullable=False, default="owner")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)


def default_url(load_env: bool = True) -> str:
    """DATABASE_URL if set (env or .env file), otherwise a local SQLite file."""
    if load_env:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    path = ROOT / "data" / "calls.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path.as_posix()}"


def _record_from_result(result: dict) -> CallRecord:
    call_id = result.get("call_id")
    if not isinstance(call_id, str) or not call_id.strip():
        raise ValueError("Cannot store a result without a call_id.")
    compliance = result.get("compliance") or {}
    tone = result.get("tone") or {}
    return CallRecord(
        call_id=call_id,
        source_file=result.get("source_file", ""),
        analyzed_at=result.get("analyzed_at"),
        needs_review=bool(result.get("needs_review", False)),
        review_reasons=json.dumps(result.get("review_reasons", [])),
        compliance_status=compliance.get("status"),
        compliance_score=compliance.get("score"),
        tone_flag=tone.get("flag"),
        tone_score=tone.get("score"),
        error=result.get("error"),
        result_json=json.dumps(result, ensure_ascii=False),
    )


def _combined(compliance_score, tone_score):
    if compliance_score is None:
        return None
    from src.scoring.analysis import combined_score

    return combined_score(compliance_score, tone_score)


def _summary_row(rec: CallRecord) -> dict:
    """Lightweight row for list views: no transcript, no per-rule detail."""
    return {
        "call_id": rec.call_id,
        "source_file": rec.source_file,
        "analyzed_at": rec.analyzed_at,
        "needs_review": rec.needs_review,
        "review_reasons": json.loads(rec.review_reasons),
        "compliance_status": rec.compliance_status,
        "compliance_score": rec.compliance_score,
        "tone_flag": rec.tone_flag,
        "tone_score": rec.tone_score,
        "combined_score": _combined(rec.compliance_score, rec.tone_score),
        "error": rec.error,
    }


class Store:
    def __init__(self, url: str | None = None):
        self.url = url or default_url()
        kwargs = {}

        if self.url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}

        self.engine = create_engine(self.url, **kwargs)

        # Create missing tables without dropping or replacing existing data.
        Base.metadata.create_all(self.engine)

        # Add ownership columns to databases created before workspaces existed.
        self._migrate_workspace_columns()

    def _migrate_workspace_columns(self) -> None:
        """Safely add workspace ownership columns to existing calls tables."""

        dialect = self.engine.dialect.name

        if dialect == "sqlite":
            # Acquire SQLite's write lock before inspecting the schema.
            # This prevents two app instances from both attempting the
            # same ALTER TABLE operation at startup.
            with self.engine.connect() as connection:
                connection.exec_driver_sql("BEGIN IMMEDIATE")
                try:
                    existing_columns = {
                        column["name"]
                        for column in inspect(connection).get_columns("calls")
                    }

                    if "workspace_id" not in existing_columns:
                        connection.execute(
                            text(
                                "ALTER TABLE calls "
                                "ADD COLUMN workspace_id INTEGER"
                            )
                        )

                    if "uploaded_by" not in existing_columns:
                        connection.execute(
                            text(
                                "ALTER TABLE calls "
                                "ADD COLUMN uploaded_by INTEGER"
                            )
                        )

                    connection.commit()
                except Exception:
                    connection.rollback()
                    raise

        elif dialect == "postgresql":
            # PostgreSQL supports IF NOT EXISTS, making repeated startup
            # migrations safe when multiple instances start together.
            with self.engine.begin() as connection:
                connection.execute(
                    text(
                        "ALTER TABLE calls "
                        "ADD COLUMN IF NOT EXISTS workspace_id INTEGER"
                    )
                )
                connection.execute(
                    text(
                        "ALTER TABLE calls "
                        "ADD COLUMN IF NOT EXISTS uploaded_by INTEGER"
                    )
                )

        else:
            # Fallback for other SQLAlchemy-supported database dialects.
            with self.engine.begin() as connection:
                existing_columns = {
                    column["name"]
                    for column in inspect(connection).get_columns("calls")
                }

                if "workspace_id" not in existing_columns:
                    connection.execute(
                        text(
                            "ALTER TABLE calls "
                            "ADD COLUMN workspace_id INTEGER"
                        )
                    )

                if "uploaded_by" not in existing_columns:
                    connection.execute(
                        text(
                            "ALTER TABLE calls "
                            "ADD COLUMN uploaded_by INTEGER"
                        )
                    )

    @property
    def safe_url(self) -> str:
        """The URL with any password hidden, safe to print."""
        return self.engine.url.render_as_string(hide_password=True)

    def close(self) -> None:
        self.engine.dispose()

    def save(self, result: dict) -> None:
        """Insert a result, or replace the stored one with the same call_id."""
        self.save_many([result])

    def save_many(self, results: list[dict]) -> None:
        records = [_record_from_result(r) for r in results]  # validate everything first
        with Session(self.engine) as session, session.begin():
            for rec in records:
                session.merge(rec)

    def get(self, call_id: str) -> dict | None:
        """The full stored result (including transcript), or None."""
        with Session(self.engine) as session:
            rec = session.get(CallRecord, call_id)
            if rec is None:
                return None
            result = json.loads(rec.result_json)
            if "error" not in result and "combined_score" not in result:
                result["combined_score"] = _combined(rec.compliance_score, rec.tone_score)
            return result

    def list(
        self,
        needs_review: bool | None = None,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        """Summary rows, newest first, optionally filtered."""
        query = select(CallRecord)
        if needs_review is not None:
            query = query.where(CallRecord.needs_review == needs_review)
        if status is not None:
            query = query.where(CallRecord.compliance_status == status)
        query = query.order_by(CallRecord.analyzed_at.desc(), CallRecord.call_id)
        query = query.limit(limit).offset(offset)
        with Session(self.engine) as session:
            return [_summary_row(rec) for rec in session.scalars(query)]

    def delete(self, call_id: str) -> bool:
        with Session(self.engine) as session, session.begin():
            rec = session.get(CallRecord, call_id)
            if rec is None:
                return False
            session.delete(rec)
            return True

    def summary(self) -> dict:
        """Headline numbers for a dashboard header."""
        with Session(self.engine) as session:
            rows = list(session.scalars(select(CallRecord)))
        analyzed = [r for r in rows if r.error is None]
        by_status = {"PASS": 0, "REVIEW": 0, "FAIL": 0}
        for r in analyzed:
            if r.compliance_status in by_status:
                by_status[r.compliance_status] += 1
        return {
            "total": len(rows),
            "analyzed": len(analyzed),
            "errors": len(rows) - len(analyzed),
            "by_status": by_status,
            "needs_review": sum(r.needs_review for r in analyzed),
            "tone_review": sum(r.tone_flag == "REVIEW" for r in analyzed),


        }

    def create_user(
        self,
        username: str,
        username_normalized: str,
        password_hash: str,
    ) -> bool:
        """Create a user and their private workspace in one transaction."""

        now = datetime.now(timezone.utc).isoformat()

        try:
            with Session(self.engine) as session, session.begin():
                user = UserRecord(
                    username=username,
                    username_normalized=username_normalized,
                    password_hash=password_hash,
                    created_at=now,
                )
                session.add(user)
                session.flush()

                workspace = WorkspaceRecord(
                    name=f"{username}'s Workspace",
                    workspace_type="personal",
                    owner_user_id=user.id,
                    owner_username=None,
                    created_at=now,
                )
                session.add(workspace)
                session.flush()

                session.add(
                    WorkspaceMemberRecord(
                        workspace_id=workspace.id,
                        user_id=user.id,
                        role="owner",
                        created_at=now,
                    )
                )

            return True

        except IntegrityError:
            return False

    def get_user_by_username(self, username_normalized: str) -> dict | None:
        """Find a user by normalized username for authentication."""
        with Session(self.engine) as session:
            record = session.scalar(
                select(UserRecord).where(
                    UserRecord.username_normalized == username_normalized
                )
            )

            if record is None:
                return None

            return {
                "id": record.id,
                "username": record.username,
                "username_normalized": record.username_normalized,
                "password_hash": record.password_hash,
                "created_at": record.created_at,
            }

    def get_workspace_for_user(self, user_id: int) -> dict | None:
        """Return the workspace and role associated with a user."""

        with Session(self.engine) as session:
            statement = (
                select(WorkspaceRecord, WorkspaceMemberRecord.role)
                .join(
                    WorkspaceMemberRecord,
                    WorkspaceMemberRecord.workspace_id == WorkspaceRecord.id,
                )
                .where(WorkspaceMemberRecord.user_id == user_id)
                .order_by(WorkspaceRecord.id)
            )

            row = session.execute(statement).first()

            if row is None:
                return None

            workspace, role = row

            return {
                "id": workspace.id,
                "name": workspace.name,
                "workspace_type": workspace.workspace_type,
                "role": role,
            }

    def get_or_create_admin_workspace(
        self,
        admin_username: str,
    ) -> int:
        """Get or create the workspace for the configured admin account."""

        normalized = admin_username.strip().casefold()

        try:
            with Session(self.engine) as session, session.begin():
                workspace = session.execute(
                    select(WorkspaceRecord).where(
                        WorkspaceRecord.owner_username == normalized
                    )
                ).scalar_one_or_none()

                if workspace is None:
                    workspace = WorkspaceRecord(
                        name="Violet AI Admin Workspace",
                        workspace_type="enterprise",
                        owner_user_id=None,
                        owner_username=normalized,
                        created_at=datetime.now(timezone.utc).isoformat(),
                    )
                    session.add(workspace)
                    session.flush()

                return workspace.id

        except IntegrityError:
            # Another app instance may have created this workspace first.
            # Recover by retrieving the row protected by the unique constraint.
            with Session(self.engine) as session:
                workspace = session.execute(
                    select(WorkspaceRecord).where(
                        WorkspaceRecord.owner_username == normalized
                    )
                ).scalar_one_or_none()

                if workspace is None:
                    raise

                return workspace.id

    def assign_legacy_calls_to_workspace(self, workspace_id: int) -> int:
        """Assign previously unowned calls to the configured admin workspace."""

        with Session(self.engine) as session, session.begin():
            statement = (
                select(CallRecord)
                .where(CallRecord.workspace_id.is_(None))
            )

            records = session.scalars(statement).all()

            for record in records:
                record.workspace_id = workspace_id

            return len(records)

    def save_to_workspace(
        self,
        result: dict,
        workspace_id: int,
        uploaded_by: int | None = None,
    ) -> None:
        """Save a call and associate it with a workspace."""

        record = _record_from_result(result)
        record.workspace_id = workspace_id
        record.uploaded_by = uploaded_by

        with Session(self.engine) as session, session.begin():
            existing = session.get(CallRecord, record.call_id)

            # A globally unique call ID must never allow another workspace's
            # existing record to be overwritten.
            if existing is not None and existing.workspace_id not in (
                None,
                workspace_id,
            ):
                raise ValueError("Call belongs to another workspace.")

            session.merge(record)

    def list_in_workspace(
        self,
        workspace_id: int,
        needs_review: bool | None = None,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        """List only calls belonging to the requested workspace."""

        query = select(CallRecord).where(
            CallRecord.workspace_id == workspace_id
        )

        if needs_review is not None:
            query = query.where(CallRecord.needs_review == needs_review)

        if status is not None:
            query = query.where(CallRecord.compliance_status == status)

        query = (
            query.order_by(
                CallRecord.analyzed_at.desc(),
                CallRecord.call_id,
            )
            .limit(limit)
            .offset(offset)
        )

        with Session(self.engine) as session:
            return [
                _summary_row(record)
                for record in session.scalars(query)
            ]

    def get_in_workspace(
        self,
        call_id: str,
        workspace_id: int,
    ) -> dict | None:
        """Retrieve a full call only if it belongs to the workspace."""

        with Session(self.engine) as session:
            record = session.scalar(
                select(CallRecord).where(
                    CallRecord.call_id == call_id,
                    CallRecord.workspace_id == workspace_id,
                )
            )

            if record is None:
                return None

            result = json.loads(record.result_json)

            if "error" not in result and "combined_score" not in result:
                result["combined_score"] = _combined(
                    record.compliance_score,
                    record.tone_score,
                )

            return result

    def delete_in_workspace(
        self,
        call_id: str,
        workspace_id: int,
    ) -> bool:
        """Delete a call only when it belongs to the workspace."""

        with Session(self.engine) as session, session.begin():
            record = session.scalar(
                select(CallRecord).where(
                    CallRecord.call_id == call_id,
                    CallRecord.workspace_id == workspace_id,
                )
            )

            if record is None:
                return False

            session.delete(record)
            return True

    def summary_for_workspace(self, workspace_id: int) -> dict:
        """Calculate dashboard metrics using only workspace-owned calls."""

        with Session(self.engine) as session:
            rows = list(
                session.scalars(
                    select(CallRecord).where(
                        CallRecord.workspace_id == workspace_id
                    )
                )
            )

        analyzed = [record for record in rows if record.error is None]

        by_status = {"PASS": 0, "REVIEW": 0, "FAIL": 0}

        for record in analyzed:
            if record.compliance_status in by_status:
                by_status[record.compliance_status] += 1

        return {
            "total": len(rows),
            "analyzed": len(analyzed),
            "errors": len(rows) - len(analyzed),
            "by_status": by_status,
            "needs_review": sum(
                record.needs_review for record in analyzed
            ),
            "tone_review": sum(
                record.tone_flag == "REVIEW" for record in analyzed
            ),
        }
