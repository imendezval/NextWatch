"""SQLAlchemy 2.0 typed models. All datetimes are stored as UTC and returned as aware UTC."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Dialect,
    ForeignKey,
    Index,
    MetaData,
    String,
    TypeDecorator,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class UTCDateTime(TypeDecorator[datetime]):
    """Timezone-aware datetime that is persisted in UTC (SQLite drops tzinfo otherwise)."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(
        self, value: datetime | None, dialect: Dialect
    ) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError(
                "naive datetime passed to a UTC column; use an aware datetime"
            )
        return value.astimezone(UTC)

    def process_result_value(
        self, value: datetime | None, dialect: Dialect
    ) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class User(Base):
    __tablename__ = "users"
    __table_args__ = {"sqlite_autoincrement": True}

    user_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    display_name: Mapped[str] = mapped_column(String)
    name_key: Mapped[str] = mapped_column(String, unique=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime)
    onboarded_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)


class Impression(Base):
    __tablename__ = "impressions"
    __table_args__ = (Index("ix_impressions_user_id_movie_id", "user_id", "movie_id"),)

    impression_id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.user_id"))
    movie_id: Mapped[int]
    shown_at: Mapped[datetime] = mapped_column(UTCDateTime)
    position: Mapped[int]
    source: Mapped[str] = mapped_column(String)
    score: Mapped[float | None] = mapped_column(nullable=True)
    policy_version: Mapped[str] = mapped_column(String)


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (
        Index("ix_events_user_id_movie_id", "user_id", "movie_id"),
        {"sqlite_autoincrement": True},
    )

    seq: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String, unique=True)
    impression_id: Mapped[str | None] = mapped_column(
        ForeignKey("impressions.impression_id"), nullable=True
    )
    user_id: Mapped[int] = mapped_column(ForeignKey("users.user_id"))
    movie_id: Mapped[int]
    action: Mapped[str] = mapped_column(String)
    client_ts: Mapped[datetime] = mapped_column(UTCDateTime)
    server_ts: Mapped[datetime] = mapped_column(UTCDateTime)
    supersedes_event_id: Mapped[str | None] = mapped_column(String, nullable=True)


class UserItemState(Base):
    __tablename__ = "user_item_state"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.user_id"), primary_key=True)
    movie_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    seen: Mapped[str] = mapped_column(String)
    preference: Mapped[str] = mapped_column(String)
    on_watchlist: Mapped[bool]
    superstar: Mapped[bool] = mapped_column(Boolean, default=False)
    skip_count: Mapped[int]
    last_skip_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    last_shown_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    action: Mapped[str] = mapped_column(String)
    event_id: Mapped[str] = mapped_column(String)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime)


class UserProfile(Base):
    __tablename__ = "user_profiles"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.user_id"), primary_key=True)
    profile_version: Mapped[str] = mapped_column(String)
    vectors: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime)
