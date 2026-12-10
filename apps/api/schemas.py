"""Pydantic request/response models for the HTTP API (shapes from the Run B contract §4)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

DisplayName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30)
]


class Health(BaseModel):
    status: str
    catalog_size: int
    catalog_version: str
    deck_policy: str


class UserCreate(BaseModel):
    display_name: DisplayName


class UserOut(BaseModel):
    user_id: int
    display_name: str
    onboarding_done: bool


class Counts(BaseModel):
    liked: int
    disliked: int
    meh: int
    superstar: int
    watchlist: int
    rated: int


class UserDetail(UserOut):
    counts: Counts


class Card(BaseModel):
    movie_id: int
    title: str
    year: int | None
    runtime: int | None
    genres: list[str]
    director: str | None
    overview: str | None
    cast: list[str]
    poster_url: str | None


class DeckCard(Card):
    impression_id: str


class DeckResponse(BaseModel):
    cards: list[DeckCard]


class GenreCount(BaseModel):
    genre: str
    count: int


class OnboardingResponse(BaseModel):
    total: int
    resolved: int
    done: bool
    cards: list[DeckCard]
    liked_genres: list[GenreCount]


class OnboardingComplete(BaseModel):
    onboarding_done: bool


class StateOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    action: str
    event_id: str
    seen: str
    preference: str
    on_watchlist: bool
    superstar: bool
    updated_at: datetime


class ListItem(Card):
    state: StateOut


class ListResponse(BaseModel):
    items: list[ListItem]


class EventIn(BaseModel):
    event_id: str = Field(min_length=1, max_length=100)
    movie_id: int
    action: str
    client_ts: datetime
    impression_id: str | None = None
    supersedes_event_id: str | None = None


class EventBatch(BaseModel):
    events: list[EventIn] = Field(max_length=500)


class RejectedEvent(BaseModel):
    event_id: str
    reason: str


class EventsResponse(BaseModel):
    accepted: list[str]
    duplicates: list[str]
    rejected: list[RejectedEvent]


class WatchedRequest(BaseModel):
    """Resolve a watchlist film: `rating` (new clients) or legacy `liked`, exactly one."""

    rating: Literal["superstar", "like", "meh", "dislike"] | None = None
    liked: bool | None = None
    event_id: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def _exactly_one_rating(self) -> Self:
        if (self.rating is None) == (self.liked is None):
            raise ValueError("give exactly one of rating or liked")
        return self

    @property
    def action(self) -> str:
        if self.rating is not None:
            return f"watched_{self.rating}"
        return "watched_like" if self.liked else "watched_dislike"


class WatchlistResult(BaseModel):
    event_id: str
    state: StateOut | None
