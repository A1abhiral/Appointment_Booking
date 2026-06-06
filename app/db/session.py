from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings


def _build_engine():
    """Create the async engine lazily (avoids module-level Settings load)."""
    return create_async_engine(
        get_settings().DATABASE_URL,
        echo=False,
        future=True,
    )


class _LazyEngine:

    def __init__(self):
        self._engine = None

    def __call__(self):
        if self._engine is None:
            self._engine = _build_engine()
        return self._engine


_lazy = _LazyEngine()


def get_engine():
    """Return the async engine singleton (created on first call)."""
    return _lazy()


def get_session_factory():
    """Return an ``async_sessionmaker`` bound to the current engine."""
    return async_sessionmaker(
        bind=get_engine(),
        class_=AsyncSession,
        expire_on_commit=False,
    )


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""
