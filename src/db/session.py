"""Async SQLAlchemy engine + session factory.

Usage in FastAPI routes:

    from fastapi import Depends
    from src.db.session import get_session

    @router.get("/things")
    async def list_things(session: AsyncSession = Depends(get_session)):
        ...

Usage in workers (no FastAPI):

    async with session_scope() as session:
        ...
"""
from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.config import get_settings

_settings = get_settings()

# ── Engine ───────────────────────────────────────────────────────────
# Tuned for a small-to-medium app. Bump pool_size if you start seeing
# "QueuePool limit of size 5 overflow 10" warnings under load.
engine = create_async_engine(
    _settings.database_url,
    echo=False,                  # flip to True for query-level debugging
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,          # cheap check; survives Postgres restarts / Neon idle timeouts
    pool_recycle=1800,           # recycle connections every 30 min
)

# ── Session factory ──────────────────────────────────────────────────
SessionLocal = async_sessionmaker(
    bind=engine,
    expire_on_commit=False,      # keep ORM objects usable after commit
    class_=AsyncSession,
)


# ── FastAPI dependency ───────────────────────────────────────────────
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield a session per request. Auto-rollback on exception, auto-close always."""
    async with SessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


# ── Worker context manager ───────────────────────────────────────────
@asynccontextmanager
async def session_scope() -> AsyncGenerator[AsyncSession, None]:
    """For use outside FastAPI (collectors, agent workers, scripts).

        async with session_scope() as session:
            await session.execute(...)
            await session.commit()
    """
    async with SessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def dispose_engine() -> None:
    """Call on app shutdown to close all pooled connections cleanly."""
    await engine.dispose()