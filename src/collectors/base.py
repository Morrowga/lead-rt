"""Base class for all signal collectors.

A collector's job:
  1. Fetch raw items from a source (Reddit, HN, RSS, ...).
  2. Map each raw item to a Signal record.
  3. Yield those records; the base class handles persistence.

The base class handles:
  - Deduplication (by source_url; the column is UNIQUE in SQL).
  - Bulk insert with ON CONFLICT DO NOTHING.
  - Enqueuing a 'classify' job for each newly inserted signal.
  - Structured logging + error capture so a single bad item
    doesn't kill the whole batch.
"""
from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import structlog
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Job, Signal

log = structlog.get_logger()


@dataclass(slots=True)
class RawSignal:
    """The shape every collector must yield.

    `source_url` is the dedup key. If two collectors fetch the same
    URL we keep the first one — ON CONFLICT DO NOTHING handles it.
    """

    source: str                       # 'reddit' | 'hn' | 'github' | ...
    source_url: str                   # unique; the dedup key
    source_id: str | None = None      # the source's own ID
    title: str | None = None
    content: str | None = None
    author: str | None = None
    posted_at: datetime | None = None
    raw_data: dict[str, Any] | None = None


class BaseCollector(abc.ABC):
    """Subclass and implement `fetch()`. That's the whole interface."""

    #: Short identifier used in logs and the `signals.source` column.
    source_name: str = ""

    def __init__(self) -> None:
        if not self.source_name:
            raise ValueError(f"{type(self).__name__} must set `source_name`")
        self.log = log.bind(collector=self.source_name)

    # ── The one method subclasses must implement ────────────────────
    @abc.abstractmethod
    def fetch(self) -> AsyncIterator[RawSignal]:
        """Yield RawSignal items from the source.

        Implementations are async generators:

            async def fetch(self):
                async for post in client.iter_posts():
                    yield RawSignal(...)

        Should not raise on individual bad items — log and skip.
        Raising propagates and ends the run.
        """
        ...

    # ── Orchestration: called by the worker loop ────────────────────
    async def run(self, session: AsyncSession) -> CollectorRunResult:
        """Fetch everything, persist new signals, enqueue classification.

        Returns a small result so the worker can log throughput.
        """
        fetched = 0
        inserted = 0
        errors = 0
        new_signal_ids: list[Any] = []

        batch: list[RawSignal] = []
        BATCH_SIZE = 50

        try:
            async for raw in self.fetch():
                fetched += 1
                batch.append(raw)
                if len(batch) >= BATCH_SIZE:
                    ids = await self._flush_batch(session, batch)
                    inserted += len(ids)
                    new_signal_ids.extend(ids)
                    batch.clear()
            if batch:
                ids = await self._flush_batch(session, batch)
                inserted += len(ids)
                new_signal_ids.extend(ids)
        except Exception as e:
            # Whole-run failure (auth, network down). Single bad items
            # should be handled inside fetch() and not bubble up here.
            errors += 1
            self.log.error("collector_run_failed", error=str(e))
            await session.rollback()
            raise

        # Enqueue classify jobs for everything we just inserted.
        if new_signal_ids:
            await self._enqueue_classify_jobs(session, new_signal_ids)

        await session.commit()
        self.log.info(
            "collector_run_done",
            fetched=fetched,
            inserted=inserted,
            duplicates=fetched - inserted,
            errors=errors,
        )
        return CollectorRunResult(
            fetched=fetched, inserted=inserted, errors=errors
        )

    # ── Internals ──────────────────────────────────────────────────
    async def _flush_batch(
        self, session: AsyncSession, batch: list[RawSignal]
    ) -> list[Any]:
        """Bulk-insert a batch. Return IDs of rows that were actually inserted
        (i.e. not duplicates), so we know what to enqueue for classification.
        """
        rows = [
            {
                "source": r.source,
                "source_url": r.source_url,
                "source_id": r.source_id,
                "title": r.title,
                "content": r.content,
                "author": r.author,
                "posted_at": r.posted_at,
                "raw_data": r.raw_data,
            }
            for r in batch
        ]

        stmt = (
            pg_insert(Signal)
            .values(rows)
            .on_conflict_do_nothing(index_elements=["source_url"])
            .returning(Signal.id)
        )
        result = await session.execute(stmt)
        return [row[0] for row in result.fetchall()]

    async def _enqueue_classify_jobs(
        self, session: AsyncSession, signal_ids: list[Any]
    ) -> None:
        """One classify job per new signal. Workers will drain this."""
        rows = [{"type": "classify", "payload": {"signal_id": str(sid)}} for sid in signal_ids]
        await session.execute(pg_insert(Job).values(rows))


@dataclass(slots=True)
class CollectorRunResult:
    fetched: int
    inserted: int
    errors: int