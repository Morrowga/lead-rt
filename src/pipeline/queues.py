"""Postgres-backed job queue.

Schema lives in src/db/models.py (the Job model). This module is just
the API the rest of the app uses: enqueue / pop / mark-done / mark-failed.

Concurrency is handled by `SELECT ... FOR UPDATE SKIP LOCKED`, which
guarantees that two workers calling pop_job() concurrently get
different rows (or one gets nothing if there's only one job).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import structlog
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Job

log = structlog.get_logger(__name__)

# Known job types. Adding a new one? Add it here so callers get a typo check.
JobType = str  # 'classify' | 'match' | 'enrich' | 'write' | 'learn'

MAX_ATTEMPTS = 5


# ─── Producer side ───────────────────────────────────────────────────
async def enqueue(
    session: AsyncSession,
    job_type: JobType,
    payload: dict[str, Any],
) -> uuid.UUID:
    """Enqueue a single job. Caller is responsible for committing."""
    job = Job(type=job_type, payload=payload)
    session.add(job)
    await session.flush()  # populate job.id without committing
    return job.id


async def enqueue_many(
    session: AsyncSession,
    job_type: JobType,
    payloads: list[dict[str, Any]],
) -> int:
    """Bulk enqueue. Returns number of jobs added."""
    if not payloads:
        return 0
    session.add_all([Job(type=job_type, payload=p) for p in payloads])
    await session.flush()
    return len(payloads)


# ─── Consumer side ───────────────────────────────────────────────────
async def pop_job(
    session: AsyncSession,
    job_types: list[JobType] | None = None,
) -> Job | None:
    """Atomically claim the oldest pending job.

    Args:
        session: An async session. Caller MUST commit (or rollback) after
                 processing — we mark the job 'running' inside this call,
                 but it doesn't become permanent until commit.
        job_types: Optional filter. If None, takes any job type.
                   Use this so the classifier worker only pops 'classify'
                   jobs and the enricher only pops 'enrich' jobs.

    Returns the Job, or None if the queue is empty.

    Concurrency:
        Uses FOR UPDATE SKIP LOCKED. Two workers calling this at the
        same moment get different rows (or one gets None).
    """
    # Build the WHERE clause dynamically based on whether we're filtering.
    type_filter = ""
    params: dict[str, Any] = {"max_attempts": MAX_ATTEMPTS}
    if job_types:
        type_filter = "AND type = ANY(:types)"
        params["types"] = job_types

    # Note: this is one statement. The CTE selects+locks one row, then
    # UPDATEs it to 'running' and returns the full row.
    sql = text(
        f"""
        WITH next_job AS (
            SELECT id
            FROM jobs
            WHERE status = 'pending'
              AND attempts < :max_attempts
              {type_filter}
            ORDER BY created_at ASC
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        UPDATE jobs
        SET status = 'running',
            picked_at = NOW(),
            attempts = attempts + 1
        WHERE id = (SELECT id FROM next_job)
        RETURNING id, type, payload, status, attempts,
                  last_error, created_at, picked_at, finished_at;
        """
    )

    result = await session.execute(sql, params)
    row = result.mappings().first()
    if row is None:
        return None

    # Hydrate into an ORM object. We don't fetch through the ORM
    # because the raw SQL is the cleanest way to express the lock.
    job = Job(**dict(row))
    return job


async def mark_done(session: AsyncSession, job_id: uuid.UUID) -> None:
    """Mark a job as completed. Caller commits."""
    await session.execute(
        update(Job)
        .where(Job.id == job_id)
        .values(status="done", finished_at=datetime.now(timezone.utc))
    )


async def mark_failed(
    session: AsyncSession,
    job_id: uuid.UUID,
    error: str,
    *,
    final: bool = False,
) -> None:
    """Mark a job as failed.

    If `final=True` (or attempts have hit the cap), status goes to 'failed'
    and the job won't be retried. Otherwise it goes back to 'pending' so
    the next worker can pick it up.
    """
    # The job's `attempts` counter was already incremented in pop_job,
    # so we just decide whether to retry or give up.
    job = await session.get(Job, job_id)
    if job is None:
        return

    is_dead = final or job.attempts >= MAX_ATTEMPTS
    job.status = "failed" if is_dead else "pending"
    job.last_error = error[:2000]  # truncate; some errors are huge
    if is_dead:
        job.finished_at = datetime.now(timezone.utc)
        log.warning("job_dead_lettered", job_id=str(job_id), type=job.type, error=error)
    else:
        log.info(
            "job_will_retry",
            job_id=str(job_id),
            type=job.type,
            attempt=job.attempts,
            error=error,
        )


# ─── Stats (for /health and for the dashboard later) ─────────────────
async def queue_stats(session: AsyncSession) -> dict[str, dict[str, int]]:
    """Return counts grouped by type and status. Cheap; safe to poll."""
    sql = text(
        """
        SELECT type, status, COUNT(*) AS n
        FROM jobs
        WHERE status IN ('pending', 'running', 'failed')
        GROUP BY type, status;
        """
    )
    result = await session.execute(sql)
    out: dict[str, dict[str, int]] = {}
    for row in result.mappings():
        out.setdefault(row["type"], {})[row["status"]] = row["n"]
    return out