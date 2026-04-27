"""Embedding generation + pgvector similarity helpers.

Two providers are supported via EMBEDDING_PROVIDER:
- "local"  → sentence-transformers (default, no API key, ~500MB on disk)
- "voyage" → Voyage AI HTTP API (requires VOYAGE_API_KEY)

Both produce list[float] vectors of length settings.embedding_dim.
"""
from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Protocol

import httpx

from src.config import Settings, get_settings


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_one(self, text: str) -> list[float]: ...


# ─── Local provider (sentence-transformers) ──────────────────────────
class LocalEmbedder:
    """Runs the model in-process. First call downloads the weights to ~/.cache."""

    def __init__(self, model_name: str, expected_dim: int) -> None:
        # Import lazily — sentence-transformers is heavy, and we don't want to
        # pay the startup cost when EMBEDDING_PROVIDER=voyage.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        actual_dim = self._model.get_sentence_embedding_dimension()
        if actual_dim != expected_dim:
            raise RuntimeError(
                f"Model {model_name!r} produces {actual_dim}-dim vectors, "
                f"but EMBEDDING_DIM is set to {expected_dim}. "
                f"Update EMBEDDING_DIM in .env and the schema's VECTOR(...) columns."
            )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        # SentenceTransformer.encode is sync + CPU-bound. Off-thread it so we
        # don't block the event loop.
        def _run() -> list[list[float]]:
            arr = self._model.encode(
                texts,
                normalize_embeddings=True,   # makes cosine == dot product
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return arr.tolist()

        return await asyncio.to_thread(_run)

    async def embed_one(self, text: str) -> list[float]:
        result = await self.embed([text])
        return result[0]


# ─── Voyage provider (HTTP) ──────────────────────────────────────────
class VoyageEmbedder:
    """Voyage AI hosted embeddings. Free tier is generous."""

    _BASE_URL = "https://api.voyageai.com/v1/embeddings"

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self._model = model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                self._BASE_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"input": texts, "model": self._model, "input_type": "document"},
            )
            resp.raise_for_status()
            data = resp.json()
        # API returns [{"embedding": [...]}, ...] in input order.
        return [item["embedding"] for item in data["data"]]

    async def embed_one(self, text: str) -> list[float]:
        result = await self.embed([text])
        return result[0]


# ─── Factory ─────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Return the configured embedder. Cached: model loads exactly once."""
    s: Settings = get_settings()
    if s.embedding_provider == "local":
        return LocalEmbedder(s.embedding_model, s.embedding_dim)
    if s.embedding_provider == "voyage":
        # Voyage default; override via EMBEDDING_MODEL if you want a bigger one.
        model = s.embedding_model if s.embedding_model.startswith("voyage") else "voyage-3-lite"
        return VoyageEmbedder(s.voyage_api_key, model)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {s.embedding_provider}")


# ─── Cosine similarity SQL helper ────────────────────────────────────
# pgvector exposes three distance operators:
#   <->  L2 distance
#   <#>  negative inner product
#   <=>  cosine distance (1 - cosine_similarity)
#
# We use cosine. Score = 1 - distance, so higher is better and the
# threshold check (score >= match_threshold) reads naturally.
COSINE_DISTANCE_OP = "<=>"


def cosine_score_expr(column_sql: str, param_name: str) -> str:
    """Return a SQL fragment computing cosine *similarity* (higher = better).

    Use in raw SQL like:

        WHERE 1 - (c.embedding <=> :query_vec) >= :threshold
        ORDER BY c.embedding <=> :query_vec
    """
    return f"1 - ({column_sql} {COSINE_DISTANCE_OP} :{param_name})"