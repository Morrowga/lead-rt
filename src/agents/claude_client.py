"""Thin Anthropic API wrapper shared by all agents.

Why a wrapper instead of using `anthropic.AsyncClient` directly:

  - Every agent wants the same retry policy on transient errors.
  - The classifier and learner want JSON output; the wrapper enforces
    "must parse as JSON" so a malformed response never silently
    poisons downstream code.
  - We log token usage per call. Cheap insurance against surprise bills.
  - Tests can patch one place instead of every agent.
"""
from __future__ import annotations

import json
from typing import Any

import anthropic
import structlog
from anthropic.types import Message
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import get_settings

log = structlog.get_logger(__name__)

# Errors worth retrying. Everything else (auth failures, malformed
# requests, content-policy refusals) bubbles up immediately.
_RETRYABLE = (
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
)


class ClaudeClient:
    """One instance is shared across the whole process."""

    def __init__(self) -> None:
        s = get_settings()
        self._client = anthropic.AsyncAnthropic(api_key=s.anthropic_api_key)
        self._model_haiku = s.claude_model_haiku
        self._model_sonnet = s.claude_model_sonnet

    # ── Model accessors ─────────────────────────────────────────────
    @property
    def haiku(self) -> str:
        return self._model_haiku

    @property
    def sonnet(self) -> str:
        return self._model_sonnet

    # ── Core call ───────────────────────────────────────────────────
    async def complete(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        stop_sequences: list[str] | None = None,
    ) -> Message:
        """Plain text completion. Retries transient errors up to 4 times."""
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1, min=1, max=20),
            retry=retry_if_exception_type(_RETRYABLE),
            reraise=True,
        ):
            with attempt:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "system": system,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                if stop_sequences:
                    kwargs["stop_sequences"] = stop_sequences

                resp: Message = await self._client.messages.create(**kwargs)

                log.info(
                    "claude_call",
                    model=model,
                    input_tokens=resp.usage.input_tokens,
                    output_tokens=resp.usage.output_tokens,
                    stop_reason=resp.stop_reason,
                )
                return resp
        # AsyncRetrying with reraise=True always either returns or raises;
        # this line is unreachable but keeps type-checkers happy.
        raise RuntimeError("unreachable")

    # ── JSON-mode helper ────────────────────────────────────────────
    async def complete_json(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Ask Claude for a JSON object and parse it.

        Strategy:
          1. Append an explicit JSON instruction to the system prompt.
          2. Prefill the assistant turn with `{` so Claude starts mid-JSON.
             This is the single most reliable way to force JSON output.
          3. Reattach the leading `{` before parsing.
          4. If parsing fails, raise ClaudeParseError with the raw text
             so the caller can decide whether to retry / log / discard.
        """
        json_system = (
            system
            + "\n\nRespond with a single JSON object. No prose, no markdown, "
            "no code fences. Just the JSON."
        )

        resp = await self.complete(
            model=model,
            system=json_system,
            messages=[
                {"role": "user", "content": user},
                {"role": "assistant", "content": "{"},  # prefill
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            stop_sequences=["\n\n"],  # cheap guard against trailing prose
        )

        # The response continues from our prefilled `{`, so we add it back.
        text = "{" + _extract_text(resp)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            log.warning("claude_json_parse_failed", raw=text[:500], error=str(e))
            raise ClaudeParseError(f"Could not parse JSON: {e}", raw=text) from e


class ClaudeParseError(RuntimeError):
    """Raised when JSON-mode response can't be parsed."""

    def __init__(self, msg: str, *, raw: str) -> None:
        super().__init__(msg)
        self.raw = raw


# ─── Helpers ─────────────────────────────────────────────────────────
def _extract_text(resp: Message) -> str:
    """Concatenate text from all text blocks. Ignores tool_use/etc."""
    parts: list[str] = []
    for block in resp.content:
        if block.type == "text":
            parts.append(block.text)
    return "".join(parts)


# ─── Singleton accessor ──────────────────────────────────────────────
_client: ClaudeClient | None = None


def get_claude() -> ClaudeClient:
    """One client per process. Reuses the underlying httpx connection pool."""
    global _client
    if _client is None:
        _client = ClaudeClient()
    return _client