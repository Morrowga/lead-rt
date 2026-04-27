"""Reddit collector.

Strategy:
  - Authenticate once per run via OAuth client-credentials (no user login).
  - For each target subreddit, fetch the latest /new posts.
  - Map each post to a RawSignal.

Why /new and not /hot:
  Speed-and-freshness is the moat. /new gives us posts within seconds of
  being submitted; /hot adds a popularity delay we don't want.

Rate limits:
  Reddit allows 100 requests/minute per OAuth app. We use a single
  shared httpx client and rely on the worker loop to pace us — at
  ~10 subreddits checked every 5 minutes we use ~120 requests/hour,
  which is well under budget.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any

import httpx

from src.collectors.base import BaseCollector, RawSignal
from src.config import get_settings

# Default starter list. Override per-run by passing `subreddits=[...]`.
# These are intentionally broad — when you pick a niche, you'll narrow this.
DEFAULT_SUBREDDITS: list[str] = [
    "SaaS",
    "startups",
    "Entrepreneur",
    "smallbusiness",
    "marketing",
]

# How many posts per subreddit per run. Reddit returns up to 100 per page;
# 50 is a sensible default — small enough to stay fast, big enough that
# we don't miss anything between 5-minute polls on busy subs.
POSTS_PER_SUB = 50

# Reddit's OAuth endpoints
_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
_API_BASE = "https://oauth.reddit.com"


class RedditCollector(BaseCollector):
    source_name = "reddit"

    def __init__(
        self,
        subreddits: list[str] | None = None,
        posts_per_sub: int = POSTS_PER_SUB,
    ) -> None:
        super().__init__()
        self.subreddits = subreddits or DEFAULT_SUBREDDITS
        self.posts_per_sub = posts_per_sub
        s = get_settings()
        self._client_id = s.reddit_client_id
        self._client_secret = s.reddit_client_secret
        self._user_agent = s.reddit_user_agent

    async def fetch(self) -> AsyncIterator[RawSignal]:
        if not (self._client_id and self._client_secret):
            self.log.warning(
                "reddit_credentials_missing",
                hint="Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in .env",
            )
            return  # async generator with no yields = empty

        async with httpx.AsyncClient(
            timeout=20,
            headers={"User-Agent": self._user_agent},
        ) as http:
            try:
                token = await self._get_token(http)
            except httpx.HTTPError as e:
                self.log.error("reddit_auth_failed", error=str(e))
                return

            http.headers["Authorization"] = f"Bearer {token}"
            http.base_url = httpx.URL(_API_BASE)

            for sub in self.subreddits:
                try:
                    async for raw in self._fetch_subreddit(http, sub):
                        yield raw
                except httpx.HTTPStatusError as e:
                    # 403/404 = private/banned sub. Skip and continue.
                    self.log.warning(
                        "reddit_subreddit_error",
                        subreddit=sub,
                        status=e.response.status_code,
                    )
                except Exception as e:
                    self.log.warning(
                        "reddit_subreddit_failed",
                        subreddit=sub,
                        error=str(e),
                    )

    # ── Internals ───────────────────────────────────────────────────
    async def _get_token(self, http: httpx.AsyncClient) -> str:
        """OAuth client-credentials flow. Token lasts ~24h; we mint per run."""
        resp = await http.post(
            _TOKEN_URL,
            auth=(self._client_id, self._client_secret),
            data={"grant_type": "client_credentials"},
        )
        resp.raise_for_status()
        return resp.json()["access_token"]

    async def _fetch_subreddit(
        self, http: httpx.AsyncClient, subreddit: str
    ) -> AsyncIterator[RawSignal]:
        resp = await http.get(
            f"/r/{subreddit}/new",
            params={"limit": self.posts_per_sub},
        )
        resp.raise_for_status()
        data = resp.json()

        children = data.get("data", {}).get("children", [])
        for child in children:
            post = child.get("data", {})
            try:
                yield self._post_to_signal(post)
            except Exception as e:
                # Per-item failure: log and skip. Don't kill the whole run
                # for one weird post.
                self.log.warning(
                    "reddit_post_skipped",
                    post_id=post.get("id"),
                    error=str(e),
                )

    def _post_to_signal(self, post: dict[str, Any]) -> RawSignal:
        """Map Reddit's post dict to our RawSignal shape."""
        permalink = post.get("permalink") or ""
        url = f"https://www.reddit.com{permalink}"

        created_utc = post.get("created_utc")
        posted_at: datetime | None = None
        if isinstance(created_utc, (int, float)):
            posted_at = datetime.fromtimestamp(created_utc, tz=timezone.utc)

        # selftext is empty for link posts. We keep both so the classifier
        # has the most context possible.
        title = post.get("title") or ""
        selftext = post.get("selftext") or ""
        content = selftext if selftext else None

        return RawSignal(
            source=self.source_name,
            source_url=url,
            source_id=post.get("id"),
            title=title,
            content=content,
            author=post.get("author"),
            posted_at=posted_at,
            raw_data={
                "subreddit": post.get("subreddit"),
                "score": post.get("score"),
                "num_comments": post.get("num_comments"),
                "is_self": post.get("is_self"),
                "url": post.get("url"),  # external URL for link posts
                "flair": post.get("link_flair_text"),
                "over_18": post.get("over_18"),
            },
        )