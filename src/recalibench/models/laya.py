"""Laya (Convai Innovations, open weights, Apache-2.0), served locally by `laya-serve`
(`pip install "laya[serve]"`, started by `make laya-serve`). Vendor specifics only; the
wire format is System One (systemone.py), which laya-serve implements.

Checked live against laya 0.5.8, checkpoint convaiinnovations/laya@e0b4d18, 2026-11-30:
- `"model"` selects the checkpoint ("english", "multilingual", "typed-decisions").
  Every reply says `"model": "laya-rl-agent"`; which checkpoint answered is in
  `routing.repo` / `routing.model`, and its revision in `GET /health`.
- `usage` adds `truncated`: the state didn't fit the checkpoint's context (English: 512
  tokens). Such an answer is rejected, since the model didn't read the whole case.
- Answers are deterministic (repeats: 1), ~70 ms per request on an RTX 2080 Ti.
- No auth unless the server sets LAYA_API_KEY. Nothing is billed.
"""

import json
import os
from collections.abc import Mapping
from typing import Any, cast

import httpx

from recalibench.core.types import Question
from recalibench.models.base_api import FatalApiError, ParseError
from recalibench.models.systemone import SystemOneModel

REPLY_MODEL = "laya-rl-agent"  # what laya-serve puts in every reply's "model"
CHARS_PER_TOKEN = 4  # only feeds the budget plumbing: Laya is free
REQUEST_OVERHEAD_TOKENS = 50
START_HINT = "start the local server first: make laya-serve"


class LayaModel(SystemOneModel):
    def __init__(
        self,
        name: str,
        version: str,
        base_url: str,
        api_key_env: str,
        checkpoint: str,
        repo: str,
        revision: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(name, version, base_url, api_key_env, **kwargs)
        self.checkpoint = checkpoint
        self.repo = repo
        self.revision = revision

    @property
    def request_model(self) -> str:
        return self.checkpoint

    @property
    def reply_model(self) -> str:
        return REPLY_MODEL

    @property
    def health_url(self) -> str:
        return f"{self.base_url.removesuffix('/v1')}/health"

    def headers(self) -> dict[str, str]:
        key = os.environ.get(self.api_key_env, "")
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def preflight(self, client: httpx.AsyncClient) -> None:
        """The server is up and serves the pinned checkpoint revision."""
        try:
            response = await client.get(self.health_url, headers=self.headers())
        except httpx.TransportError as e:
            raise FatalApiError(
                f"{self.model_id}: no server at {self.health_url} ({START_HINT})"
            ) from e
        if response.status_code != 200:
            raise FatalApiError(f"{self.model_id}: {self.health_url}: HTTP {response.status_code}")
        health = cast(dict[str, Any], response.json())
        served = cast(dict[str, str], health.get("revisions") or {}).get(self.checkpoint)
        if served != self.revision:
            raise FatalApiError(
                f"{self.model_id}: server has {self.checkpoint!r} at revision {served!r}, "
                f"pinned {self.revision!r} ({START_HINT})"
            )

    def check_reply(self, raw: dict[str, Any]) -> None:
        super().check_reply(raw)
        routing = cast(dict[str, Any], raw.get("routing") or {})
        answered = (routing.get("repo"), routing.get("model"))
        if answered != (self.repo, self.checkpoint):
            raise ParseError(f"answered by {answered!r}, pinned {(self.repo, self.checkpoint)!r}")
        if cast(dict[str, Any], raw.get("usage") or {}).get("truncated"):
            raise ParseError("state truncated to fit the context window")

    def count_tokens(self, request: dict[str, Any]) -> int:
        chars = len(json.dumps(request["state"], ensure_ascii=False)) + len(
            json.dumps(request["questions"], ensure_ascii=False)
        )
        return REQUEST_OVERHEAD_TOKENS + chars // CHARS_PER_TOKEN + 1

    def fake_response(
        self,
        request: dict[str, Any],
        questions: Mapping[str, Question],
        probs: Mapping[str, dict[str, float]],
    ) -> dict[str, Any]:
        raw = super().fake_response(request, questions, probs)
        raw["routing"] = {"model": self.checkpoint, "repo": self.repo}
        return raw
