"""Laya specifics: provenance, truncation, the /health preflight, no auth, no cost.

Recorded from laya-serve 0.5.8 (checkpoint convaiinnovations/laya@e0b4d18) on
2026-11-30: tests/fixtures/laya/{systemone_reply,health}.json. The shared wire format
is tested in test_systemone.py.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from recalibench.core.paths import Paths
from recalibench.core.registry import Registry
from recalibench.core.types import Item, Option, Question
from recalibench.models.base_api import FatalApiError, ParseError, Usage
from recalibench.models.budget import Budget
from recalibench.models.context import RunContext
from recalibench.models.laya import LayaModel

RECORDED = Path(__file__).resolve().parents[1] / "fixtures" / "laya"
REVISION = "e0b4d1828fa6b06c18f5d8cf62bc2803bc09d670"
POST_URL = "http://127.0.0.1:8000/v1/systemone"
HEALTH_URL = "http://127.0.0.1:8000/health"
BINARY = Question(kind="binary", text="Is this message about billing?")
TONE = Question(
    kind="choice",
    text="What is the tone of this message?",
    options=(
        Option("angry", "angry", "An upset or hostile message"),
        Option("calm", "calm", "A neutral or polite message"),
        Option("excited", "excited", "An enthusiastic or eager message"),
    ),
)


def _laya(**over: Any) -> LayaModel:
    kwargs: dict[str, Any] = {
        "name": "laya",
        "version": "laya-0.5.8-e0b4d18",
        "base_url": "http://127.0.0.1:8000/v1",
        "api_key_env": "LAYA_API_KEY",
        "checkpoint": "english",
        "repo": "convaiinnovations/laya",
        "revision": REVISION,
        "backoff_s": 0,
        "backoff_max_s": 0,
        **over,
    }
    return LayaModel(**kwargs)


def _recorded(name: str) -> dict[str, Any]:
    return json.loads((RECORDED / f"{name}.json").read_text())


def test_parses_a_recorded_reply() -> None:
    parsed, usage = _laya().parse_response(_recorded("systemone_reply"), {"a": BINARY, "b": TONE})
    assert parsed["a"] == pytest.approx({"yes": 0.9638, "no": 0.0362})
    assert parsed["b"] == pytest.approx({"angry": 0.8231, "calm": 0.1506, "excited": 0.0264})
    assert usage.input_tokens == 101


def test_sends_the_checkpoint_name() -> None:
    item = Item(id="m", state={"message": "hi"}, label=1)
    assert _laya().build_request(item, {"q": BINARY})["model"] == "english"


@pytest.mark.parametrize(
    "routing",
    [
        {"model": "multilingual", "repo": "convaiinnovations/laya-multilingual"},
        {"model": "english", "repo": "someone/fork"},
        None,
    ],
)
def test_reply_from_another_checkpoint_is_rejected(routing: dict[str, str] | None) -> None:
    raw = _recorded("systemone_reply")
    raw["routing"] = routing
    with pytest.raises(ParseError, match="pinned"):
        _laya().parse_response(raw, {"a": BINARY, "b": TONE})


def test_truncated_state_is_rejected() -> None:
    raw = _recorded("systemone_reply")
    raw["usage"]["truncated"] = True
    with pytest.raises(ParseError, match="truncated"):
        _laya().parse_response(raw, {"a": BINARY, "b": TONE})


def test_auth_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAYA_API_KEY", raising=False)
    assert _laya().headers() == {}
    monkeypatch.setenv("LAYA_API_KEY", "local-secret")
    assert _laya().headers() == {"Authorization": "Bearer local-secret"}


def test_free() -> None:
    assert _laya().price(Usage(input_tokens=10_000)) == 0.0


def test_registered_config_is_pinned() -> None:
    m = Registry().model("laya")
    assert isinstance(m, LayaModel)
    assert (m.checkpoint, m.repo, m.revision) == ("english", "convaiinnovations/laya", REVISION)
    assert m.version.endswith(REVISION[:7])
    assert m.supports == frozenset({"binary", "choice"})


# ---- preflight through predict() --------------------------------------------------


def _bind(model: LayaModel, tmp_path: Path, mode: str = "live") -> None:
    model.bind(RunContext(paths=Paths(tmp_path, mode), budget=Budget(cap_usd=1.0)))  # type: ignore[arg-type]


def _items(n: int) -> list[Item]:
    return [Item(id=f"i{i}", state={"message": f"case {i}"}, label=1) for i in range(n)]


def _reply(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    answers = {n: {"type": "noul", "noul": 0.7} for n in body["questions"]}
    raw = {**_recorded("systemone_reply"), "answers": answers}
    return httpx.Response(200, json=raw)


@respx.mock
def test_preflight_runs_once_then_predicts(tmp_path: Path) -> None:
    health = respx.get(HEALTH_URL).mock(return_value=httpx.Response(200, json=_recorded("health")))
    post = respx.post(POST_URL).mock(side_effect=_reply)
    model = _laya(concurrency=4)
    _bind(model, tmp_path)
    preds = asyncio.run(model.predict(_items(6), BINARY))
    assert len(preds) == 6 and preds[0].probs["yes"] == pytest.approx(0.7)
    assert preds[0].cost_usd == 0.0
    assert (health.call_count, post.call_count) == (1, 6)

    asyncio.run(model.predict(_items(6), BINARY))  # all cached: the server isn't needed
    assert (health.call_count, post.call_count) == (1, 6)


@respx.mock
def test_server_down_stops_the_run_with_a_hint(tmp_path: Path) -> None:
    respx.get(HEALTH_URL).mock(side_effect=httpx.ConnectError("refused"))
    post = respx.post(POST_URL).mock(side_effect=_reply)
    model = _laya()
    _bind(model, tmp_path)
    with pytest.raises(FatalApiError, match="make laya-serve"):
        asyncio.run(model.predict(_items(3), BINARY))
    assert post.call_count == 0


@respx.mock
def test_other_checkpoint_revision_stops_the_run(tmp_path: Path) -> None:
    health = _recorded("health")
    health["revisions"]["english"] = "0" * 40
    respx.get(HEALTH_URL).mock(return_value=httpx.Response(200, json=health))
    post = respx.post(POST_URL).mock(side_effect=_reply)
    model = _laya()
    _bind(model, tmp_path)
    with pytest.raises(FatalApiError, match="revision"):
        asyncio.run(model.predict(_items(3), BINARY))
    assert post.call_count == 0


def test_mock_mode_needs_no_server(tmp_path: Path) -> None:
    model = _laya()
    _bind(model, tmp_path, mode="mock")
    preds = asyncio.run(model.predict(_items(3), BINARY))
    assert len(preds) == 3 and set(preds[0].probs) == {"yes", "no"}
