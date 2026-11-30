"""Jev specifics: pinned version, auth, billing. The shared wire format is tested in
test_systemone.py."""

import pytest

from recalibench.core.types import Item, Question
from recalibench.models.base_api import FatalApiError, ParseError
from recalibench.models.jev import JevModel

BINARY = Question(kind="binary", text="Is this message about billing?")
ITEM = Item(id="m1", state={"message": "I was charged twice."}, label=1)


def _jev() -> JevModel:
    return JevModel(
        name="jev",
        version="jev-1.13.0",
        base_url="https://api.typesafe.ai/v1/",
        api_key_env="TYPESAFE_API_KEY",
        price_per_m_input_tokens=0.042,
    )


def test_endpoint() -> None:
    assert _jev().endpoint == "https://api.typesafe.ai/v1/systemone"


def test_sends_the_pinned_version() -> None:
    assert _jev().build_request(ITEM, {"q": BINARY})["model"] == "jev-1.13.0"


def test_reply_from_another_version_is_rejected() -> None:
    raw: dict[str, object] = {"model": "jev-1.14.0", "answers": {}, "usage": {}}
    with pytest.raises(ParseError, match="pinned"):
        _jev().parse_response(raw, {"q": BINARY})


def test_input_tokens_are_billed() -> None:
    raw = {
        "model": "jev-1.13.0",
        "answers": {"q": {"type": "noul", "noul": 0.98}},
        "usage": {"input_tokens": 120, "output_tokens": 12},
    }
    usage = _jev().parse_response(raw, {"q": BINARY})[1]
    assert _jev().price(usage) == pytest.approx(120 * 0.042 / 1e6)


def test_missing_key_is_fatal_not_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(FatalApiError, match="TYPESAFE_API_KEY"):
        _jev().headers()
    monkeypatch.setenv("TYPESAFE_API_KEY", "sk-test")
    assert _jev().headers() == {"Authorization": "Bearer sk-test"}


def test_count_tokens_covers_live_per_request_overhead() -> None:
    # Live smoke 2026-11-22: a 178-char state + 85-char question billed 320 input tokens
    # (osha_amputation mean); a 1196-char request billed 574 (osha_event_type mean).
    jev = _jev()
    short = jev.build_request(Item(id="s", state={"text": "x" * 166}, label=1), {"q": BINARY})
    assert jev.count_tokens(short) >= 320
    long_q = Question(kind="binary", text="y" * 900)
    long = jev.build_request(Item(id="l", state={"text": "x" * 215}, label=1), {"q": long_q})
    assert jev.count_tokens(long) >= 574
