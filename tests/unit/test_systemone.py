"""System One wire format (systemone.py), run against every vendor that speaks it.

Replies follow the docs.typesafe.ai examples, wrapped in each vendor's provenance
(Jev echoes the pinned version; Laya names the checkpoint in `routing`).
"""

from collections.abc import Callable
from typing import Any

import pytest

from recalibench.core.types import Item, Option, Question
from recalibench.models.base_api import ParseError, validate_probs
from recalibench.models.jev import JevModel
from recalibench.models.laya import LayaModel
from recalibench.models.systemone import SystemOneModel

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
ITEM = Item(
    id="m1",
    state={"message": "I was charged twice for my subscription this month."},
    label=1,
)

Envelope = Callable[[dict[str, Any]], dict[str, Any]]


def _jev() -> JevModel:
    return JevModel(
        name="jev",
        version="jev-1.13.0",
        base_url="https://api.typesafe.ai/v1/",
        api_key_env="TYPESAFE_API_KEY",
        price_per_m_input_tokens=0.042,
    )


def _laya() -> LayaModel:
    return LayaModel(
        name="laya",
        version="laya-0.5.8-e0b4d18",
        base_url="http://127.0.0.1:8000/v1",
        api_key_env="LAYA_API_KEY",
        checkpoint="english",
        repo="convaiinnovations/laya",
        revision="e0b4d1828fa6b06c18f5d8cf62bc2803bc09d670",
    )


def _jev_reply(body: dict[str, Any]) -> dict[str, Any]:
    return {"model": "jev-1.13.0", **body}


def _laya_reply(body: dict[str, Any]) -> dict[str, Any]:
    routing = {"model": "english", "repo": "convaiinnovations/laya"}
    return {"model": "laya-rl-agent", "routing": routing, **body}


@pytest.fixture(params=["jev", "laya"])
def vendor(request: pytest.FixtureRequest) -> tuple[SystemOneModel, Envelope]:
    if request.param == "jev":
        return _jev(), _jev_reply
    return _laya(), _laya_reply


def test_endpoint(vendor: tuple[SystemOneModel, Envelope]) -> None:
    model, _ = vendor
    assert model.endpoint.endswith("/v1/systemone")


def test_binary_request_shape(vendor: tuple[SystemOneModel, Envelope]) -> None:
    model, _ = vendor
    assert model.build_request(ITEM, {"q": BINARY}) == {
        "model": model.request_model,
        "state": ITEM.state,
        "questions": {"q": {"type": "noul", "instructions": "Is this message about billing?"}},
    }


def test_choice_request_uses_labels_as_criteria(vendor: tuple[SystemOneModel, Envelope]) -> None:
    model, _ = vendor
    q = Question(
        kind="choice",
        text="Kind?",
        options=(Option("fall", "Falls, slips, trips", "A fall"), Option("other", "Other")),
    )
    assert model.build_request(ITEM, {"q": q})["questions"]["q"] == {
        "type": "choice",
        "instructions": "Kind?",
        "criteria": {"Falls, slips, trips": "A fall", "Other": None},
    }


def test_parse_docs_noul_example(vendor: tuple[SystemOneModel, Envelope]) -> None:
    model, wrap = vendor
    raw = wrap(
        {
            "answers": {"q": {"type": "noul", "noul": 0.98}},
            "usage": {"input_tokens": 120, "output_tokens": 12},
        }
    )
    parsed, usage = model.parse_response(raw, {"q": BINARY})
    assert parsed["q"] == pytest.approx({"yes": 0.98, "no": 0.02})
    assert (usage.input_tokens, usage.output_tokens) == (120, 12)


def test_parse_docs_choice_example_maps_labels_to_keys(
    vendor: tuple[SystemOneModel, Envelope],
) -> None:
    model, wrap = vendor
    q = Question(
        kind="choice",
        text="Tone?",
        options=(Option("a", "angry"), Option("c", "calm"), Option("e", "excited")),
    )
    raw = wrap(
        {
            "answers": {
                "q": {
                    "type": "choice",
                    "choice": "calm",
                    "confidence": 0.7,
                    "probabilities": {"angry": 0.15, "calm": 0.8, "excited": 0.05},
                }
            },
            "usage": {"input_tokens": 120, "output_tokens": 12},
        }
    )
    probs = model.parse_response(raw, {"q": q})[0]["q"]
    assert probs == {"a": 0.15, "c": 0.8, "e": 0.05}  # confidence (0.7) is ignored


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ({"answers": {}, "usage": {"input_tokens": 1}}, "KeyError"),
        ({"answers": {"q": {"noul": "x"}}, "usage": {"input_tokens": 1}}, "ValueError"),
        ({"answers": {"q": {"noul": 0.5}}}, "KeyError"),
    ],
)
def test_bad_replies_raise_parse_error(
    vendor: tuple[SystemOneModel, Envelope], body: dict[str, Any], match: str
) -> None:
    model, wrap = vendor
    with pytest.raises(ParseError, match=match):
        model.parse_response(wrap(body), {"q": BINARY})


def test_reply_from_another_model_is_rejected(vendor: tuple[SystemOneModel, Envelope]) -> None:
    model, wrap = vendor
    raw = {**wrap({"answers": {"q": {"noul": 0.5}}, "usage": {"input_tokens": 1}})}
    raw["model"] = "someone-else-9.9"
    with pytest.raises(ParseError, match="pinned"):
        model.parse_response(raw, {"q": BINARY})


def test_unknown_choice_option_rejected(vendor: tuple[SystemOneModel, Envelope]) -> None:
    model, wrap = vendor
    raw = wrap(
        {
            "answers": {"q": {"probabilities": {"angry": 0.5, "sad": 0.5}}},
            "usage": {"input_tokens": 1},
        }
    )
    with pytest.raises(ParseError, match="unknown options"):
        model.parse_response(raw, {"q": TONE})


def test_fake_response_roundtrips_through_parse(vendor: tuple[SystemOneModel, Envelope]) -> None:
    model, _ = vendor
    for q, probs in [
        (BINARY, {"yes": 0.3, "no": 0.7}),
        (TONE, {"angry": 0.2, "calm": 0.5, "excited": 0.3}),
    ]:
        request = model.build_request(ITEM, {"q": q})
        raw = model.fake_response(request, {"q": q}, {"q": probs})
        parsed, usage = model.parse_response(raw, {"q": q})
        assert validate_probs(parsed["q"], q) == pytest.approx(probs)
        assert usage.input_tokens == model.count_tokens(request)


def test_duplicate_choice_labels_rejected(vendor: tuple[SystemOneModel, Envelope]) -> None:
    model, _ = vendor
    q = Question(kind="choice", text="?", options=(Option("a", "Same"), Option("b", "Same")))
    with pytest.raises(ValueError, match="unique labels"):
        model.build_request(ITEM, {"q": q})


def test_several_named_questions_in_one_request(vendor: tuple[SystemOneModel, Envelope]) -> None:
    model, _ = vendor
    qs = {"a": BINARY, "b": TONE}
    body = model.build_request(ITEM, qs)
    assert set(body["questions"]) == {"a", "b"}
    assert body["questions"]["b"]["type"] == "choice"
    raw = model.fake_response(
        body, qs, {"a": {"yes": 0.9, "no": 0.1}, "b": {"angry": 0.1, "calm": 0.6, "excited": 0.3}}
    )
    parsed, _ = model.parse_response(raw, qs)
    assert parsed["a"]["yes"] == pytest.approx(0.9) and parsed["b"]["calm"] == pytest.approx(0.6)


def test_missing_named_answer_is_a_parse_error(vendor: tuple[SystemOneModel, Envelope]) -> None:
    model, wrap = vendor
    raw = wrap({"answers": {"a": {"noul": 0.5}}, "usage": {"input_tokens": 1}})
    with pytest.raises(ParseError, match="KeyError"):
        model.parse_response(raw, {"a": BINARY, "b": BINARY})


@pytest.mark.parametrize(
    "probs",
    [
        {"yes": 0.5},
        {"yes": 1.5, "no": -0.5},
        {"yes": 0.5, "no": 0.6},
        {"yes": float("nan"), "no": 0},
    ],
)
def test_validate_probs_rejects(probs: dict[str, float]) -> None:
    with pytest.raises(ParseError):
        validate_probs(probs, BINARY)
