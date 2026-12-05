import copy
import json
from types import SimpleNamespace

import pytest

from llm_gateway_core.chat.dialects import (
    _anthropic_request_to_openai_payload,
    _anthropic_usage_to_openai_usage,
    _openai_request_to_anthropic_payload,
)
from llm_gateway_core.config.schemas import ProviderDetails
from llm_gateway_core.services.prompt_cache_markers import (
    apply_prompt_cache_markers,
    has_client_cache_markers,
    prompt_cache_dialect,
    remove_cache_markers,
    resolve_prompt_cache_mode,
)
from llm_gateway_core.utils.usage_tracking import ModelCostRates, calculate_model_cost_usd

EPHEMERAL = {"type": "ephemeral"}
LONG_PROMPT_TOKENS = 5000


def _count_markers(payload: dict) -> int:
    def _count(blocks):
        if not isinstance(blocks, list):
            return 0
        return sum(
            int("cache_control" in block) + _count(block.get("content"))
            for block in blocks
            if isinstance(block, dict)
        )

    return (
        int("cache_control" in payload)
        + _count(payload.get("system"))
        + _count(payload.get("tools"))
        + _count(payload.get("messages"))
    )


def _anthropic_payload() -> dict:
    return {
        "model": "claude",
        "system": "You are helpful.",
        "tools": [
            {"name": "a", "input_schema": {"type": "object"}},
            {"name": "b", "input_schema": {"type": "object"}},
        ],
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "42"}]},
        ],
    }


def _openai_payload() -> dict:
    return {
        "model": "anthropic/claude-sonnet",
        "tools": [{"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]},
            {"role": "tool", "tool_call_id": "t1", "content": "42"},
        ],
    }


def test_anthropic_dialect_marks_tools_system_and_last_user_message():
    payload = _anthropic_payload()
    before = copy.deepcopy(payload)

    marked, added = apply_prompt_cache_markers(payload, "anthropic", prompt_tokens=LONG_PROMPT_TOKENS)

    assert added == 3
    assert marked["tools"][-1]["cache_control"] == EPHEMERAL
    assert "cache_control" not in marked["tools"][0]
    assert marked["system"] == [{"type": "text", "text": "You are helpful.", "cache_control": EPHEMERAL}]
    assert marked["messages"][-1]["content"][-1]["cache_control"] == EPHEMERAL
    assert marked["messages"][0] == {"role": "user", "content": "first"}
    assert _count_markers(marked) == 3 <= 4
    # Copy-on-write: the shared template and its nested lists stay untouched.
    assert payload == before


def test_openrouter_dialect_marks_system_and_last_tool_message_but_not_tools():
    payload = _openai_payload()
    before = copy.deepcopy(payload)

    marked, added = apply_prompt_cache_markers(payload, "openai", prompt_tokens=LONG_PROMPT_TOKENS)

    assert added == 2
    assert "cache_control" not in marked["tools"][-1]
    assert marked["messages"][0]["content"] == [
        {"type": "text", "text": "You are helpful.", "cache_control": EPHEMERAL}
    ]
    assert marked["messages"][-1]["content"] == [{"type": "text", "text": "42", "cache_control": EPHEMERAL}]
    assert marked["messages"][1] == {"role": "user", "content": "first"}
    assert payload == before


def test_list_system_gets_marker_on_last_block():
    payload = _anthropic_payload()
    payload["system"] = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]

    marked, _ = apply_prompt_cache_markers(payload, "anthropic", prompt_tokens=LONG_PROMPT_TOKENS)

    assert marked["system"] == [{"type": "text", "text": "a"}, {"type": "text", "text": "b", "cache_control": EPHEMERAL}]
    assert payload["system"][-1] == {"type": "text", "text": "b"}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.__setitem__("cache_control", EPHEMERAL),
        lambda p: p.__setitem__("system", [{"type": "text", "text": "s", "cache_control": EPHEMERAL}]),
        lambda p: p["tools"][0].__setitem__("cache_control", EPHEMERAL),
        lambda p: p["messages"][0].__setitem__("content", [{"type": "text", "text": "x", "cache_control": EPHEMERAL}]),
        lambda p: p["messages"][2]["content"][0].__setitem__(
            "content", [{"type": "text", "text": "42", "cache_control": EPHEMERAL}]
        ),
    ],
)
def test_client_marker_anywhere_disables_auto_markers(mutate):
    payload = _anthropic_payload()
    mutate(payload)
    assert has_client_cache_markers(payload)

    marked, added = apply_prompt_cache_markers(payload, "anthropic", prompt_tokens=LONG_PROMPT_TOKENS)

    assert added == 0
    assert marked is payload


def test_short_prompt_gets_no_markers():
    payload = _anthropic_payload()

    marked, added = apply_prompt_cache_markers(payload, "anthropic", prompt_tokens=1023)

    assert added == 0
    assert marked is payload


def test_empty_text_is_never_marked():
    payload = {"model": "m", "messages": [{"role": "user", "content": ""}]}

    marked, added = apply_prompt_cache_markers(payload, "anthropic", prompt_tokens=LONG_PROMPT_TOKENS)

    assert added == 0
    assert marked is payload


def test_remove_cache_markers_is_copy_on_write():
    payload = {
        "model": "m",
        "cache_control": EPHEMERAL,
        "system": [{"type": "text", "text": "s", "cache_control": EPHEMERAL}],
        "tools": [{"name": "a", "input_schema": {"type": "object"}, "cache_control": EPHEMERAL}],
        "messages": [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                          "content": [{"type": "text", "text": "x", "cache_control": EPHEMERAL}]}]},
            {"role": "user", "content": [{"type": "text", "text": "untouched"}]},
        ],
    }
    before = copy.deepcopy(payload)

    cleaned = remove_cache_markers(payload)

    assert not has_client_cache_markers(cleaned)
    assert "cache_control" not in cleaned
    assert cleaned["system"] == [{"type": "text", "text": "s"}]
    assert cleaned["tools"] == [{"name": "a", "input_schema": {"type": "object"}}]
    assert cleaned["messages"][0]["content"][0]["content"] == [{"type": "text", "text": "x"}]
    assert cleaned["messages"][1] is payload["messages"][1]
    assert payload == before
    assert remove_cache_markers(cleaned) is cleaned


def _provider(**kwargs) -> SimpleNamespace:
    defaults = {"type": "openai", "baseUrl": "https://openrouter.ai/api/v1", "models": None, "prompt_cache": None}
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_dialect_and_mode_resolution():
    assert prompt_cache_dialect(_provider(type="anthropic", baseUrl="https://api.anthropic.com"), "claude") == "anthropic"
    assert prompt_cache_dialect(_provider(), "anthropic/claude-sonnet") == "openai"
    assert prompt_cache_dialect(_provider(), "google/gemini-2.5-pro") == "openai"
    assert prompt_cache_dialect(_provider(), "openai/gpt-5") is None
    assert prompt_cache_dialect(_provider(baseUrl="https://proxy.example/v1"), "anthropic/claude") is None
    assert prompt_cache_dialect(
        _provider(models={"anthropic/claude": {"api_type": "responses"}}), "anthropic/claude"
    ) is None

    assert resolve_prompt_cache_mode(_provider(), "anthropic/x") == "off"
    assert resolve_prompt_cache_mode(_provider(prompt_cache="auto"), "anthropic/x") == "auto"
    assert resolve_prompt_cache_mode(
        _provider(prompt_cache="auto", models={"anthropic/x": {"prompt_cache": "off"}}), "anthropic/x"
    ) == "off"
    assert resolve_prompt_cache_mode(
        _provider(models={"anthropic/x": {"prompt_cache": "auto"}}), "anthropic/x"
    ) == "auto"


def _details(**kwargs) -> ProviderDetails:
    payload = {"baseUrl": "https://openrouter.ai/api/v1", "apikey": "sk-real-key-value"}
    payload.update(kwargs)
    return ProviderDetails.model_validate(payload)


def test_schema_accepts_supported_prompt_cache_settings():
    assert _details(prompt_cache="auto").prompt_cache == "auto"
    assert _details(type="anthropic", baseUrl="https://api.anthropic.com", prompt_cache="auto").prompt_cache == "auto"
    # Provider-level auto on OpenRouter is scoped to anthropic/* and google/gemini*.
    _details(prompt_cache="auto", models={"openai/gpt-5": {}, "anthropic/claude": {"prompt_cache": "off"}})
    _details(models={"anthropic/claude": {"prompt_cache": "auto"}, "google/gemini-2.5": {"prompt_cache": "auto"}})
    _details(baseUrl="https://proxy.example/v1", prompt_cache="off", models={"m": {"prompt_cache": "off"}})
    assert _details().prompt_cache is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"baseUrl": "https://proxy.example/v1", "prompt_cache": "auto"},
        {"baseUrl": "https://proxy.example/v1", "models": {"claude": {"prompt_cache": "auto"}}},
        {"models": {"openai/gpt-5": {"prompt_cache": "auto"}}},
        {"models": {"anthropic/claude": {"prompt_cache": "auto", "api_type": "responses"}}},
        {"models": {"anthropic/claude": {"prompt_cache": "on"}}},
        {"prompt_cache": "on"},
    ],
)
def test_schema_rejects_unsupported_prompt_cache_settings(kwargs):
    with pytest.raises(ValueError, match="prompt_cache"):
        _details(**kwargs)


# --- Client markers survive dialect translation ---


def test_openai_to_anthropic_keeps_client_markers():
    openai_payload = {
        "model": "m",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}]},
            {"role": "developer", "content": "dev"},
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "a", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t1",
             "content": [{"type": "text", "text": "42", "cache_control": EPHEMERAL}]},
        ],
        "tools": [{"type": "function", "function": {"name": "a", "parameters": {"type": "object"}},
                   "cache_control": EPHEMERAL}],
    }

    payload = _openai_request_to_anthropic_payload(openai_payload)

    assert payload["system"] == [
        {"type": "text", "text": "sys", "cache_control": EPHEMERAL},
        {"type": "text", "text": "dev"},
    ]
    assert payload["messages"][0]["content"][0]["cache_control"] == EPHEMERAL
    tool_result = payload["messages"][-1]["content"][0]
    assert tool_result["content"] == [{"type": "text", "text": "42", "cache_control": EPHEMERAL}]
    assert payload["tools"][0]["cache_control"] == EPHEMERAL


def test_openai_to_anthropic_without_markers_keeps_string_system():
    payload = _openai_request_to_anthropic_payload({
        "model": "m",
        "messages": [
            {"role": "system", "content": "a"},
            {"role": "system", "content": [{"type": "text", "text": "b"}]},
            {"role": "user", "content": "hi"},
        ],
        "tools": [{"type": "function", "function": {"name": "a"}}],
    })

    assert payload["system"] == "a\n\nb"
    assert payload["messages"][0]["content"] == [{"type": "text", "text": "hi"}]
    assert "cache_control" not in payload["tools"][0]


def test_anthropic_to_openai_keeps_client_markers_and_removal_restores_old_shape():
    anthropic_payload = {
        "model": "claude",
        "system": [{"type": "text", "text": "sys"}, {"type": "text", "text": "tail", "cache_control": EPHEMERAL}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "a", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "42", "cache_control": EPHEMERAL}]},
        ],
    }

    payload, _ = _anthropic_request_to_openai_payload(anthropic_payload)

    assert payload["messages"][0]["content"] == [
        {"type": "text", "text": "sys"},
        {"type": "text", "text": "tail", "cache_control": EPHEMERAL},
    ]
    assert payload["messages"][1]["content"] == [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]
    assert payload["messages"][3]["content"] == [{"type": "text", "text": "42", "cache_control": EPHEMERAL}]

    unmarked = copy.deepcopy(anthropic_payload)
    unmarked["system"] = [{"type": "text", "text": "sys"}, {"type": "text", "text": "tail"}]
    unmarked["messages"][0]["content"][0].pop("cache_control")
    unmarked["messages"][2]["content"][0].pop("cache_control")
    legacy_payload, _ = _anthropic_request_to_openai_payload(unmarked)
    assert legacy_payload["messages"][0]["content"] == "systail"
    assert _anthropic_request_to_openai_payload(remove_cache_markers(anthropic_payload))[0] == legacy_payload


def test_cache_write_tokens_are_billed_at_input_rate_without_surcharge():
    # Cache-write surcharge is deferred: without upstream usage.cost the local
    # cost bills cache-creation tokens at the plain input rate.
    usage = _anthropic_usage_to_openai_usage({
        "input_tokens": 100,
        "cache_creation_input_tokens": 2000,
        "cache_read_input_tokens": 500,
        "output_tokens": 50,
    })

    assert "cost" not in usage
    cost = calculate_model_cost_usd(
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
        rates=ModelCostRates(3.0, 15.0, cached_input_rate=0.3),
    )
    assert cost == pytest.approx((2100 * 3.0 + 500 * 0.3 + 50 * 15.0) / 1_000_000)


def test_translator_debug_shows_unmarked_requests():
    from llm_gateway_core.services.translator_debug import build_translation_steps

    anthropic_body = {
        "model": "m",
        "max_tokens": 10,
        "system": [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]}],
    }
    steps = build_translation_steps("anthropic", "openai", anthropic_body, None)
    assert steps[2]["payload"]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]

    openai_body = {
        "model": "m",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}]},
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]},
        ],
    }
    steps = build_translation_steps("openai", "anthropic", openai_body, None)
    assert not has_client_cache_markers(steps[3]["payload"])
    assert steps[3]["payload"]["system"] == "sys"


def test_fusion_anthropic_member_gets_unmarked_payload():
    from unittest.mock import AsyncMock, patch

    from llm_gateway_core.services.fusion_ensemble import FusionEnsembleService

    config_loader = SimpleNamespace(
        providers_config={"claude": SimpleNamespace(baseUrl="https://a.example", apikey="K", type="anthropic")}
    )
    service = FusionEnsembleService(config_loader, cost_rate_registry={})
    response = {
        "id": "msg",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}]},
        {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]},
    ]
    request_mock = AsyncMock(return_value=(response, None))
    with patch("llm_gateway_core.services.fusion_ensemble.make_llm_request", request_mock):
        from tests._async_compat import run_async

        run_async(service._raw_chat_call(
            {"provider": "claude", "model": "claude-x"}, messages, None, {}, SimpleNamespace(state=SimpleNamespace())
        ))

    payload = request_mock.await_args.args[3]
    assert not has_client_cache_markers(payload)
    assert payload["system"] == "sys"


def test_removal_keeps_pre_f3_shape_for_non_text_tool_parts():
    # The translation serializes non-text tool parts to JSON text; before F3
    # the client marker stayed inside that text, so removal must not touch it.
    image_part = {"type": "image_url", "image_url": {"url": "u"}, "cache_control": EPHEMERAL}
    payload = {
        "model": "m",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1",
             "content": [{"type": "text", "text": "r", "cache_control": EPHEMERAL}, image_part]},
        ],
    }

    translated = _openai_request_to_anthropic_payload(remove_cache_markers(payload))

    tool_result = translated["messages"][-1]["content"][0]
    assert tool_result["content"] == [
        {"type": "text", "text": "r"},
        {"type": "text", "text": json.dumps(image_part, ensure_ascii=False)},
    ]
