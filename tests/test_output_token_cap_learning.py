"""Learned output-token ceiling for a (provider, model) pair.

When an upstream refuses the request's completion limit and names its maximum
(``Expected a value <= 4096``), the gateway retries once with the limit lowered
to that ceiling and remembers it per (provider, model), so later requests skip
the doomed attempt. Context-window overflows are not a ceiling.
"""

import unittest
from unittest.mock import Mock

from llm_gateway_core.services.error_classifier import (
    clamp_completion_limit,
    parse_completion_token_cap_from_error,
)
from llm_gateway_core.services.request_handler import RequestErrorDetail
from llm_gateway_core.services.upstream_routing_state import UpstreamRoutingState
from tests.test_chat_dispatch_ratelimit_headers import _ChatRateLimitHeaderScenario

OPENAI_TEXT = (
    "Invalid 'max_tokens': integer above maximum value. Expected a value <= 4096, "
    "but got 100000 instead."
)
ANTHROPIC_TEXT = (
    '{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: 100000 > 64000, '
    'which is the maximum allowed number of output tokens for claude-sonnet-4-5-20250929"}}'
)
OVERFLOW_TEXT = (
    "This model's maximum context length is 8192 tokens. However, you requested 100050 tokens "
    "(50 in the messages, 100000 in the completion). Please reduce the length."
)

POSITIVE_CASES = (
    (OPENAI_TEXT, 4096),
    (
        "max_tokens is too large: 100000. This model supports at most 4096 completion tokens, "
        "whereas you provided 100000.",
        4096,
    ),
    (
        "Invalid 'max_output_tokens': integer above maximum value. Expected a value <= 32768, "
        "but got 99999 instead.",
        32768,
    ),
    (ANTHROPIC_TEXT, 64000),
    (
        "`max_tokens` must be less than or equal to `8192`, the maximum value for `max_tokens` "
        "is less than the `context_window` for this model",
        8192,
    ),
    ("Invalid max_tokens value, the valid range of max_tokens is [1, 8192]", 8192),
    (
        "[{'type': 'less_than_equal', 'loc': ('body', 'max_tokens'), "
        "'msg': 'Input should be less than or equal to 8192', 'input': 100000}]",
        8192,
    ),
    ("max_completion_tokens: Input should be less than or equal to 16,384", 16384),
    ("max_tokens must be <= 16384", 16384),
    ("max_tokens cannot exceed 8192", 8192),
    ("'max_output_tokens' value cannot exceed 32768.", 32768),
    (
        "1 validation error for ChatCompletionRequest\nmax_tokens\n  Input should be less than or equal to "
        "8192 [type=less_than_equal, input_value=100000, input_type=int]",
        8192,
    ),
    (
        '{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":"{\\"error\\":'
        '{\\"message\\":\\"Invalid \'max_tokens\': integer above maximum value. '
        'Expected a value <= 4096 ...\\"}}"}}}',
        4096,
    ),
)

NEGATIVE_CASES = (
    "max_tokens must be at least 1",
    "Invalid 'max_output_tokens': integer below minimum value. Expected a value >= 16, but got 1 instead.",
    "max_tokens must be a positive integer",
    "`max_tokens` must be greater than `thinking.budget_tokens`",
    "Rate limit reached for model: limit 6000 tokens per minute",
    # A neighbouring field's bound in a multi-error pydantic/vLLM response.
    "[{'type': 'less_than_equal', 'loc': ('body', 'temperature'), 'msg': 'Input should be less than "
    "or equal to 2', 'input': 5}, {'type': 'missing', 'loc': ('body', 'max_tokens'), 'msg': 'Field required'}]",
    "[{'type': 'greater_than_equal', 'loc': ('body', 'max_tokens'), 'msg': 'Input should be greater than "
    "or equal to 1', 'input': 0}, {'type': 'less_than_equal', 'loc': ('body', 'top_k'), "
    "'msg': 'Input should be less than or equal to 100', 'input': 500}]",
    "2 validation errors for ChatCompletionRequest\nmax_tokens\n  Input should be greater than or equal to 1 "
    "[type=greater_than_equal]\nn\n  Input should be less than or equal to 4 [type=less_than_equal]",
    "2 validation errors for ChatCompletionRequest\ntemperature\n  Input should be less than or equal to 2 "
    "[type=less_than_equal]\nmax_tokens\n  Input should be greater than or equal to 1 [type=greater_than_equal]",
    # A combined prompt+output bound is a context limit, not an output ceiling.
    "max_tokens plus the prompt cannot exceed 8192 tokens in total",
    "Sum of max_tokens and input tokens must not exceed 8192",
    "max_tokens cannot exceed 8192 in total",
    "max_tokens cannot exceed 8,192 tokens in total",
    "the sum of prompt tokens and max_tokens cannot exceed 8192",
    "prompt + max_tokens cannot exceed 8192",
    # Another field's bound after the cap field is named.
    "`inputs` tokens + `max_tokens` must be <= 8193",
    "prompt tokens + max_tokens must be less than or equal to 8192",
    "The sum of prompt and max_tokens must be at most 4096",
    "prompt + `max_tokens` cannot exceed 8192",
    "sum of the prompt length and the max_tokens value cannot exceed 4096",
    "max_tokens must not exceed 8192 including prompt",
    # What the context window leaves for the output, not a fixed ceiling.
    "max_tokens must be <= 4096 (context_length - input_length)",
    "max_tokens must not exceed 8192 minus input length",
    # A rate, not a ceiling.
    "This tier allows at most 3 output tokens per second",
    "max_tokens is set; top_p must not exceed 1",
    "max_tokens invalid. Also: batch size cannot exceed 16",
)

OVERFLOW_CASES = (
    OVERFLOW_TEXT,
    "'max_tokens' or 'max_completion_tokens' is too large: 100000. This model's maximum context "
    "length is 8192 tokens and your request has 50 input tokens (100000 > 8192 - 50).",
    "This endpoint's maximum context length is 32768 tokens. However, you requested about 100030 "
    "tokens (30 of text input, 100000 in the output).",
    "prompt is too long: 250000 tokens > 200000 maximum",
)


class OutputTokenCapParserTests(unittest.TestCase):
    def test_real_provider_messages_yield_the_ceiling(self):
        for text, expected in POSITIVE_CASES:
            for status in (400, 422):
                with self.subTest(text=text[:50], status=status):
                    self.assertEqual(
                        parse_completion_token_cap_from_error(RequestErrorDetail(text, status_code=status)),
                        expected,
                    )

    def test_context_overflow_texts_are_not_a_ceiling(self):
        for text in OVERFLOW_CASES:
            with self.subTest(text=text[:50]):
                self.assertIsNone(
                    parse_completion_token_cap_from_error(RequestErrorDetail(text, status_code=400))
                )

    def test_lower_bound_and_non_limit_messages_are_ignored(self):
        for text in NEGATIVE_CASES:
            with self.subTest(text=text[:50]):
                self.assertIsNone(
                    parse_completion_token_cap_from_error(RequestErrorDetail(text, status_code=400))
                )

    def test_zero_or_negative_ceiling_is_ignored(self):
        self.assertIsNone(
            parse_completion_token_cap_from_error(
                RequestErrorDetail("max_tokens must be less than or equal to 0", status_code=400)
            )
        )

    def test_only_400_and_422_statuses_count(self):
        for status in (429, 500, 401):
            with self.subTest(status=status):
                self.assertIsNone(
                    parse_completion_token_cap_from_error(RequestErrorDetail(OPENAI_TEXT, status_code=status))
                )
        # A bare string carries no status, so it is not known to be a parameter refusal.
        self.assertIsNone(parse_completion_token_cap_from_error(OPENAI_TEXT))

    def test_stream_error_reads_the_ceiling_from_diagnostic_detail(self):
        error = RequestErrorDetail(
            "Upstream request failed with HTTP status 400.",
            status_code=400,
            diagnostic_detail=(
                "Upstream request failed with HTTP status 400. Provider error: "
                '{"error":{"message":"max_tokens: 100000 > 64000, which is the maximum allowed '
                'number of output tokens"}}'
            ),
        )
        self.assertEqual(parse_completion_token_cap_from_error(error), 64000)

    def test_none_and_empty_errors_return_none(self):
        self.assertIsNone(parse_completion_token_cap_from_error(None))
        self.assertIsNone(parse_completion_token_cap_from_error(RequestErrorDetail("", status_code=400)))


class ClampCompletionLimitTests(unittest.TestCase):
    def test_lowers_every_present_field_above_the_cap(self):
        payload = {"max_tokens": 100000, "max_completion_tokens": 50000, "model": "m"}
        self.assertEqual(clamp_completion_limit(payload, 4096), ["max_tokens", "max_completion_tokens"])
        self.assertEqual((payload["max_tokens"], payload["max_completion_tokens"]), (4096, 4096))

    def test_responses_field_is_lowered(self):
        payload = {"max_output_tokens": 99999}
        self.assertEqual(clamp_completion_limit(payload, 32768), ["max_output_tokens"])
        self.assertEqual(payload["max_output_tokens"], 32768)

    def test_never_raises_a_limit_and_never_adds_a_field(self):
        payload = {"max_tokens": 2000}
        self.assertEqual(clamp_completion_limit(payload, 4096), [])
        self.assertEqual(payload, {"max_tokens": 2000})
        empty: dict = {}
        self.assertEqual(clamp_completion_limit(empty, 4096), [])
        self.assertEqual(empty, {})

    def test_non_numeric_and_bool_values_are_left_alone(self):
        payload = {"max_tokens": "100000", "max_completion_tokens": True, "max_output_tokens": None}
        self.assertEqual(clamp_completion_limit(payload, 4096), [])
        self.assertEqual(
            payload, {"max_tokens": "100000", "max_completion_tokens": True, "max_output_tokens": None}
        )


class OutputTokenCapRoutingStateTests(unittest.TestCase):
    def test_cap_is_remembered_per_provider_and_model(self):
        state = UpstreamRoutingState()
        self.assertIsNone(state.output_token_cap("groq", "groq-model"))

        self.assertEqual(state.record_output_token_cap("groq", "groq-model", 4096), 4096)

        self.assertEqual(state.output_token_cap("groq", "groq-model"), 4096)
        self.assertIsNone(state.output_token_cap("groq", "other-model"))
        self.assertIsNone(state.output_token_cap("other-provider", "groq-model"))

    def test_smaller_ceiling_wins_and_larger_is_ignored(self):
        state = UpstreamRoutingState()
        state.record_output_token_cap("groq", "m", 8192)
        self.assertEqual(state.record_output_token_cap("groq", "m", 4096), 4096)
        self.assertEqual(state.record_output_token_cap("groq", "m", 16384), 4096)
        self.assertEqual(state.output_token_cap("groq", "m"), 4096)

    def test_cap_is_shared_across_upstream_keys(self):
        state = UpstreamRoutingState()
        state.record_failure("groq", "m", "key-a", "boom", temporary=False, apply_penalty=False)
        state.record_output_token_cap("groq", "m", 4096)
        state.record_failure("groq", "m", "key-b", "boom", temporary=False, apply_penalty=False)

        rows = state.get_status_rows()
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["learned_output_token_cap"] == 4096 for row in rows))

    def test_status_rows_report_none_for_untouched_models(self):
        state = UpstreamRoutingState()
        state.record_failure("groq", "m", "key-a", "boom", temporary=False, apply_penalty=False)
        self.assertIsNone(state.get_status_rows()[0]["learned_output_token_cap"])

    def test_non_positive_cap_is_rejected(self):
        state = UpstreamRoutingState()
        for cap in (0, -5):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                state.record_output_token_cap("groq", "m", cap)


def _post_chat(scenario: _ChatRateLimitHeaderScenario, **extra: object):
    body: dict = {
        "model": "gateway-model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    body.update(extra)
    return scenario.client.post(
        "/v1/chat/completions",
        json=body,
        headers={"Authorization": "Bearer test-gateway-key"},
    )


def _success_response() -> dict:
    return {
        "id": "groq-success",
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    }


def _sent(make_llm_request: Mock, field_name: str = "max_tokens") -> list[object]:
    return [call.args[3].get(field_name) for call in make_llm_request.call_args_list]


def _reject_above(ceiling: int, text: str = OPENAI_TEXT):
    async def fake_make_llm_request(*args, **_kwargs):
        limit = args[3].get("max_tokens")
        if isinstance(limit, int) and limit > ceiling:
            return None, RequestErrorDetail(text, status_code=400)
        return _success_response(), None

    return fake_make_llm_request


class OutputTokenCapDispatchTests(unittest.TestCase):
    """The configured rule leaves ``retry_count`` unset (0): any second upstream
    call proves the clamp retry did not consume a retry.
    """

    def test_rejected_limit_is_retried_once_with_the_ceiling(self):
        with _ChatRateLimitHeaderScenario(_reject_above(4096)) as scenario:
            response = _post_chat(scenario, max_tokens=100000)

            self.assertEqual(response.status_code, 200)
            self.assertEqual(_sent(scenario.make_llm_request), [100000, 4096])
            self.assertEqual(scenario.upstream_state.output_token_cap("groq", "groq-model"), 4096)

    def test_learned_cap_lowers_the_next_request_upfront(self):
        with _ChatRateLimitHeaderScenario(_reject_above(4096)) as scenario:
            first = _post_chat(scenario, max_tokens=100000)
            scenario.make_llm_request.reset_mock()
            second = _post_chat(scenario, max_tokens=100000)

            self.assertEqual((first.status_code, second.status_code), (200, 200))
            self.assertEqual(_sent(scenario.make_llm_request), [4096])

    def test_retry_happens_at_most_once_per_rule(self):
        async def always_reject(*_args, **_kwargs):
            return None, RequestErrorDetail(OPENAI_TEXT, status_code=400)

        with _ChatRateLimitHeaderScenario(always_reject) as scenario:
            response = _post_chat(scenario, max_tokens=100000)

            self.assertNotEqual(response.status_code, 200)
            self.assertEqual(_sent(scenario.make_llm_request), [100000, 4096])

    def test_cap_of_another_pair_does_not_change_the_request(self):
        with _ChatRateLimitHeaderScenario(_reject_above(100000)) as scenario:
            scenario.upstream_state.record_output_token_cap("groq", "some-other-model", 4096)
            scenario.upstream_state.record_output_token_cap("other-provider", "groq-model", 4096)

            response = _post_chat(scenario, max_tokens=100000)

            self.assertEqual(response.status_code, 200)
            self.assertEqual(_sent(scenario.make_llm_request), [100000])

    def test_context_overflow_error_does_not_trigger_a_clamp_retry(self):
        async def overflow(*_args, **_kwargs):
            return None, RequestErrorDetail(OVERFLOW_TEXT, status_code=400)

        with _ChatRateLimitHeaderScenario(overflow) as scenario:
            response = _post_chat(scenario, max_tokens=100000)

            self.assertNotEqual(response.status_code, 200)
            self.assertEqual(_sent(scenario.make_llm_request), [100000])
            self.assertIsNone(scenario.upstream_state.output_token_cap("groq", "groq-model"))

    def test_request_without_a_limit_is_not_retried(self):
        async def always_reject(*_args, **_kwargs):
            return None, RequestErrorDetail(OPENAI_TEXT, status_code=400)

        with _ChatRateLimitHeaderScenario(always_reject) as scenario:
            response = _post_chat(scenario)

            self.assertNotEqual(response.status_code, 200)
            self.assertEqual(scenario.make_llm_request.call_count, 1)
            self.assertIsNone(scenario.upstream_state.output_token_cap("groq", "groq-model"))

    def test_ceiling_not_below_request_limit_is_not_retried(self):
        async def always_reject(*_args, **_kwargs):
            return None, RequestErrorDetail(OPENAI_TEXT, status_code=400)

        with _ChatRateLimitHeaderScenario(always_reject) as scenario:
            response = _post_chat(scenario, max_tokens=2000)

            self.assertNotEqual(response.status_code, 200)
            self.assertEqual(_sent(scenario.make_llm_request), [2000])
            self.assertIsNone(scenario.upstream_state.output_token_cap("groq", "groq-model"))

    def test_stream_request_retries_with_the_ceiling_from_diagnostic_detail(self):
        async def stream_rejection(*_args, **_kwargs):
            return None, RequestErrorDetail(
                "Upstream request failed with HTTP status 400.",
                status_code=400,
                diagnostic_detail=(
                    "Upstream request failed with HTTP status 400. Provider error: "
                    '{"error":{"message":"Invalid \'max_tokens\': integer above maximum value. '
                    'Expected a value <= 8192, but got 100000 instead."}}'
                ),
            )

        with _ChatRateLimitHeaderScenario(stream_rejection) as scenario:
            _post_chat(scenario, max_tokens=100000, stream=True)

            self.assertEqual(_sent(scenario.make_llm_request), [100000, 8192])
            self.assertEqual(scenario.upstream_state.output_token_cap("groq", "groq-model"), 8192)

    def test_tool_choice_downgrade_and_cap_clamp_can_both_happen_in_one_request(self):
        tool_error = "The tool_choice parameter does not support being set to required in thinking mode"

        async def fake_make_llm_request(*args, **_kwargs):
            payload = args[3]
            if payload.get("tool_choice") == "required":
                return None, RequestErrorDetail(tool_error, status_code=400)
            if payload.get("max_tokens", 0) > 4096:
                return None, RequestErrorDetail(OPENAI_TEXT, status_code=400)
            return _success_response(), None

        with _ChatRateLimitHeaderScenario(fake_make_llm_request) as scenario:
            response = _post_chat(
                scenario,
                max_tokens=100000,
                tool_choice="required",
                tools=[
                    {
                        "type": "function",
                        "function": {"name": "f", "parameters": {"type": "object", "properties": {}}},
                    }
                ],
            )

            self.assertEqual(response.status_code, 200)
            sent = [
                (call.args[3].get("tool_choice"), call.args[3].get("max_tokens"))
                for call in scenario.make_llm_request.call_args_list
            ]
            self.assertEqual(sent, [("required", 100000), ("auto", 100000), ("auto", 4096)])


if __name__ == "__main__":
    unittest.main()
