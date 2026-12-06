import unittest
from datetime import datetime, UTC

from llm_gateway_core.chat.model_behavior import ModelBehaviorFailureDetail
from llm_gateway_core.services.error_classifier import (
    parse_quota_reset_at_from_error,
    classify_error,
    is_confirmed_upstream_overload_error,
    is_daily_quota_exhausted_error,
    parse_learned_limit_from_error,
)
from llm_gateway_core.services.request_handler import RequestErrorDetail


class ErrorClassifierRegressionTests(unittest.TestCase):
    def test_5xx_status_patterns_use_bounded_regex(self):
        vectors = (
            ("status 500ms", "unknown"),
            ("500mb error", "unknown"),
            ("error 500 upstream", "http_500"),
            ("HTTP 500", "http_500"),
            ("500 internal server error", "http_500"),
        )

        for message, expected in vectors:
            with self.subTest(message=message):
                self.assertEqual(classify_error(message), expected)

    def test_classify_error_returns_behavior_class_verbatim(self):
        detail = ModelBehaviorFailureDetail(
            "Model returned an empty completion with no tool call.",
            behavior_class="empty_completion",
        )

        self.assertEqual(classify_error(detail), "empty_completion")


class DailyQuotaExhaustedErrorTests(unittest.TestCase):
    def test_daily_quota_exhausted_requires_both_day_and_quota_markers(self):
        self.assertTrue(
            is_daily_quota_exhausted_error("Daily quota exhausted for this model.")
        )
        self.assertTrue(
            is_daily_quota_exhausted_error(
                {"error": {"message": "You have used up your per-day allocation."}}
            )
        )
        # Day marker only, no quota/allocation/exhaustion marker.
        self.assertFalse(
            is_daily_quota_exhausted_error("Daily usage report is now available.")
        )
        # Quota marker only, no daily/per-day/today/24h marker.
        self.assertFalse(
            is_daily_quota_exhausted_error("Your quota allocation has been increased.")
        )
        self.assertFalse(is_daily_quota_exhausted_error("rate limit exceeded"))


class ConfirmedUpstreamOverloadErrorTests(unittest.TestCase):
    def test_requires_429_or_503_and_explicit_overload_message(self):
        self.assertTrue(
            is_confirmed_upstream_overload_error(
                RequestErrorDetail("request failed", status_code=429, diagnostic_detail="Concurrency limit reached.")
            )
        )
        self.assertTrue(
            is_confirmed_upstream_overload_error(
                RequestErrorDetail("request failed", status_code=503, diagnostic_detail="Server overloaded.")
            )
        )
        self.assertFalse(is_confirmed_upstream_overload_error("rate limit exceeded"))
        self.assertFalse(
            is_confirmed_upstream_overload_error(
                RequestErrorDetail("request failed", status_code=401, diagnostic_detail="Server overloaded.")
            )
        )

    def test_explicit_daily_or_monthly_quota_excludes_overload_branch(self):
        self.assertFalse(
            is_confirmed_upstream_overload_error(
                RequestErrorDetail(
                    "request failed",
                    status_code=429,
                    diagnostic_detail="Server overloaded; monthly quota exhausted.",
                )
            )
        )


class ParseQuotaResetAtFromErrorTests(unittest.TestCase):
    def test_zai_reset_time_is_read_as_beijing_time(self):
        error = RequestErrorDetail(
            'Provider error: {"error": {"code": "1308", "message": '
            '"Usage limit reached for 5 hour. Your limit will reset at 2026-12-06 10:03:25"}}',
            status_code=429,
        )

        reset_at = parse_quota_reset_at_from_error(error)

        self.assertEqual(reset_at, datetime(2026, 12, 6, 2, 3, 25, tzinfo=UTC))

    def test_error_without_reset_time_returns_none(self):
        self.assertIsNone(parse_quota_reset_at_from_error("Rate limit exceeded"))


class ParseLearnedLimitFromErrorTests(unittest.TestCase):
    def test_parse_learned_limit_from_error_ignores_ambiguous_axis(self):
        self.assertIsNone(
            parse_learned_limit_from_error("Your account limit: 500 has been reached.")
        )

    def test_parse_learned_limit_parses_comma_separated_value(self):
        result = parse_learned_limit_from_error("tokens per day limit: 10,000 exceeded")
        self.assertEqual(result, ("tpd", 10000))


if __name__ == "__main__":
    unittest.main()
