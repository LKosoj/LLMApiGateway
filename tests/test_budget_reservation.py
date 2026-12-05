from pathlib import Path

import pytest

from llm_gateway_core.services.accounting import classify_billing_policy
from llm_gateway_core.utils.usage_tracking import (
    ModelCostRates,
    estimate_attempt_reservation_usd,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_accounting_policy_covers_audio_and_pdf_routes_exactly() -> None:
    for method, route_template in (
        ("POST", "/v1/audio/speech"),
        ("POST", "/v1/pdf/convert"),
        ("POST", "/v1/pdf/jobs"),
        ("GET", "/v1/pdf/jobs/{job_id}"),
    ):
        assert classify_billing_policy(method, route_template) is not None

    assert classify_billing_policy("GET", "/v1/pdf/jobs") is None
    assert classify_billing_policy("POST", "/shadow/v1/pdf/convert") is None


def test_legacy_accounting_mutation_symbols_are_removed() -> None:
    sources = {
        "auth": PROJECT_ROOT / "llm_gateway_core/middleware/auth.py",
        "chat": PROJECT_ROOT / "llm_gateway_core/middleware/chat_logging.py",
        "stream_observer": PROJECT_ROOT / "llm_gateway_core/chat/stream_observer.py",
        "operation": PROJECT_ROOT / "llm_gateway_core/api/v1/operation_proxy.py",
    }
    forbidden = {
        "auth": (
            "USD_BUDGET_RESERVATION_SUFFIXES",
            "usd_budget_reserved",
            "_reserve_usd_budget_if_needed",
        ),
        "chat": (
            "def record_tokens_usage(",
            "_usd_budget_reserved",
            "_key_tpm_limit",
        ),
        "stream_observer": (
            "def record_tokens_usage(",
            "_usd_budget_reserved",
            "_key_tpm_limit",
        ),
        "operation": (
            "def record_operation_usage(",
            "_commit_usd_budget_reservation",
        ),
    }

    for owner, source_path in sources.items():
        source = source_path.read_text(encoding="utf-8")
        assert all(symbol not in source for symbol in forbidden[owner])


# Rates are USD per 1M tokens: 1000 prompt tokens cost 0.002, 1000 completion tokens 0.01.
_RATES = ModelCostRates(input_rate=2.0, output_rate=10.0)


def _estimate(payload, *, rates=_RATES, prompt_tokens=1000, ceiling=5.0, floor=0.0001):
    return estimate_attempt_reservation_usd(
        prompt_tokens=prompt_tokens,
        payload=payload,
        rates=rates,
        ceiling_usd=ceiling,
        floor_usd=floor,
    )


def test_attempt_estimate_uses_prompt_and_max_tokens_rates() -> None:
    estimate, minimum = _estimate({"max_tokens": 1000})
    assert estimate == pytest.approx(0.012)
    assert minimum == pytest.approx(0.002)


def test_attempt_estimate_reads_max_completion_and_max_output_tokens() -> None:
    assert _estimate({"max_completion_tokens": 2000})[0] == pytest.approx(0.022)
    assert _estimate({"max_output_tokens": 3000})[0] == pytest.approx(0.032)
    # Field order wins; bool and non-positive values are ignored.
    assert _estimate({"max_tokens": 1000, "max_output_tokens": 3000})[0] == pytest.approx(0.012)
    assert _estimate({"max_tokens": True, "max_completion_tokens": 2000})[0] == pytest.approx(0.022)
    assert _estimate({"max_tokens": 0, "max_output_tokens": 3000})[0] == pytest.approx(0.032)


def test_attempt_estimate_defaults_to_4096_completion_tokens() -> None:
    assert _estimate({})[0] == pytest.approx(0.002 + 4096 * 10.0 / 1_000_000)


def test_attempt_estimate_is_capped_by_ceiling() -> None:
    estimate, minimum = _estimate({"max_tokens": 10_000_000}, ceiling=1.0)
    assert estimate == 1.0
    assert minimum == pytest.approx(0.002)


def test_attempt_estimate_without_rates_uses_ceiling() -> None:
    assert _estimate({"max_tokens": 10}, rates=None, floor=0.01) == (5.0, 0.01)
    assert _estimate({}, rates=None, ceiling=0.0, floor=0.01) == (0.0, 0.0)


def test_attempt_estimate_minimum_is_prompt_cost_bounded_by_floor_and_estimate() -> None:
    # Prompt cost below the floor -> floor.
    assert _estimate({"max_tokens": 1000}, floor=0.01)[1] == 0.01
    # Prompt cost above the floor -> prompt cost.
    assert _estimate({"max_tokens": 1000}, prompt_tokens=100_000, floor=0.01)[1] == pytest.approx(0.2)
    # Minimum never exceeds the capped estimate.
    estimate, minimum = _estimate({"max_tokens": 10}, prompt_tokens=10_000_000, ceiling=5.0)
    assert (estimate, minimum) == (5.0, 5.0)
