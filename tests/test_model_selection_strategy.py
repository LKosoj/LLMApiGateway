import logging
import random
from types import SimpleNamespace

import pytest

from llm_gateway_core.services.model_selection_strategy import (
    StrategyPriceMissingError,
    expected_completion_tokens,
    order_by_strategy,
)
from llm_gateway_core.services.upstream_latency_stats import UpstreamLatencyStats
from llm_gateway_core.utils.usage_tracking import (
    build_model_cost_rate_registry,
    calculate_model_cost_usd,
)


class _FixedRandom(random.Random):
    def __init__(self, value: float, index: int = 0) -> None:
        super().__init__(0)
        self._value = value
        self._index = index

    def random(self) -> float:
        return self._value

    def randrange(self, *_args, **_kwargs) -> int:
        return self._index


NO_EXPLORE = _FixedRandom(0.99)


def _rules(*pairs: str) -> list[dict]:
    return [{"provider": pair.split("/")[0], "model": pair.split("/")[1]} for pair in pairs]


def _names(rules: list[dict]) -> list[str]:
    return [f"{rule['provider']}/{rule['model']}" for rule in rules]


def _providers(models: dict[str, dict]) -> dict:
    return {"p": SimpleNamespace(models=models, usage_cost_currency="USD", usage_cost_units_per_usd=None)}


def _order(rules, strategy, *, providers=None, stats=None, body=None, prompt_tokens=None, is_streaming=False):
    providers = providers or {}
    return order_by_strategy(
        rules,
        strategy,
        is_streaming=is_streaming,
        latency_stats=stats or UpstreamLatencyStats(rng=NO_EXPLORE),
        providers_config=providers,
        cost_rate_registry=build_model_cost_rate_registry(providers),
        request_body=body or {},
        prompt_tokens=prompt_tokens,
    )


def test_ordered_keeps_config_order() -> None:
    rules = _rules("p/a", "p/b")

    assert _names(_order(rules, "ordered")) == ["p/a", "p/b"]


def test_cheapest_sorts_by_expected_request_cost() -> None:
    providers = _providers({
        "expensive": {"input_rate": 10, "output_rate": 30},
        "cheap": {"input_rate": 0.1, "output_rate": 0.3},
        "middle": {"input_rate": 1, "output_rate": 3},
    })

    ordered = _order(_rules("p/expensive", "p/cheap", "p/middle"), "cheapest", providers=providers, prompt_tokens=1000)

    assert _names(ordered) == ["p/cheap", "p/middle", "p/expensive"]


def test_cheapest_uses_max_tokens_for_the_completion_estimate() -> None:
    # Cheap input but expensive output vs the opposite.
    providers = _providers({
        "cheap-input": {"input_rate": 0.1, "output_rate": 100},
        "cheap-output": {"input_rate": 5, "output_rate": 0.1},
    })
    rules = _rules("p/cheap-input", "p/cheap-output")

    one_to_one = _order(rules, "cheapest", providers=providers, prompt_tokens=1000)
    short_answer = _order(rules, "cheapest", providers=providers, prompt_tokens=1000, body={"max_tokens": 1})

    assert _names(one_to_one) == ["p/cheap-output", "p/cheap-input"]
    assert _names(short_answer) == ["p/cheap-input", "p/cheap-output"]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({}, 700),
        ({"max_tokens": 50}, 50),
        ({"max_completion_tokens": 60}, 60),
        ({"max_output_tokens": 70}, 70),
        ({"max_tokens": True}, 700),
    ],
)
def test_expected_completion_tokens(body, expected) -> None:
    assert expected_completion_tokens(body, 700) == expected


def test_cheapest_treats_runtime_cost_free_model_as_zero() -> None:
    providers = _providers({
        "cheap": {"input_rate": 0.1, "output_rate": 0.1},
        "x:free": {"input_rate": 5, "output_rate": 15, "runtime_cost_free": True},
    })

    ordered = _order(_rules("p/cheap", "p/x:free"), "cheapest", providers=providers, prompt_tokens=100)

    assert _names(ordered) == ["p/x:free", "p/cheap"]


def test_cheapest_keeps_config_order_for_equal_prices() -> None:
    providers = _providers({
        "b": {"input_rate": 1, "output_rate": 1},
        "a": {"input_rate": 1, "output_rate": 1},
    })

    assert _names(_order(_rules("p/b", "p/a"), "cheapest", providers=providers, prompt_tokens=10)) == ["p/b", "p/a"]


def test_cheapest_without_price_at_request_time_fails_loudly() -> None:
    providers = _providers({"a": {"input_rate": 1, "output_rate": 1}})

    with pytest.raises(StrategyPriceMissingError, match="p/unpriced"):
        _order(_rules("p/a", "p/unpriced"), "cheapest", providers=providers, prompt_tokens=10)


def test_runtime_cost_free_does_not_change_accounting_rates() -> None:
    providers = _providers({"x:free": {"input_rate": 5, "output_rate": 15, "runtime_cost_free": True}})
    rates = build_model_cost_rate_registry(providers)[("p", "x:free")]

    assert rates.input_rate == 5 and rates.output_rate == 15
    assert calculate_model_cost_usd(prompt_tokens=1_000_000, completion_tokens=0, rates=rates) == 5


def test_fastest_puts_measured_pairs_first_by_speed_and_keeps_unmeasured_in_config_order() -> None:
    stats = UpstreamLatencyStats(rng=NO_EXPLORE)
    for _ in range(3):
        stats.record_ttft("p", "slow", 900)
        stats.record_ttft("p", "fast", 100)

    ordered = _order(_rules("p/new-1", "p/slow", "p/new-2", "p/fast"), "fastest", stats=stats, is_streaming=True)

    assert _names(ordered) == ["p/fast", "p/slow", "p/new-1", "p/new-2"]


def test_fastest_without_statistics_keeps_config_order() -> None:
    ordered = _order(_rules("p/a", "p/b", "p/c"), "fastest")

    assert _names(ordered) == ["p/a", "p/b", "p/c"]


def test_fastest_uses_the_bucket_of_the_request_kind() -> None:
    stats = UpstreamLatencyStats(rng=NO_EXPLORE)
    for _ in range(3):
        stats.record_ttft("p", "a", 900)
        stats.record_ttft("p", "b", 100)
        stats.record_ms_per_token("p", "a", 1000, 100)
        stats.record_ms_per_token("p", "b", 9000, 100)

    rules = _rules("p/a", "p/b")

    assert _names(_order(rules, "fastest", stats=stats, is_streaming=True)) == ["p/b", "p/a"]
    assert _names(_order(rules, "fastest", stats=stats, is_streaming=False)) == ["p/a", "p/b"]


def test_fastest_exploration_moves_an_unmeasured_pair_to_front(caplog) -> None:
    stats = UpstreamLatencyStats(rng=_FixedRandom(0.01, index=1))
    for _ in range(3):
        stats.record_ttft("p", "fast", 100)

    with caplog.at_level(logging.INFO, logger="llm_gateway_core.services.model_selection_strategy"):
        ordered = _order(_rules("p/fast", "p/new-1", "p/new-2"), "fastest", stats=stats, is_streaming=True)

    assert _names(ordered) == ["p/new-2", "p/fast", "p/new-1"]
    assert "strategy=fastest exploration: moved p/new-2 to front" in caplog.text


def test_fastest_exploration_without_unmeasured_pairs_picks_from_the_rest() -> None:
    stats = UpstreamLatencyStats(rng=_FixedRandom(0.01, index=0))
    for _ in range(3):
        stats.record_ttft("p", "fast", 100)
        stats.record_ttft("p", "slow", 900)

    ordered = _order(_rules("p/slow", "p/fast"), "fastest", stats=stats, is_streaming=True)

    assert _names(ordered) == ["p/slow", "p/fast"]


def test_fastest_without_exploration_logs_nothing(caplog) -> None:
    with caplog.at_level(logging.INFO, logger="llm_gateway_core.services.model_selection_strategy"):
        _order(_rules("p/a", "p/b"), "fastest")

    assert "exploration" not in caplog.text


def test_fastest_exploration_re_measures_a_measured_pair_despite_an_unmeasured_one() -> None:
    # "p/never" stays unmeasured forever (it never succeeds); "p/slow" must still get turns.
    stats = UpstreamLatencyStats(rng=random.Random(7))
    for _ in range(3):
        stats.record_ttft("p", "fast", 100)
        stats.record_ttft("p", "slow", 900)
    rules = _rules("p/fast", "p/slow", "p/never")

    fronts = [_order(rules, "fastest", stats=stats, is_streaming=True)[0]["model"] for _ in range(2000)]

    assert fronts.count("slow") > 0
    assert fronts.count("never") > 0
    assert fronts.count("fast") > fronts.count("slow") + fronts.count("never")


def test_fastest_exploration_without_unmeasured_priority_picks_any_non_first_pair() -> None:
    # 0.01 < EXPLORATION_RATE explores, then 0.9 >= share skips the unmeasured-only pool.
    class _Sequence(random.Random):
        def __init__(self) -> None:
            super().__init__(0)
            self._values = iter([0.01, 0.9])

        def random(self) -> float:
            return next(self._values)

        def randrange(self, *_args, **_kwargs) -> int:
            return 0

    stats = UpstreamLatencyStats(rng=_Sequence())
    for _ in range(3):
        stats.record_ttft("p", "fast", 100)
        stats.record_ttft("p", "slow", 900)

    ordered = _order(_rules("p/fast", "p/slow", "p/never"), "fastest", stats=stats, is_streaming=True)

    assert _names(ordered) == ["p/slow", "p/fast", "p/never"]
