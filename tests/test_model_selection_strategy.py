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
from llm_gateway_core.services.upstream_routing_state import UpstreamRoutingState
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


class _SamplePair(random.Random):
    """Always picks the given two chain positions for p2c."""

    def __init__(self, first: int, second: int) -> None:
        super().__init__(0)
        self._pair = [first, second]

    def sample(self, population, k, **_kwargs):
        return list(self._pair)


def _p2c_stats(pair=(0, 1), *, latency=None, success=None, streaming=False) -> UpstreamLatencyStats:
    stats = UpstreamLatencyStats(rng=_SamplePair(*pair))
    for model, milliseconds in (latency or {}).items():
        for _ in range(3):
            if streaming:
                stats.record_ttft("p", model, milliseconds)
            else:
                stats.record_ms_per_token("p", model, milliseconds * 100, 100)
    for model, outcomes in (success or {}).items():
        for outcome in outcomes:
            stats.record_outcome("p", model, outcome)
    return stats


def _order(
    rules, strategy, *, providers=None, stats=None, body=None, prompt_tokens=None, is_streaming=False,
    routing_state=None, memory_key=None,
):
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
        routing_state=routing_state,
        memory_key=memory_key,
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


_KEY = ("user:1", "gw")


def _remembered(provider: str, model: str) -> UpstreamRoutingState:
    state = UpstreamRoutingState()
    state.remember_last_good_target(_KEY, provider, model)
    return state


def test_lkgp_moves_remembered_target_to_front() -> None:
    ordered = _order(
        _rules("p/a", "p/b", "p/c"), "lkgp", routing_state=_remembered("p", "c"), memory_key=_KEY
    )

    assert _names(ordered) == ["p/c", "p/a", "p/b"]


def test_lkgp_without_memory_keeps_config_order() -> None:
    ordered = _order(_rules("p/a", "p/b"), "lkgp", routing_state=UpstreamRoutingState(), memory_key=_KEY)

    assert _names(ordered) == ["p/a", "p/b"]


def test_lkgp_target_missing_from_chain_keeps_config_order() -> None:
    ordered = _order(
        _rules("p/a", "p/b"), "lkgp", routing_state=_remembered("p", "gone"), memory_key=_KEY
    )

    assert _names(ordered) == ["p/a", "p/b"]


def test_lkgp_already_first_is_noop() -> None:
    ordered = _order(
        _rules("p/a", "p/b"), "lkgp", routing_state=_remembered("p", "a"), memory_key=_KEY
    )

    assert _names(ordered) == ["p/a", "p/b"]


def test_lkgp_duplicate_pair_moves_first_matching_entry() -> None:
    rules = _rules("p/a", "p/b", "p/b")
    rules[1]["upstream_key_pool"] = "first"
    rules[2]["upstream_key_pool"] = "second"

    ordered = _order(rules, "lkgp", routing_state=_remembered("p", "b"), memory_key=_KEY)

    assert [rule.get("upstream_key_pool") for rule in ordered] == ["first", None, "second"]


def test_lkgp_without_routing_state_or_memory_key_fails_loudly() -> None:
    with pytest.raises(ValueError):
        _order(_rules("p/a"), "lkgp", memory_key=_KEY)
    with pytest.raises(ValueError):
        _order(_rules("p/a"), "lkgp", routing_state=UpstreamRoutingState())


def test_unknown_strategy_still_raises() -> None:
    with pytest.raises(ValueError):
        _order(_rules("p/a"), "nope")


def test_p2c_better_score_first_with_two_targets() -> None:
    stats = _p2c_stats(latency={"a": 500, "b": 100})

    assert _names(_order(_rules("p/a", "p/b"), "p2c", stats=stats)) == ["p/b", "p/a"]


def test_p2c_samples_two_distinct_positions_with_injected_rng() -> None:
    # Only positions 1 and 3 compete; position 2 is faster but is not drawn.
    stats = _p2c_stats((1, 3), latency={"a": 900, "b": 400, "c": 10, "d": 100})

    ordered = _order(_rules("p/a", "p/b", "p/c", "p/d"), "p2c", stats=stats)

    assert _names(ordered) == ["p/d", "p/a", "p/b", "p/c"]


def test_p2c_low_success_rate_beats_low_latency() -> None:
    stats = _p2c_stats(
        latency={"a": 100, "b": 150},
        success={"a": [True, False, False, False, False, True] * 2, "b": [True] * 5},
    )
    # a: 100 / success_rate(a) > 150 / 1.0
    assert stats.success_rate("p", "a") < 0.66

    assert _names(_order(_rules("p/a", "p/b"), "p2c", stats=stats)) == ["p/b", "p/a"]


def test_p2c_success_rate_floor_prevents_division_blowup() -> None:
    stats = _p2c_stats(latency={"a": 100, "b": 1000}, success={"a": [False] * 6, "b": [True] * 3})

    assert _names(_order(_rules("p/a", "p/b"), "p2c", stats=stats)) == ["p/b", "p/a"]


def test_p2c_unmeasured_latency_compares_by_success_rate_then_config_order() -> None:
    stats = _p2c_stats(success={"a": [False] * 3, "b": [True] * 3})
    assert _names(_order(_rules("p/a", "p/b"), "p2c", stats=stats)) == ["p/b", "p/a"]

    # Equal reliability: the config order decides.
    stats = _p2c_stats(latency={"b": 10})
    assert _names(_order(_rules("p/a", "p/b"), "p2c", stats=stats)) == ["p/a", "p/b"]


def test_p2c_unknown_targets_tie_keeps_config_order() -> None:
    assert _names(_order(_rules("p/a", "p/b", "p/c"), "p2c", stats=_p2c_stats((0, 2)))) == [
        "p/a", "p/b", "p/c",
    ]


def test_p2c_uses_stream_bucket_of_the_request() -> None:
    stats = _p2c_stats(latency={"a": 100, "b": 500}, streaming=True)
    for _ in range(3):
        stats.record_ms_per_token("p", "a", 90_000, 100)
        stats.record_ms_per_token("p", "b", 10_000, 100)

    rules = _rules("p/a", "p/b")
    assert _names(_order(rules, "p2c", stats=stats, is_streaming=True)) == ["p/a", "p/b"]
    assert _names(_order(rules, "p2c", stats=stats, is_streaming=False)) == ["p/b", "p/a"]


def test_p2c_single_target_unchanged() -> None:
    assert _names(_order(_rules("p/a"), "p2c")) == ["p/a"]


def _used(**counts: int) -> UpstreamRoutingState:
    state = UpstreamRoutingState()
    for model, count in counts.items():
        for _ in range(count):
            state.record_attempt_start("p", model, "key1")
    return state


def test_least_used_puts_least_requested_pair_first() -> None:
    ordered = _order(_rules("p/a", "p/b", "p/c"), "least-used", routing_state=_used(a=5, b=3, c=1))

    assert _names(ordered) == ["p/c", "p/a", "p/b"]


def test_least_used_tie_keeps_config_order_and_rest_in_config_order() -> None:
    ordered = _order(_rules("p/a", "p/b", "p/c", "p/d"), "least-used", routing_state=_used(a=4, b=2, c=2, d=9))

    assert _names(ordered) == ["p/b", "p/a", "p/c", "p/d"]
    assert _names(_order(_rules("p/a", "p/b"), "least-used", routing_state=_used())) == ["p/a", "p/b"]


def test_least_used_sums_requests_over_all_upstream_keys_of_the_pair() -> None:
    state = UpstreamRoutingState()
    for key in ("k1", "k2", "k3"):
        state.record_attempt_start("p", "a", key)
    state.record_attempt_start("p", "b", "k1")
    state.record_attempt_start("p", "b", "k1")

    assert _names(_order(_rules("p/a", "p/b"), "least-used", routing_state=state)) == ["p/b", "p/a"]


def test_least_used_ignores_requests_older_than_the_window() -> None:
    clock = {"now": 1000.0}
    state = UpstreamRoutingState(monotonic_func=lambda: clock["now"])
    for _ in range(3):
        state.record_attempt_start("p", "a", "k1")
    clock["now"] += 3601
    state.record_attempt_start("p", "b", "k1")

    # a is idle for over an hour; b has one recent request.
    assert _names(_order(_rules("p/b", "p/a"), "least-used", routing_state=state)) == ["p/a", "p/b"]


def test_least_used_without_routing_state_fails_loudly() -> None:
    with pytest.raises(ValueError):
        _order(_rules("p/a", "p/b"), "least-used")
