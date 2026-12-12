"""Order of a fallback chain before each request: ``ordered``, ``fastest``, ``cheapest``, ``lkgp``, ``p2c`` or ``least-used``."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from ..utils.usage_tracking import ModelCostRates, calculate_model_cost_usd
from .upstream_latency_stats import SUCCESS_RATE_FLOOR, UpstreamLatencyStats
from .upstream_routing_state import LEAST_USED_WINDOW_SECONDS, UpstreamRoutingState

logger = logging.getLogger(__name__)

_COMPLETION_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")


class StrategyPriceMissingError(RuntimeError):
    """A cheapest-strategy target has no providers.json price at request time."""


def expected_completion_tokens(request_body: Mapping[str, Any], prompt_tokens: int) -> int:
    """The request's output limit, or one completion token per prompt token."""
    for field_name in _COMPLETION_LIMIT_FIELDS:
        value = request_body.get(field_name)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return prompt_tokens


def _is_runtime_cost_free(providers_config: Mapping[str, Any], provider: str, model: str) -> bool:
    provider_config = providers_config.get(provider)
    models = (
        provider_config.get("models")
        if isinstance(provider_config, Mapping)
        else getattr(provider_config, "models", None)
    )
    metadata = models.get(model) if isinstance(models, Mapping) else None
    return isinstance(metadata, Mapping) and metadata.get("runtime_cost_free") is True


def _order_fastest(
    rules: list[dict], *, is_streaming: bool, latency_stats: UpstreamLatencyStats
) -> list[dict]:
    estimates = [
        latency_stats.estimate(rule.get("provider"), rule.get("model"), is_streaming=is_streaming)
        for rule in rules
    ]
    # Pairs without enough samples keep their config order after the measured ones.
    order = sorted(
        range(len(rules)),
        key=lambda index: (0, estimates[index], index)
        if estimates[index] is not None
        else (1, 0.0, index),
    )
    ordered = [rules[index] for index in order]
    if all(estimate is None for estimate in estimates):
        logger.debug("strategy=fastest has no latency samples yet; using the configured order.")
    if len(ordered) > 1 and latency_stats.should_explore():
        # Measured pairs off the front must be re-measured too, or a stale slow
        # estimate never recovers; unmeasured pairs get only a share of the turns.
        candidates = list(range(1, len(ordered)))
        unmeasured = [position for position in candidates if estimates[order[position]] is None]
        if unmeasured and latency_stats.should_explore_unmeasured():
            candidates = unmeasured
        explored = ordered.pop(candidates[latency_stats.choose_index(len(candidates))])
        ordered.insert(0, explored)
        logger.info(
            "strategy=fastest exploration: moved %s/%s to front",
            explored.get("provider"),
            explored.get("model"),
        )
    return ordered


def _order_cheapest(
    rules: list[dict],
    *,
    providers_config: Mapping[str, Any],
    cost_rate_registry: Mapping[tuple[str, str], Any],
    prompt_tokens: int,
    completion_tokens: int,
) -> list[dict]:
    costs: list[float] = []
    for rule in rules:
        provider, model = rule.get("provider"), rule.get("model")
        rates = cost_rate_registry.get((provider, model))
        if not isinstance(rates, ModelCostRates):
            raise StrategyPriceMissingError(
                f"No price for {provider}/{model} under strategy=cheapest."
            )
        if _is_runtime_cost_free(providers_config, provider, model):
            costs.append(0.0)
            continue
        costs.append(
            calculate_model_cost_usd(
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, rates=rates
            )
        )
    return [rules[index] for index in sorted(range(len(rules)), key=lambda index: (costs[index], index))]


def _move_to_front(rules: list[dict], provider: str, model: str) -> list[dict]:
    """``rules`` with the first ``(provider, model)`` entry moved to the front; unchanged if absent."""
    for index, rule in enumerate(rules):
        if rule.get("provider") == provider and rule.get("model") == model:
            return [rule, *rules[:index], *rules[index + 1:]]
    return rules


def _order_lkgp(
    rules: list[dict], *, routing_state: UpstreamRoutingState, memory_key: tuple[str, str]
) -> list[dict]:
    remembered = routing_state.last_good_target(memory_key)
    if remembered is None:
        return rules
    # A target a config reload dropped from the chain simply does not match.
    return _move_to_front(rules, *remembered)


def _p2c_wins(
    first: tuple[float | None, float], second: tuple[float | None, float]
) -> bool:
    """Whether the earlier-configured candidate beats the later one.

    Each candidate is ``(latency estimate or None, success rate or 1.0)``.
    The score is latency / success rate, the expected time to a good answer.
    """
    (first_latency, first_rate), (second_latency, second_rate) = first, second
    if first_latency is not None and second_latency is not None:
        first_score = first_latency / max(first_rate, SUCCESS_RATE_FLOOR)
        second_score = second_latency / max(second_rate, SUCCESS_RATE_FLOOR)
        return first_score <= second_score
    return first_rate >= second_rate


def _order_p2c(
    rules: list[dict], *, is_streaming: bool, latency_stats: UpstreamLatencyStats
) -> list[dict]:
    if len(rules) < 2:
        return rules
    first_index, second_index = latency_stats.sample_two(len(rules))
    candidates: list[tuple[float | None, float]] = []
    for index in (first_index, second_index):
        provider, model = rules[index].get("provider"), rules[index].get("model")
        rate = latency_stats.success_rate(provider, model)
        candidates.append(
            (
                latency_stats.estimate(provider, model, is_streaming=is_streaming),
                1.0 if rate is None else rate,
            )
        )
    winner = first_index if _p2c_wins(candidates[0], candidates[1]) else second_index
    return [rules[winner], *rules[:winner], *rules[winner + 1:]]


def _order_least_used(rules: list[dict], *, routing_state: UpstreamRoutingState) -> list[dict]:
    counts = routing_state.request_counts(
        [(rule.get("provider"), rule.get("model")) for rule in rules], LEAST_USED_WINDOW_SECONDS
    )
    # min() keeps the first of equal counts, i.e. the config order decides ties.
    index = min(
        range(len(rules)),
        key=lambda position: counts[(rules[position].get("provider"), rules[position].get("model"))],
    )
    return [rules[index], *rules[:index], *rules[index + 1:]]


def order_by_strategy(
    rules: Sequence[dict],
    strategy: str,
    *,
    is_streaming: bool,
    latency_stats: UpstreamLatencyStats,
    providers_config: Mapping[str, Any],
    cost_rate_registry: Mapping[tuple[str, str], Any],
    request_body: Mapping[str, Any],
    prompt_tokens: int | None,
    routing_state: UpstreamRoutingState | None = None,
    memory_key: tuple[str, str] | None = None,
) -> list[dict]:
    """Return ``rules`` in the order the strategy wants them tried.

    ``prompt_tokens`` is required only for ``cheapest``; ``lkgp`` needs
    ``routing_state`` and ``memory_key``; ``least-used`` needs ``routing_state``.
    """
    rules = list(rules)
    if strategy == "least-used":
        if routing_state is None:
            raise ValueError("strategy=least-used needs the routing state.")
        return _order_least_used(rules, routing_state=routing_state) if rules else rules
    if strategy == "p2c":
        return _order_p2c(rules, is_streaming=is_streaming, latency_stats=latency_stats)
    if strategy == "lkgp":
        if routing_state is None or memory_key is None:
            raise ValueError("strategy=lkgp needs the routing state and a memory key.")
        return _order_lkgp(rules, routing_state=routing_state, memory_key=memory_key)
    if strategy == "fastest":
        return _order_fastest(rules, is_streaming=is_streaming, latency_stats=latency_stats)
    if strategy == "cheapest":
        if prompt_tokens is None:
            raise ValueError("strategy=cheapest needs a prompt token estimate.")
        return _order_cheapest(
            rules,
            providers_config=providers_config,
            cost_rate_registry=cost_rate_registry,
            prompt_tokens=prompt_tokens,
            completion_tokens=expected_completion_tokens(request_body, prompt_tokens),
        )
    if strategy == "ordered":
        return rules
    raise ValueError(f"Unknown fallback strategy '{strategy}'.")
