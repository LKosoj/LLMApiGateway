"""Order of a fallback chain before each request: ``ordered``, ``fastest`` or ``cheapest``."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from ..utils.usage_tracking import ModelCostRates, calculate_model_cost_usd
from .upstream_latency_stats import UpstreamLatencyStats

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
) -> list[dict]:
    """Return ``rules`` in the order the strategy wants them tried.

    ``prompt_tokens`` is required only for ``cheapest``.
    """
    rules = list(rules)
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
