"""Observed upstream behavior per ``(provider, model)`` for ``strategy=fastest`` and ``p2c``.

Two buckets per pair: streaming requests keep TTFT in milliseconds,
non-streaming requests keep milliseconds per completion token. Both are an
EWMA held in process memory; after a restart :meth:`UpstreamLatencyStats.warm_up`
replays the last 24 hours from the usage database. ``strategy=p2c`` also uses
an EWMA of attempt outcomes (success rate); it is not warmed up.
"""

from __future__ import annotations

from collections.abc import Callable

import logging
import random
import sqlite3
import threading
import time
from datetime import datetime, timedelta, UTC
from pathlib import Path

logger = logging.getLogger(__name__)

EWMA_ALPHA = 0.2
MIN_SAMPLES = 3
EXPLORATION_RATE = 0.05
# Share of explorations that try an unmeasured pair; the rest re-measure any non-first pair.
UNMEASURED_EXPLORATION_SHARE = 0.5
# Fixed network latency dominates ms/token on short answers, so they are not measured.
MIN_COMPLETION_TOKENS_FOR_RATE = 16
# Success rate below the floor counts as the floor, so latency / rate stays finite.
SUCCESS_RATE_FLOOR = 0.05
# An outcome older than this is "unknown": a pair that stopped being picked can come back.
OUTCOME_STALE_AFTER = 900.0
WARM_UP_WINDOW = timedelta(hours=24)
USAGE_JOIN_MARGIN = timedelta(hours=1)

_STREAM = "stream"
_NON_STREAM = "non_stream"


class UpstreamLatencyStats:
    def __init__(self, rng: random.Random | None = None, monotonic_func: Callable[[], float] = time.monotonic) -> None:
        self._rng = rng or random.Random()
        self._monotonic_func = monotonic_func
        self._lock = threading.Lock()
        # (provider, model) -> (success-rate EWMA, outcome count, last outcome monotonic time)
        self._outcomes: dict[tuple[str, str], tuple[float, int, float]] = {}
        # (bucket, provider, model) -> (ewma, sample count)
        self._values: dict[tuple[str, str, str], tuple[float, int]] = {}

    def _record(self, bucket: str, provider: str, model: str, sample: float) -> None:
        key = (bucket, provider, model)
        with self._lock:
            previous = self._values.get(key)
            if previous is None:
                self._values[key] = (sample, 1)
            else:
                value, count = previous
                self._values[key] = (EWMA_ALPHA * sample + (1 - EWMA_ALPHA) * value, count + 1)

    def record_ttft(self, provider: str, model: str, ttft_ms: int | float) -> None:
        if ttft_ms < 0:
            return
        self._record(_STREAM, provider, model, float(ttft_ms))

    def record_ms_per_token(
        self, provider: str, model: str, duration_ms: int | float, completion_tokens: int
    ) -> None:
        if completion_tokens < MIN_COMPLETION_TOKENS_FOR_RATE or duration_ms < 0:
            return
        self._record(_NON_STREAM, provider, model, duration_ms / completion_tokens)

    def estimate(self, provider: str, model: str, *, is_streaming: bool) -> float | None:
        """EWMA of the pair, or ``None`` while it has fewer than ``MIN_SAMPLES``."""
        with self._lock:
            entry = self._values.get((_STREAM if is_streaming else _NON_STREAM, provider, model))
        if entry is None or entry[1] < MIN_SAMPLES:
            return None
        return entry[0]

    def record_outcome(self, provider: str, model: str, success: bool) -> None:
        """Feed one attempt outcome (1.0 / 0.0) to the success-rate EWMA of the pair."""
        sample = 1.0 if success else 0.0
        now = self._monotonic_func()
        key = (provider, model)
        with self._lock:
            previous = self._outcomes.get(key)
            # A stale history is already ignored by success_rate(); restart it
            # instead of letting old failures colour the first fresh outcome.
            if previous is None or now - previous[2] > OUTCOME_STALE_AFTER:
                self._outcomes[key] = (sample, 1, now)
            else:
                value, count, _ = previous
                self._outcomes[key] = (EWMA_ALPHA * sample + (1 - EWMA_ALPHA) * value, count + 1, now)

    def success_rate(self, provider: str, model: str) -> float | None:
        """Success-rate EWMA, or ``None`` with fewer than ``MIN_SAMPLES`` outcomes or a stale last one."""
        with self._lock:
            entry = self._outcomes.get((provider, model))
            now = self._monotonic_func()
        if entry is None or entry[1] < MIN_SAMPLES or now - entry[2] > OUTCOME_STALE_AFTER:
            return None
        return entry[0]

    def snapshot(self) -> list[dict[str, float | int | str | bool | None]]:
        """Read-only view of every measured ``(provider, model)`` pair.

        ``*_ready`` mirrors the selection rules: an estimate or success rate
        counts only with ``MIN_SAMPLES`` samples (and a fresh last outcome).
        """
        with self._lock:
            now = self._monotonic_func()
            values = dict(self._values)
            outcomes = dict(self._outcomes)
        pairs = {(provider, model) for _bucket, provider, model in values} | set(outcomes)
        rows: list[dict[str, float | int | str | bool | None]] = []
        for provider, model in sorted(pairs):
            stream = values.get((_STREAM, provider, model))
            non_stream = values.get((_NON_STREAM, provider, model))
            outcome = outcomes.get((provider, model))
            rows.append(
                {
                    "provider": provider,
                    "model": model,
                    "ttft_ms": stream[0] if stream else None,
                    "ttft_samples": stream[1] if stream else 0,
                    "ttft_ready": bool(stream and stream[1] >= MIN_SAMPLES),
                    "ms_per_token": non_stream[0] if non_stream else None,
                    "ms_per_token_samples": non_stream[1] if non_stream else 0,
                    "ms_per_token_ready": bool(non_stream and non_stream[1] >= MIN_SAMPLES),
                    "success_rate": outcome[0] if outcome else None,
                    "outcome_samples": outcome[1] if outcome else 0,
                    "success_rate_ready": bool(
                        outcome
                        and outcome[1] >= MIN_SAMPLES
                        and now - outcome[2] <= OUTCOME_STALE_AFTER
                    ),
                }
            )
        return rows

    def sample_two(self, size: int) -> tuple[int, int]:
        """Two distinct random positions of a ``size``-long chain, ascending."""
        first, second = sorted(self._rng.sample(range(size), 2))
        return first, second

    def should_explore(self) -> bool:
        return self._rng.random() < EXPLORATION_RATE

    def should_explore_unmeasured(self) -> bool:
        return self._rng.random() < UNMEASURED_EXPLORATION_SHARE

    def choose_index(self, size: int) -> int:
        return self._rng.randrange(size)

    def warm_up(
        self,
        tokens_usage_db_path: str | Path,
        fallback_events_db_path: str | Path,
        *,
        now: datetime | None = None,
    ) -> int:
        """Replay the last 24 hours of successful chat attempts; return the sample count.

        Streaming samples come from ``tokens_usage.ttft_ms`` (set only for
        streams). Non-streaming samples divide the per-attempt
        ``fallback_events.duration_ms`` by ``tokens_usage.completion_tokens``;
        ``tokens_usage.duration_ms`` spans every fallback attempt and is not used.
        """
        cutoff_time = (now or datetime.now(UTC)) - WARM_UP_WINDOW
        cutoff = cutoff_time.isoformat()
        # A usage row may be stamped at request start, before its attempt: keep a margin.
        usage_cutoff = (cutoff_time - USAGE_JOIN_MARGIN).isoformat()
        connection = sqlite3.connect(tokens_usage_db_path, timeout=30.0)
        try:
            fallback_table = "fallback_events"
            if Path(fallback_events_db_path).resolve() != Path(tokens_usage_db_path).resolve():
                connection.execute("ATTACH DATABASE ? AS fe_source", (str(fallback_events_db_path),))
                fallback_table = "fe_source.fallback_events"
            stream_rows = connection.execute(
                """
                SELECT provider, model, ttft_ms FROM tokens_usage
                WHERE timestamp >= ? AND ttft_ms IS NOT NULL
                  AND COALESCE(operation, 'chat') = 'chat'
                  AND provider IS NOT NULL AND model IS NOT NULL
                ORDER BY timestamp
                """,
                (cutoff,),
            ).fetchall()
            # One usage row per attempt; an attempt that matches several rows
            # (e.g. a rejected component of the same pair) is ambiguous and skipped.
            # The row filters live in HAVING so a stream row still counts as a match.
            non_stream_rows = connection.execute(
                f"""
                SELECT fe.provider, fe.model, MAX(fe.duration_ms), MAX(tu.completion_tokens)
                FROM {fallback_table} fe
                JOIN tokens_usage tu
                  ON tu.request_id = fe.request_id AND tu.provider = fe.provider AND tu.model = fe.model
                WHERE fe.success = 1 AND fe.timestamp >= ? AND tu.timestamp >= ?
                  AND COALESCE(fe.operation, 'chat') = 'chat'
                GROUP BY fe.id
                HAVING COUNT(*) = 1 AND MAX(tu.ttft_ms) IS NULL AND MAX(tu.completion_tokens) > 0
                ORDER BY MAX(fe.timestamp)
                """,
                (cutoff, usage_cutoff),
            ).fetchall()
        finally:
            connection.close()
        for provider, model, ttft_ms in stream_rows:
            self.record_ttft(provider, model, ttft_ms)
        for provider, model, duration_ms, completion_tokens in non_stream_rows:
            self.record_ms_per_token(provider, model, duration_ms, completion_tokens)
        return len(stream_rows) + len(non_stream_rows)
