"""Observed upstream speed per ``(provider, model)`` for ``strategy=fastest``.

Two buckets per pair: streaming requests keep TTFT in milliseconds,
non-streaming requests keep milliseconds per completion token. Both are an
EWMA held in process memory; after a restart :meth:`UpstreamLatencyStats.warm_up`
replays the last 24 hours from the usage database.
"""

from __future__ import annotations

import logging
import random
import sqlite3
import threading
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
WARM_UP_WINDOW = timedelta(hours=24)
USAGE_JOIN_MARGIN = timedelta(hours=1)

_STREAM = "stream"
_NON_STREAM = "non_stream"


class UpstreamLatencyStats:
    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self._lock = threading.Lock()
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
