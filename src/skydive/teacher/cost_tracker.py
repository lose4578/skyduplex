"""Thread-safe and async-safe live token and estimated cost tracker for teacher API calls."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# Estimated USD per 1M tokens. Override via CostTracker(pricing=...) if exact Muze rates differ.
DEFAULT_MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-6.2-sol": {"input": 2.50, "cached_input": 0.50, "output": 10.00},
    "default": {"input": 2.50, "cached_input": 0.50, "output": 10.00},
}


@dataclass(frozen=True)
class UsageRecord:
    """Single API call or cache hit usage record (contains NO secrets)."""

    timestamp: float
    model: str
    namespace: str
    key_label: str  # e.g. "key_0", "key_1", or "cache"
    cache_hit: bool
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    retries: int = 0


@dataclass
class CostSummary:
    """Aggregated token, call, cache, retry, and cost counters."""

    total_calls: int = 0
    live_calls: int = 0
    cache_hits: int = 0
    error_count: int = 0
    total_retries: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0
    saved_cost_usd: float = 0.0
    by_key: dict[str, int] = field(default_factory=dict)
    by_namespace: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_rate(self) -> float:
        return self.cache_hits / self.total_calls if self.total_calls else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        d["cache_hit_rate"] = round(self.cache_hit_rate, 4)
        return d


class CostTracker:
    """Live thread-safe token & cost accumulator with optional JSONL audit log."""

    def __init__(
        self,
        pricing: dict[str, dict[str, float]] | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._pricing: dict[str, dict[str, float]] = dict(DEFAULT_MODEL_PRICING_PER_1M)
        if pricing:
            self._pricing.update(pricing)
        self._summary = CostSummary()
        self._log_path = Path(log_path) if log_path is not None else None
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def estimate_cost(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_prompt_tokens: int = 0,
    ) -> float:
        rates = self._pricing.get(model) or self._pricing["default"]
        uncached_prompt = max(0, prompt_tokens - cached_prompt_tokens)
        cost = (
            uncached_prompt * rates["input"]
            + max(0, cached_prompt_tokens) * rates.get("cached_input", rates["input"])
            + max(0, completion_tokens) * rates["output"]
        ) / 1_000_000.0
        return cost

    def record(
        self,
        *,
        model: str,
        namespace: str = "default",
        key_index: int = -1,
        cache_hit: bool = False,
        prompt_tokens: int = 0,
        cached_prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        latency_ms: float = 0.0,
        retries: int = 0,
    ) -> UsageRecord:
        estimated = self.estimate_cost(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
        )
        key_label = "cache" if cache_hit else f"key_{key_index}"
        rec = UsageRecord(
            timestamp=time.time(),
            model=model,
            namespace=namespace,
            key_label=key_label,
            cache_hit=cache_hit,
            prompt_tokens=int(prompt_tokens),
            cached_prompt_tokens=int(cached_prompt_tokens),
            completion_tokens=int(completion_tokens),
            reasoning_tokens=int(reasoning_tokens),
            estimated_cost_usd=0.0 if cache_hit else estimated,
            latency_ms=float(latency_ms),
            retries=int(retries),
        )
        with self._lock:
            s = self._summary
            s.total_calls += 1
            s.total_retries += rec.retries
            if cache_hit:
                s.cache_hits += 1
                s.saved_cost_usd += estimated
            else:
                s.live_calls += 1
                s.prompt_tokens += rec.prompt_tokens
                s.cached_prompt_tokens += rec.cached_prompt_tokens
                s.completion_tokens += rec.completion_tokens
                s.reasoning_tokens += rec.reasoning_tokens
                s.estimated_cost_usd += estimated
            s.by_key[key_label] = s.by_key.get(key_label, 0) + 1

            ns_entry = s.by_namespace.setdefault(
                namespace,
                {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
            )
            ns_entry["calls"] += 1
            if cache_hit:
                ns_entry["cache_hits"] += 1
            else:
                ns_entry["prompt_tokens"] += rec.prompt_tokens
                ns_entry["completion_tokens"] += rec.completion_tokens
                ns_entry["cost_usd"] += estimated

            m_entry = s.by_model.setdefault(
                model,
                {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
            )
            m_entry["calls"] += 1
            if cache_hit:
                m_entry["cache_hits"] += 1
            else:
                m_entry["prompt_tokens"] += rec.prompt_tokens
                m_entry["completion_tokens"] += rec.completion_tokens
                m_entry["cost_usd"] += estimated

            if self._log_path is not None:
                with self._log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        return rec

    def record_error(self, *, retries: int = 0) -> None:
        with self._lock:
            self._summary.error_count += 1
            self._summary.total_retries += int(retries)

    def summary(self) -> CostSummary:
        with self._lock:
            # Deep copy mutable nested dicts for safe external reading.
            s = self._summary
            return CostSummary(
                total_calls=s.total_calls,
                live_calls=s.live_calls,
                cache_hits=s.cache_hits,
                error_count=s.error_count,
                total_retries=s.total_retries,
                prompt_tokens=s.prompt_tokens,
                cached_prompt_tokens=s.cached_prompt_tokens,
                completion_tokens=s.completion_tokens,
                reasoning_tokens=s.reasoning_tokens,
                estimated_cost_usd=s.estimated_cost_usd,
                saved_cost_usd=s.saved_cost_usd,
                by_key=dict(s.by_key),
                by_namespace={k: dict(v) for k, v in s.by_namespace.items()},
                by_model={k: dict(v) for k, v in s.by_model.items()},
            )

    def format_report(self) -> str:
        s = self.summary()
        return (
            f"calls={s.total_calls} (live={s.live_calls}, cache_hit={s.cache_hits}, "
            f"hit_rate={s.cache_hit_rate:.1%}, errors={s.error_count}, retries={s.total_retries}) | "
            f"tokens={s.total_tokens} (in={s.prompt_tokens}, cached={s.cached_prompt_tokens}, "
            f"out={s.completion_tokens}, reasoning={s.reasoning_tokens}) | "
            f"est_cost=${s.estimated_cost_usd:.4f} (saved=${s.saved_cost_usd:.4f}) | "
            f"keys={s.by_key}"
        )
