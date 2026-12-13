# vllm_cost_meter/scraper.py
"""
Scrape vLLM Prometheus /metrics and compute rolling-window TPS + percentile rollups.

Parses vLLM counters, gauges and histograms, plus SGLang's prompt token,
generation token and request counters. Percentiles use the upper edge of
the first cumulative bucket whose count meets the target.
"""
from __future__ import annotations
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
import requests


def _counter_re(name: str) -> re.Pattern:
    return re.compile(rf"^{re.escape(name)}(?:\{{[^\r\n]*\}})?[ \t]+([\d.eE+-]+)", re.MULTILINE)


_GEN_TOKENS_RE = _counter_re("vllm:generation_tokens_total")
_PROMPT_TOKENS_RE = _counter_re("vllm:prompt_tokens_total")
_REQUESTS_TOTAL_RE = _counter_re("vllm:request_success_total")
_SG_GEN_TOKENS_RE = _counter_re("sglang:generation_tokens_total")
_SG_PROMPT_TOKENS_RE = _counter_re("sglang:prompt_tokens_total")
_SG_REQUESTS_TOTAL_RE = _counter_re("sglang:num_requests_total")


def _parse_counter(text: str, vllm: re.Pattern, sglang: re.Pattern) -> Optional[float]:
    match = vllm.search(text)
    if match:
        return float(match.group(1))
    # Newer SGLang versions split counters by is_streaming. Missing is distinct from zero.
    values = sglang.findall(text)
    return sum(map(float, values)) if values else None


def parse_generation_tokens(text: str) -> Optional[float]:
    return _parse_counter(text, _GEN_TOKENS_RE, _SG_GEN_TOKENS_RE)


def parse_prompt_tokens(text: str) -> Optional[float]:
    return _parse_counter(text, _PROMPT_TOKENS_RE, _SG_PROMPT_TOKENS_RE)


def parse_requests_total(text: str) -> Optional[float]:
    return _parse_counter(text, _REQUESTS_TOTAL_RE, _SG_REQUESTS_TOTAL_RE)


def parse_gauge(text: str, name: str) -> Optional[float]:
    m = _counter_re(name).search(text)
    return float(m.group(1)) if m else None


_BUCKET_RE_TEMPLATE = r'^{name}_bucket\{{[^}}]*le="([^"]+)"[^}}]*\}}\s+([\d.eE+-]+)'


def parse_histogram_count(text: str, name: str) -> Optional[float]:
    pat = re.compile(rf"^{re.escape(name)}_count\{{[^}}]*\}}\s+([\d.eE+-]+)", re.MULTILINE)
    m = pat.search(text)
    return float(m.group(1)) if m else None


def parse_histogram_percentile(text: str, name: str, percentile: float) -> Optional[float]:
    """
    Compute bucket percentile from Prometheus cumulative histogram.

    Returns the upper bound of the first cumulative bucket whose count
    meets or exceeds `percentile * total`. This matches Prometheus's
    conservative (upper-bound) reporting for histogram_quantile when the
    underlying distribution lacks finer-grained buckets. Value is in the
    same unit as the histogram.
    """
    pat = re.compile(_BUCKET_RE_TEMPLATE.format(name=re.escape(name)), re.MULTILINE)
    buckets: list[tuple[float, float]] = []
    for le_str, count_str in pat.findall(text):
        le = float("inf") if le_str == "+Inf" else float(le_str)
        buckets.append((le, float(count_str)))
    if not buckets:
        return None
    buckets.sort(key=lambda x: x[0])
    total = buckets[-1][1]
    if total <= 0:
        return None
    target = percentile * total
    prev_le = 0.0
    for le, count in buckets:
        if count >= target:
            if le == float("inf"):
                return prev_le
            return le
        prev_le = le
    return buckets[-1][0]


@dataclass
class LiveTelemetry:
    """Everything pulled from a single /metrics scrape plus rolling rates."""
    tps_out: Optional[float] = None             # output tok/s (rolling)
    tps_in: Optional[float] = None              # input tok/s (rolling)
    lambda_rps: Optional[float] = None          # requests/s (rolling)
    ttft_p50_ms: Optional[float] = None
    ttft_p90_ms: Optional[float] = None
    ttft_p99_ms: Optional[float] = None
    tpot_p50_ms: Optional[float] = None
    tpot_p99_ms: Optional[float] = None
    e2el_p50_ms: Optional[float] = None
    e2el_p99_ms: Optional[float] = None
    prompt_len_p50: Optional[float] = None
    prompt_len_p99: Optional[float] = None
    gen_len_p50: Optional[float] = None
    gen_len_p99: Optional[float] = None
    running: Optional[float] = None
    waiting: Optional[float] = None
    swapped: Optional[float] = None
    kv_cache_pct: Optional[float] = None
    scraped_at: float = field(default_factory=time.monotonic)
    output_window_seconds: Optional[float] = None


class MetricsScraper:
    """Rolling-window scraper. Maintains deques for counters to derive rates."""

    def __init__(self, base_url: str, window_seconds: int = 300):
        self.base_url = base_url.rstrip("/")
        self.window_seconds = window_seconds
        self._gen_samples: deque[tuple[float, float]] = deque()
        self._prompt_samples: deque[tuple[float, float]] = deque()
        self._req_samples: deque[tuple[float, float]] = deque()

    def _append(self, dq: deque, value: Optional[float], t: float) -> None:
        # Don't carry a stale zero rate across missing data or a counter reset.
        if value is None:
            dq.clear()
            return
        if dq and value < dq[-1][0]:
            dq.clear()
        dq.append((value, t))
        cutoff = t - self.window_seconds
        while dq and dq[0][1] < cutoff:
            dq.popleft()

    @staticmethod
    def _rate(dq: deque) -> Optional[float]:
        if len(dq) < 2:
            return None
        v0, t0 = dq[0]
        v1, t1 = dq[-1]
        dt = t1 - t0
        if dt <= 0:
            return None
        if v1 < v0:
            return None
        return (v1 - v0) / dt

    def scrape(self) -> LiveTelemetry:
        try:
            r = requests.get(f"{self.base_url}/metrics", timeout=5)
            r.raise_for_status()
        except requests.RequestException:
            # Never present an outage as a measured idle window.
            self._gen_samples.clear()
            self._prompt_samples.clear()
            self._req_samples.clear()
            raise
        text = r.text
        now = time.monotonic()

        self._append(self._gen_samples, parse_generation_tokens(text), now)
        self._append(self._prompt_samples, parse_prompt_tokens(text), now)
        self._append(self._req_samples, parse_requests_total(text), now)

        # Select by presence: an empty request histogram has no observations yet.
        # Inter-token latency measures individual gaps between tokens.
        tpot = "vllm:request_time_per_output_token_seconds"
        if not re.search(rf"^{tpot}_bucket\{{", text, re.MULTILINE):
            tpot = "vllm:time_per_output_token_seconds"

        kv_cache = parse_gauge(text, "vllm:kv_cache_usage_perc")
        if kv_cache is None:
            kv_cache = parse_gauge(text, "vllm:gpu_cache_usage_perc")

        def ms(v: Optional[float]) -> Optional[float]:
            return v * 1000.0 if v is not None else None

        tps_out = self._rate(self._gen_samples)
        return LiveTelemetry(
            tps_out=tps_out,
            output_window_seconds=(
                now - self._gen_samples[0][1] if tps_out is not None else None
            ),
            tps_in=self._rate(self._prompt_samples),
            lambda_rps=self._rate(self._req_samples),
            ttft_p50_ms=ms(parse_histogram_percentile(text, "vllm:time_to_first_token_seconds", 0.50)),
            ttft_p90_ms=ms(parse_histogram_percentile(text, "vllm:time_to_first_token_seconds", 0.90)),
            ttft_p99_ms=ms(parse_histogram_percentile(text, "vllm:time_to_first_token_seconds", 0.99)),
            tpot_p50_ms=ms(parse_histogram_percentile(text, tpot, 0.50)),
            tpot_p99_ms=ms(parse_histogram_percentile(text, tpot, 0.99)),
            e2el_p50_ms=ms(parse_histogram_percentile(text, "vllm:e2e_request_latency_seconds", 0.50)),
            e2el_p99_ms=ms(parse_histogram_percentile(text, "vllm:e2e_request_latency_seconds", 0.99)),
            prompt_len_p50=parse_histogram_percentile(text, "vllm:request_prompt_tokens", 0.50),
            prompt_len_p99=parse_histogram_percentile(text, "vllm:request_prompt_tokens", 0.99),
            gen_len_p50=parse_histogram_percentile(text, "vllm:request_generation_tokens", 0.50),
            gen_len_p99=parse_histogram_percentile(text, "vllm:request_generation_tokens", 0.99),
            running=parse_gauge(text, "vllm:num_requests_running"),
            waiting=parse_gauge(text, "vllm:num_requests_waiting"),
            swapped=parse_gauge(text, "vllm:num_requests_swapped"),
            kv_cache_pct=kv_cache,
            scraped_at=now,
        )
