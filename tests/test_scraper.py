# tests/test_scraper.py
from pathlib import Path
import pytest
from collections import deque
from vllm_cost_meter.scraper import (
    parse_generation_tokens, parse_prompt_tokens, parse_requests_total,
    parse_gauge, parse_histogram_percentile, parse_histogram_count,
    MetricsScraper,
)


FIXTURE = Path(__file__).parent / "fixtures" / "vllm_metrics_full.txt"


def _fixture_text():
    return FIXTURE.read_text()


SAMPLE_METRICS = """
# HELP vllm:generation_tokens_total Number of generation tokens processed.
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{model_name="meta-llama/Meta-Llama-3.1-8B-Instruct",engine_version="vllm"} 1500000.0
# HELP vllm:num_requests_running Number of requests currently running.
vllm:num_requests_running{model_name="meta-llama/Meta-Llama-3.1-8B-Instruct"} 12.0
"""


def test_parse_generation_tokens():
    assert parse_generation_tokens(SAMPLE_METRICS) == 1_500_000.0


def test_parse_generation_tokens_missing_returns_none():
    assert parse_generation_tokens("# no relevant metrics here") is None


def test_parse_prompt_tokens():
    assert parse_prompt_tokens(_fixture_text()) == 2345678.0


def test_parse_requests_total():
    assert parse_requests_total(_fixture_text()) == 4567.0


def test_sglang_counters_and_scraper_rates(monkeypatch):
    from unittest.mock import Mock
    from vllm_cost_meter import scraper

    def samples(multiplier):
        for name, streamed, batch in [
            ("generation_tokens_total", 30, 70),
            ("prompt_tokens_total", 50, 100),
            ("num_requests_total", 1, 2),
        ]:
            yield f'sglang:{name}{{model_name="m",is_streaming="true"}} {streamed * multiplier}'
            yield f'sglang:{name}{{is_streaming="false",model_name="m"}} {batch * multiplier}'

    start = "\n".join(samples(1))
    end = "\n".join(reversed(list(samples(2))))
    assert parse_generation_tokens(start) == 100
    assert parse_prompt_tokens(start) == 150
    assert parse_requests_total(start) == 3

    get = Mock(side_effect=[Mock(text=start), Mock(text=end)])
    monkeypatch.setattr(scraper.requests, "get", get)
    monkeypatch.setattr(scraper, "time", Mock(monotonic=Mock(side_effect=[0, 10])))
    meter = MetricsScraper("http://local")
    meter.scrape()
    tel = meter.scrape()
    assert tel.tps_out == 10
    assert tel.tps_in == 15
    assert tel.lambda_rps == pytest.approx(0.3)


def test_sglang_counter_fallback_and_vllm_precedence():
    old = 'sglang:generation_tokens_total{worker="w"} 8'
    zero = 'sglang:prompt_tokens_total{worker="w",is_streaming="false"} 0'
    mixed = old + '\nvllm:generation_tokens_total{model="m"} 0'
    assert parse_generation_tokens(old) == 8
    assert parse_generation_tokens('sglang:generation_tokens_total{model_name="demo}"} 10') == 10
    assert parse_prompt_tokens("sglang:prompt_tokens_total 21") == 21
    assert parse_prompt_tokens(zero) == 0
    assert parse_generation_tokens(mixed) == 0
    assert parse_requests_total("# no counters") is None


def test_failed_scrape_breaks_idle_window(monkeypatch):
    from unittest.mock import Mock
    import requests

    response = Mock(text='sglang:generation_tokens_total{model_name="m"} 42')
    get = Mock(side_effect=[response, requests.Timeout(), response, response])
    monkeypatch.setattr(requests, "get", get)
    meter = MetricsScraper("http://local")
    meter.scrape()
    with pytest.raises(requests.Timeout):
        meter.scrape()
    assert meter.scrape().tps_out is None
    assert meter.scrape().tps_out == 0


def test_parse_gauge_running():
    assert parse_gauge(_fixture_text(), "vllm:num_requests_running") == 6.0


def test_parse_gauge_waiting():
    assert parse_gauge(_fixture_text(), "vllm:num_requests_waiting") == 2.0


def test_parse_gauge_kv_cache():
    assert parse_gauge(_fixture_text(), "vllm:gpu_cache_usage_perc") == 0.38


def test_parse_histogram_count():
    assert parse_histogram_count(_fixture_text(),
                                 "vllm:time_to_first_token_seconds") == 4567.0


def test_parse_histogram_p99_ttft_approx():
    # Bucket le=0.5 has 4560, le=1.0 has 4567, count=4567 -> p99 ~ 0.5s boundary
    p99 = parse_histogram_percentile(
        _fixture_text(), "vllm:time_to_first_token_seconds", percentile=0.99
    )
    assert p99 is not None
    assert 0.3 <= p99 <= 1.0


def test_parse_histogram_p50_ttft_approx():
    p50 = parse_histogram_percentile(
        _fixture_text(), "vllm:time_to_first_token_seconds", percentile=0.50
    )
    assert p50 is not None
    assert 0.01 <= p50 <= 0.1


def test_rate_normal_positive():
    dq = deque([(1000.0, 10.0), (2000.0, 20.0)])
    assert MetricsScraper._rate(dq) == 100.0


def test_rate_counter_reset_returns_none():
    # v1 < v0 means the counter reset (e.g. server restart); the two-point rate
    # would be negative, so it must be suppressed.
    dq = deque([(5000.0, 10.0), (200.0, 20.0)])
    assert MetricsScraper._rate(dq) is None


def test_rate_insufficient_samples_returns_none():
    assert MetricsScraper._rate(deque([(1.0, 1.0)])) is None


def _scrape_text(monkeypatch, text):
    from unittest.mock import Mock

    monkeypatch.setattr("vllm_cost_meter.scraper.requests.get", Mock(return_value=Mock(text=text)))
    return MetricsScraper("http://vllm").scrape()


def test_scrape_vllm_0271_fixture(monkeypatch):
    text = (Path(__file__).parent / "fixtures" / "vllm_0271_metrics.txt").read_text()
    telemetry = _scrape_text(monkeypatch, text)
    assert telemetry.tpot_p50_ms == telemetry.tpot_p99_ms == 25.0
    assert telemetry.kv_cache_pct == pytest.approx(0.9573170731707317)
    assert telemetry.swapped is None


def test_scrape_legacy_fixture(monkeypatch):
    telemetry = _scrape_text(monkeypatch, _fixture_text())
    assert telemetry.tpot_p50_ms == 20.0
    assert telemetry.tpot_p99_ms == 100.0
    assert telemetry.kv_cache_pct == 0.38
    assert telemetry.swapped == 0.0


def test_scrape_prefers_request_tpot_and_zero_modern_cache(monkeypatch):
    text = """
vllm:time_per_output_token_seconds_bucket{le="0.1"} 2
vllm:time_per_output_token_seconds_bucket{le="+Inf"} 2
vllm:request_time_per_output_token_seconds_bucket{le="0.025"} 2
vllm:request_time_per_output_token_seconds_bucket{le="+Inf"} 2
vllm:inter_token_latency_seconds_bucket{le="0.001"} 2
vllm:inter_token_latency_seconds_bucket{le="+Inf"} 2
vllm:kv_cache_usage_perc{} 0
vllm:gpu_cache_usage_perc{} 0.5
"""
    telemetry = _scrape_text(monkeypatch, text)
    assert telemetry.tpot_p50_ms == telemetry.tpot_p99_ms == 25.0
    assert telemetry.kv_cache_pct == 0.0


def test_scrape_empty_modern_histogram_does_not_fall_back(monkeypatch):
    text = """
vllm:request_time_per_output_token_seconds_bucket{le="0.025"} 0
vllm:request_time_per_output_token_seconds_bucket{le="+Inf"} 0
vllm:time_per_output_token_seconds_bucket{le="0.1"} 2
vllm:time_per_output_token_seconds_bucket{le="+Inf"} 2
"""
    telemetry = _scrape_text(monkeypatch, text)
    assert telemetry.tpot_p50_ms is None
    assert telemetry.tpot_p99_ms is None
