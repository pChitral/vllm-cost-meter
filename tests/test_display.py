from io import StringIO
from unittest.mock import Mock

import pytest
from rich.console import Console

from vllm_cost_meter import display, scraper
from vllm_cost_meter.cost import CostEngine
from vllm_cost_meter.detector import VllmConfig


def _frames(monkeypatch, samples, n_gpus=1):
    source = scraper.MetricsScraper("http://localhost")
    engine = CostEngine(gpu_hourly_cost=6.98, n_gpus=n_gpus)
    response = Mock()
    monkeypatch.setattr(scraper.requests, "get", lambda *args, **kwargs: response)
    clock = Mock()
    monkeypatch.setattr(scraper, "time", clock)
    for now, count in samples:
        clock.monotonic.return_value = now
        response.text = (f'vllm:generation_tokens_total{{model_name="demo"}} {count}'
                         if count is not None else "")
        snap = engine.snapshot(source.scrape(), VllmConfig("demo"))
        output = StringIO()
        monkeypatch.setattr(display, "console", Console(file=output, width=80))
        display.render(snap)
        yield snap, output.getvalue()


@pytest.mark.parametrize("elapsed,gpus,amount", [
    (30, 1, "$0.06"), (300, 1, "$0.58"), (300, 2, "$1.16"),
])
def test_idle_shows_cost_for_observed_interval(monkeypatch, elapsed, gpus, amount):
    first, idle, active = _frames(monkeypatch, [(0, 3), (elapsed, 3), (elapsed + 1, 5)], gpus)
    assert "Idle" not in first[1]
    assert idle[0].c_eff is None
    assert f"Idle · {amount} estimated · 0 output tokens" in idle[1]
    assert active[0].c_eff is not None
    assert "Idle" not in active[1]


@pytest.mark.parametrize("invalid", [None, 0])
def test_missing_or_reset_counter_cannot_look_idle(monkeypatch, invalid):
    frames = list(_frames(monkeypatch, [(0, 10), (10, 10), (20, invalid), (30, 10)]))
    assert frames[2][0].telemetry.tps_out is None
    assert "Idle" not in frames[2][1]
    assert "Idle" not in frames[3][1]
