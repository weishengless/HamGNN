# SPDX-License-Identifier: GPL-3.0-only
"""Stage timing without a GPU or dependence on wall-clock delays."""
import json

import torch

from hamgnn.models.nextham import timing


def test_disabled_timer_skips_clock_and_sync(monkeypatch):
    def unexpected(*args):
        raise AssertionError("disabled timer should not sample or synchronize")

    monkeypatch.setattr(timing, "perf_counter", unexpected)
    monkeypatch.setattr(torch.cuda, "synchronize", unexpected)
    timer = timing.StageTimer("cuda:1")
    with timer.measure("forward"):
        result = 42
    assert result == 42 and timer.summary() == {}


def test_cpu_stage_totals_and_snapshot(monkeypatch):
    ticks = iter([1., 1.5, 2., 3., 4., 4.25])
    monkeypatch.setattr(timing, "perf_counter", ticks.__next__)
    syncs = []
    monkeypatch.setattr(torch.cuda, "synchronize", syncs.append)
    timer = timing.StageTimer("cpu", enabled=True)
    with timer.measure("forward"):
        pass
    first = timer.summary()
    for name in ("backward", "forward"):
        with timer.measure(name):
            pass
    assert not syncs
    assert first == {"forward": {"seconds": .5, "calls": 1}}
    assert json.loads(json.dumps(timer.summary(), allow_nan=False)) == {
        "forward": {"seconds": .75, "calls": 2},
        "backward": {"seconds": 1., "calls": 1},
    }


def test_cuda_synchronizes_selected_device_before_both_samples(monkeypatch):
    events = []
    device = torch.device("cuda:2")

    def clock():
        events.append("clock")
        return float(len(events))

    monkeypatch.setattr(timing, "perf_counter", clock)
    monkeypatch.setattr(torch.cuda, "synchronize", events.append)
    timer = timing.StageTimer(device, enabled=True)
    with timer.measure("forward"):
        events.append("forward")
    assert events == [device, "clock", "forward", device, "clock"]
    assert timer.summary() == {"forward": {"seconds": 3., "calls": 1}}
