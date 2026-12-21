# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in, synchronous wall times for the single-device NextHAM runner."""
from contextlib import contextmanager, nullcontext
from time import perf_counter

import torch


class StageTimer:
    """Accumulate elapsed seconds for each named stage that completes."""

    def __init__(self, device, enabled=False):
        self.device = torch.device(device)
        self.enabled = enabled
        self._totals = {}

    def measure(self, name: str):
        return self._measure(name) if self.enabled else nullcontext()

    def _now(self):
        # Drain earlier work before starting and include queued work at exit.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return perf_counter()

    @contextmanager
    def _measure(self, name):
        start = self._now()
        yield
        elapsed = self._now() - start
        seconds, calls = self._totals.get(name, (0., 0))
        self._totals[name] = seconds + elapsed, calls + 1

    def summary(self):
        """Return a JSON-serializable snapshot of cumulative stage times."""
        return {name: dict(seconds=seconds, calls=calls)
                for name, (seconds, calls) in self._totals.items()}
