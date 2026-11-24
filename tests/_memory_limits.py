"""A stand-in for the memory engine whose limits a test sets, shared by tests in more than one area.

Import it with ``from tests._memory_limits import MemoryLimits``. :meth:`MemoryLimits.install` serves it as ``judge`` in the modules that call the engine.
A video job grades Fits up to its limit, Tight up to 10% above it and Too large beyond, where the limit depends on its mode (``new`` for t2v and i2v,
``extend`` for an Extend) and its Low memory setting.
"""

from __future__ import annotations

import pytest

from zvisiongenerator.utils.memory_grade import FITS, TIGHT, TOO_LARGE
from zvisiongenerator.utils.memory_verdict import MemoryJob, MemoryVerdict
from zvisiongenerator.utils.model_memory import GIB


class MemoryLimits:
    """The frames each kind of video job fits.

    Attributes:
        new: The most frames a New clip fits, or a ``{low_memory: frames}`` mapping.
        extend: The most window frames an Extend fits, or a ``{low_memory: frames}`` mapping.
        calls: Every ``(mode, frames, low_memory)`` the engine was asked about, in order.
    """

    def __init__(self, new: int | dict[bool, int], extend: int | dict[bool, int]) -> None:
        self.new, self.extend = new, extend
        self.calls: list[tuple[str, int, bool]] = []

    def limit(self, job: MemoryJob) -> int:
        """Return the most frames *job* fits."""
        table = self.extend if job.mode == "extend" else self.new
        return table[job.low_memory] if isinstance(table, dict) else table

    def judge(self, job: MemoryJob, machine: object, weights: object, **_: object) -> MemoryVerdict:
        """Judge *job* against its limit; the GPU need is 10 MiB per frame, the RAM need half of it, and an H3 job's expected seconds are its frames."""
        self.calls.append((job.mode, job.frames, job.low_memory))
        limit = self.limit(job)
        status = FITS if job.frames <= limit else TIGHT if job.frames <= limit * 1.1 else TOO_LARGE
        return MemoryVerdict(
            gpu_bytes=job.frames * GIB // 100, ram_bytes=job.frames * GIB // 200, placement="gpu", status=status, resource="gpu", expected_seconds=job.frames if job.family == "h3" else None
        )

    def install(self, monkeypatch: pytest.MonkeyPatch) -> MemoryLimits:
        """Serve this engine as ``judge`` everywhere the memory rows, the chain plans and Auto chain call it; returns itself."""
        from zvisiongenerator.utils import auto_chain, memory_rows, video_memory_job

        monkeypatch.setattr(memory_rows, "judge", self.judge)
        monkeypatch.setattr(video_memory_job, "judge", self.judge)
        monkeypatch.setattr(auto_chain, "judge", self.judge)
        return self
