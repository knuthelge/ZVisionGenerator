"""Run the SVG trace in a worker process: VTracer holds the GIL for the whole trace, which would freeze the server's event loop and job threads."""

from __future__ import annotations

import multiprocessing
import signal
import threading
from concurrent.futures import CancelledError, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from zvisiongenerator.processing.vectorise import VectoriseResult, VectoriseSettings, vectorise
from zvisiongenerator.utils.derived_image import read_working_copy

__all__ = ["TraceSuperseded", "TraceWorker", "trace_file"]

# One worker: a newer request ends the running trace instead of running beside it.
_WORKERS = 1
_REFUSAL = "can't be vectorised: "


class TraceSuperseded(Exception):
    """A newer request ended this trace before it finished."""


def trace_file(source: Path, settings: VectoriseSettings) -> VectoriseResult:
    """Read the picture at *source* and trace it to SVG; runs in a worker process.

    Raises:
        FileNotFoundError: If *source* does not exist.
        ValueError: If the file is not a readable image or its pixel format is not supported.
        RuntimeError: If the tracer fails.
    """
    working, _prompt, _config = read_working_copy(source, refusal=_REFUSAL)
    return vectorise(working, settings)


def _ignore_sigint() -> None:
    """Ignore Ctrl+C in a worker, so it prints no traceback; the server ends its workers."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


class _Job:
    """One request in flight: the pool that traces it and whether a newer request has ended it."""

    def __init__(self, pool: ProcessPoolExecutor) -> None:
        self.pool = pool
        self.superseded = False


class TraceWorker:
    """A lazily started worker process that traces pictures to SVG, one request at a time.

    Only one layer is open in the viewer, so a new request means the running trace is no longer wanted: the worker
    process is ended and a fresh one traces the newest request at once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool: ProcessPoolExecutor | None = None
        self._job: _Job | None = None

    def run(self, source: Path, settings: VectoriseSettings) -> VectoriseResult:
        """Trace the picture at *source* in the worker and wait for the result.

        Raises:
            TraceSuperseded: If a newer request ended this trace before it finished.
            FileNotFoundError: If *source* does not exist.
            ValueError: If the file is not a readable image or its pixel format is not supported.
            RuntimeError: If the tracer fails or its worker process stops.
        """
        with self._lock:
            ended = self._end_running_job()
            if self._pool is None:
                self._pool = self._new_pool()
            job = _Job(self._pool)
            self._job = job
            future = job.pool.submit(trace_file, source, settings)
        if ended is not None:
            ended.terminate_workers()
        try:
            return future.result()
        except (BrokenProcessPool, CancelledError) as exc:
            with self._lock:
                superseded = job.superseded
                if self._pool is job.pool:
                    self._pool = None
            if superseded:
                raise TraceSuperseded("A newer trace replaced this one.") from exc
            raise RuntimeError("the tracer stopped") from exc
        finally:
            with self._lock:
                if self._job is job:
                    self._job = None

    def shutdown(self) -> None:
        """Stop the worker process, if one was started."""
        with self._lock:
            pool, self._pool, self._job = self._pool, None, None
        if pool is not None:
            pool.terminate_workers()

    def _end_running_job(self) -> ProcessPoolExecutor | None:
        """Mark the running request as superseded and detach its pool; the caller terminates it outside the lock."""
        job, self._job = self._job, None
        if job is None:
            return None
        job.superseded = True
        if self._pool is job.pool:
            self._pool = None
        return job.pool

    @staticmethod
    def _new_pool() -> ProcessPoolExecutor:
        return ProcessPoolExecutor(max_workers=_WORKERS, mp_context=multiprocessing.get_context("spawn"), initializer=_ignore_sigint)
