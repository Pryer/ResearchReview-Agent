"""Shared, bounded retry primitives for external retrieval providers.

A retry is never allowed to bypass execution cancellation or the active
task deadline. Rate-limit (HTTP 429) is distinct from a provider outage.
"""

from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Iterator, Mapping, NamedTuple

_RETRIEVAL_CANCEL: ContextVar[Callable[[], None] | None] = ContextVar("retrieval_cancel", default=None)


class _ExecutionHooks(NamedTuple):
    check: Callable[[], None]
    budget: Callable[[], Mapping[str, float] | None]


_EXECUTION_CHECK: ContextVar[_ExecutionHooks | None] = ContextVar(
    "retrieval_execution_check", default=None
)


@contextmanager
def retrieval_execution_scope(
    check: Callable[[], None],
    budget: Callable[[], Mapping[str, float] | None],
) -> Iterator[None]:
    token = _EXECUTION_CHECK.set(_ExecutionHooks(check, budget))
    try:
        yield
    finally:
        _EXECUTION_CHECK.reset(token)


def check_retrieval_execution() -> None:
    execution = _EXECUTION_CHECK.get()
    if execution is not None:
        execution.check()
    callback = _RETRIEVAL_CANCEL.get()
    if callback is not None:
        callback()


@contextmanager
def retrieval_cancellation(should_cancel=None):
    """Stop sibling retry/wait work without cancelling the parent research task."""
    stopped = threading.Event()
    failure: list[BaseException] = []
    lock = threading.Lock()
    parent = _RETRIEVAL_CANCEL.get()

    def stop(exc=None):
        with lock:
            if exc is not None and not failure:
                failure.append(exc)
            stopped.set()

    def check():
        if parent:
            parent()
        if stopped.is_set():
            if failure:
                raise failure[0]
            raise InterruptedError("论文检索已取消")
        if should_cancel and should_cancel():
            raise InterruptedError("论文检索已取消")

    token = _RETRIEVAL_CANCEL.set(check)
    try:
        yield stop
    finally:
        stop()
        _RETRIEVAL_CANCEL.reset(token)


def retry_after_seconds(headers: Mapping[str, str]) -> float:
    """Accept Retry-After delay-seconds or HTTP-date; invalid values mean unknown."""
    raw = (headers.get("Retry-After") or "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
        return max(0.0, value) if math.isfinite(value) else 0.0
    except (TypeError, ValueError):
        try:
            date = parsedate_to_datetime(raw)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return 0.0


def bounded_request_timeout(configured_seconds: float) -> float:
    """Bound each HTTP attempt by the active execution's remaining deadline."""
    check_retrieval_execution()
    execution = _EXECUTION_CHECK.get()
    active = execution.budget() if execution is not None else None
    remaining = (
        active["deadline"] - time.monotonic() if active is not None else float(configured_seconds)
    )
    return max(0.001, min(float(configured_seconds), remaining))


def interruptible_sleep(seconds: float, *, chunk: float = 0.25) -> None:
    """Recheck cancellation, ownership and deadline while waiting to retry.

    Fixed-step decrement also makes tests with a mocked sleep deterministic.
    """
    if not math.isfinite(seconds) or not math.isfinite(chunk) or chunk <= 0:
        raise ValueError("retry wait and chunk must be finite; chunk must be positive")
    remaining = max(0.0, float(seconds))
    check_retrieval_execution()
    while remaining > 0:
        check_retrieval_execution()
        step = min(remaining, chunk)
        time.sleep(step)
        remaining -= step
    check_retrieval_execution()
