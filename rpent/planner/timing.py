# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Helpers for active-time planner budgets.

Active time is wall time minus waits the task does not control: queueing for
the shared perception GPU (reported by the toolkit) and backoff after a
rate-limited or transiently failing model request (recorded by
:mod:`rpent.planner.retry`). Both are measured from when a clock starts, so a
process that runs several episodes does not carry earlier waits forward.

Qwen API wait (``RPENT_QWEN_WAIT=1``, off by default). The Qwen worker is meant to
run on the robot, where there is no API queue, so its API wait can be excluded
too. :func:`instrument_qwen_model` (called by
:func:`rpent.planner.base.build_api_model` for every model whose name contains
``qwen``; other models, GPT-6 included, are never touched) times each single
request of the model, below any retry wrapper. When a request returns, the wait
``max(0, L - F)`` is excluded, where ``L`` is its latency and ``F`` the
no-wait inference time estimated from its usage::

    F = a + b * U + c * C + d * O / 100

with ``U`` and ``C`` the uncached and cached input tokens in thousands and ``O``
the output tokens; ``RPENT_QWEN_WAIT_F`` gives ``a,b,c,d`` (seconds). A failed
request is excluded in full; retry backoff stays excluded as before, once.
While a Qwen request is in flight the planner budget never fires (its excluded
part is known only when it returns); the active time is checked again right
after it returns. A wall-clock safety net stops the run at
``RPENT_QWEN_WAIT_WALL_FACTOR`` (default 3) times the budget with
:class:`WallCapReached`, which is not a timeout. Every request is logged to
the file :func:`set_qwen_wait_log` names (latency, ``F``, the excluded wait).
A caller that sends several Qwen requests in parallel can account for them as
one batch: inside :func:`qwen_wait_batch` (or with :data:`QWEN_WAIT_SUPPRESSED`
set; asyncio tasks inherit it) the per-request exclusion is off, and the caller
adds the batch's own with :func:`exclude_qwen_wait`.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Awaitable, TypeVar

T = TypeVar("T")

_retry_lock = threading.Lock()
_retry_wait_s = 0.0
_retry_waits_in_progress: dict[object, float] = {}


@contextmanager
def api_retry_wait() -> Iterator[None]:
    """Mark a model-request retry backoff as excluded time while it runs."""
    global _retry_wait_s
    token = object()
    with _retry_lock:
        _retry_waits_in_progress[token] = time.perf_counter()
    try:
        yield
    finally:
        with _retry_lock:
            started = _retry_waits_in_progress.pop(token)
            _retry_wait_s += time.perf_counter() - started


def api_retry_wait_s() -> float:
    """Return completed plus in-progress retry backoff in this process."""
    with _retry_lock:
        now = time.perf_counter()
        return _retry_wait_s + sum(
            now - started for started in _retry_waits_in_progress.values()
        )


def excluded_wait_s(toolkit: Any) -> float:
    """Read local resource wait without requiring a specialized toolkit."""
    try:
        value = float(toolkit.excluded_wait_s())
    except (AttributeError, TypeError, ValueError):
        return 0.0
    return max(0.0, value)


# ---------------------------------------------------------------------------
# Qwen API wait (RPENT_QWEN_WAIT=1; see the module docstring)
# ---------------------------------------------------------------------------

QWEN_WAIT_ENV = "RPENT_QWEN_WAIT"
QWEN_WAIT_F_ENV = "RPENT_QWEN_WAIT_F"
QWEN_WAIT_WALL_FACTOR_ENV = "RPENT_QWEN_WAIT_WALL_FACTOR"
#: In the error a run stopped by the wall-clock safety net ends with (robot result writers classify it).
WALL_CAP_MARKER = "wall-clock cap"
#: Set to True around a block to turn the per-request exclusion off there; asyncio tasks created in the
#: block inherit it (they copy the context), other concurrent calls do not.
QWEN_WAIT_SUPPRESSED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rpent_qwen_wait_suppressed", default=False
)


class WallCapReached(Exception):
    """The run reached the wall-clock safety net of the Qwen API-wait rule (not a planner timeout)."""


class _QwenWait:
    """Process-wide state of the Qwen API-wait rule (like the retry backoff above)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.enabled = False
        self.coef: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.wall_factor = 3.0
        self.excluded_s = 0.0
        self.calls = 0
        self.in_flight = 0
        self.log_path: Path | None = None
        #: The running budget's clock (run_with_active_timeout registers it), for the request log.
        self.clock: Any = None

    def configure_from_env(self) -> None:
        raw = os.environ.get(QWEN_WAIT_F_ENV, "")
        try:
            coef = tuple(float(x) for x in raw.split(","))
        except ValueError:
            coef = ()
        if len(coef) != 4 or any(not (x >= 0.0) for x in coef):
            raise ValueError(
                f"{QWEN_WAIT_ENV}=1 needs {QWEN_WAIT_F_ENV}='a,b,c,d' (four nonnegative seconds), "
                f"got {raw!r}"
            )
        factor = float(os.environ.get(QWEN_WAIT_WALL_FACTOR_ENV, "3"))
        if not factor > 1.0:
            raise ValueError(
                f"{QWEN_WAIT_WALL_FACTOR_ENV} must be above 1, got {factor}"
            )
        with self.lock:
            self.enabled = True
            self.coef = coef  # type: ignore[assignment]
            self.wall_factor = factor

    def f_s(self, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
        a, b, c, d = self.coef
        cached = max(0, int(cached_tokens or 0))
        uncached = max(0, int(input_tokens or 0) - cached)
        return (
            a
            + b * uncached / 1000.0
            + c * cached / 1000.0
            + d * max(0, int(output_tokens or 0)) / 100.0
        )

    def add(self, seconds: float, record: dict[str, Any], *, count: bool) -> None:
        with self.lock:
            self.excluded_s += max(0.0, seconds)
            if count:
                self.calls += 1
        self.log(record)

    def log(self, record: dict[str, Any]) -> None:
        with self.lock:
            path = self.log_path
            if path is not None:
                try:
                    with open(path, "a") as fh:
                        fh.write(json.dumps(record, sort_keys=True) + "\n")
                except OSError:
                    pass

    def clocks(self) -> dict[str, float]:
        """Both rules' clocks of the running budget now: wall, old-rule active, new-rule active (s)."""
        clock = self.clock
        if clock is None:
            return {}
        elapsed = clock.elapsed_s()
        old = max(0.0, elapsed - clock.queue_wait_s() - clock.retry_wait_s())
        return {
            "elapsed_s": round(elapsed, 3),
            "active_old_s": round(old, 3),
            "active_new_s": round(clock.active_s(), 3),
        }


_qwen = _QwenWait()


def qwen_wait_enabled() -> bool:
    """Whether a Qwen model of this process is timed by the Qwen API-wait rule."""
    return _qwen.enabled


def qwen_wait_s() -> float:
    """Excluded Qwen API wait so far in this process (requests that returned)."""
    with _qwen.lock:
        return _qwen.excluded_s


def qwen_calls() -> int:
    """Timed Qwen requests so far in this process."""
    with _qwen.lock:
        return _qwen.calls


def qwen_calls_in_flight() -> int:
    """Qwen requests (and :func:`qwen_wait_batch` blocks) running now; the budget waits for them."""
    with _qwen.lock:
        return _qwen.in_flight


def qwen_f_s(input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    """The rule's no-wait inference time ``F`` (s) of one request with this usage."""
    return _qwen.f_s(input_tokens, cached_tokens, output_tokens)


def exclude_qwen_wait(seconds: float, **record: Any) -> None:
    """Exclude ``seconds`` of Qwen API wait (a caller's batch rule) and log it with ``record``."""
    _qwen.add(
        seconds,
        {
            "kind": "qwen_batch",
            "t": round(time.time(), 3),
            "excluded_s": round(max(0.0, seconds), 3),
            **_qwen.clocks(),
            **record,
        },
        count=False,
    )


def set_qwen_wait_log(path: str | Path | None) -> None:
    """Log every timed request and budget (JSON lines; :data:`REQUEST_LOG_FIELDS`) to ``path`` from now on."""
    with _qwen.lock:
        _qwen.log_path = Path(path) if path else None


def reset_qwen_wait() -> None:
    """Forget the rule's state (tests)."""
    with _qwen.lock:
        _qwen.reset()


@contextmanager
def qwen_wait_batch() -> Iterator[None]:
    """Turn the per-request exclusion off inside the block and hold the budget until it ends.

    For a caller that sends Qwen requests in parallel and excludes their wait as one
    batch: it calls :func:`exclude_qwen_wait` inside the block, so the budget never
    sees the batch's requests returned and its wait not yet excluded.
    """
    token = QWEN_WAIT_SUPPRESSED.set(True)
    with _qwen.lock:
        _qwen.in_flight += 1
    try:
        yield
    finally:
        with _qwen.lock:
            _qwen.in_flight -= 1
        QWEN_WAIT_SUPPRESSED.reset(token)


#: The request log's records (JSON lines), by ``kind``:
#:   ``qwen``: one Qwen request: ``t_start``/``t_end`` (unix s), ``latency_s`` (L), ``status`` (ok | failed |
#:     cancelled), ``input_tokens``/``cached_input_tokens``/``output_tokens``, ``F_s``, ``excluded_s``, ``suppressed``;
#:   ``model``: one request of another model (GPT-6): the same without ``F_s``/``excluded_s``/``suppressed``;
#:   ``qwen_batch``: a caller's batch exclusion (:func:`exclude_qwen_wait`);
#:   ``budget``: ``event`` start (``budget_s``, ``wall_cap_s``) and end (``outcome``: done | timeout | wall_cap |
#:     cancelled | error, with the totals ``perception_wait_s``, ``api_retry_wait_s``, ``qwen_wait_excluded_s``).
#: Every record carries the running budget's clocks at its start and (requests) end: ``elapsed_s``,
#: ``active_old_s`` (wall - perception queue - retry backoff: the clock without the rule) and ``active_new_s``
#: (the rule's), as ``start_*`` and ``end_*`` for requests.
REQUEST_LOG_FIELDS = (
    "kind",
    "t_start",
    "t_end",
    "latency_s",
    "status",
    "F_s",
    "excluded_s",
    "elapsed_s",
    "active_old_s",
    "active_new_s",
)


class _TimedRequest:
    """One request: a Qwen one is in flight while it runs and its wait is excluded on return; both are logged."""

    def __init__(self, model_name: str, *, qwen: bool) -> None:
        self.model_name = model_name
        self.qwen = qwen
        self.usage: Any = None

    def __enter__(self) -> "_TimedRequest":
        self.suppressed = QWEN_WAIT_SUPPRESSED.get()
        self.t_start = time.time()
        self.at_start = _qwen.clocks()
        self.started = time.perf_counter()
        if self.qwen:
            with _qwen.lock:
                _qwen.in_flight += 1
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        latency = time.perf_counter() - self.started
        try:
            record: dict[str, Any] = {
                "kind": "qwen" if self.qwen else "model",
                "model": self.model_name,
                "t_start": round(self.t_start, 3),
                "t_end": round(time.time(), 3),
                "latency_s": round(latency, 3),
                **{f"start_{k}": v for k, v in self.at_start.items()},
            }
            excluded = 0.0
            if exc_type is None:
                usage = self.usage
                tokens = (
                    int(getattr(usage, "input_tokens", 0) or 0),
                    int(getattr(usage, "cache_read_tokens", 0) or 0),
                    int(getattr(usage, "output_tokens", 0) or 0),
                )
                record.update(
                    status="ok",
                    input_tokens=tokens[0],
                    cached_input_tokens=tokens[1],
                    output_tokens=tokens[2],
                )
                if self.qwen:
                    f = _qwen.f_s(*tokens)
                    excluded = 0.0 if self.suppressed else max(0.0, latency - f)
                    record["F_s"] = round(f, 4)
            elif issubclass(
                exc_type, Exception
            ):  # a failed Qwen request: its wait is excluded in full
                excluded = 0.0 if (self.suppressed or not self.qwen) else latency
                record.update(status="failed", error=exc_type.__name__)
            else:  # cancelled: the run is ending
                record.update(status="cancelled")
            if self.qwen:
                record.update(excluded_s=round(excluded, 3), suppressed=self.suppressed)
                with _qwen.lock:
                    _qwen.excluded_s += excluded
                    _qwen.calls += 1
            record.update({f"end_{k}": v for k, v in _qwen.clocks().items()})
            _qwen.log(record)
        finally:
            if self.qwen:
                with _qwen.lock:
                    _qwen.in_flight -= 1


def _install(model: Any, name: str, *, qwen: bool) -> None:
    """Replace ``model``'s own request and request_stream (on the instance) with timed ones."""
    request, request_stream = model.request, model.request_stream

    async def timed_request(
        messages: Any, model_settings: Any, model_request_parameters: Any
    ) -> Any:
        with _TimedRequest(name, qwen=qwen) as call:
            response = await request(messages, model_settings, model_request_parameters)
            call.usage = response.usage
        return response

    @asynccontextmanager
    async def timed_request_stream(
        messages: Any,
        model_settings: Any,
        model_request_parameters: Any,
        run_context: Any = None,
    ) -> AsyncIterator[Any]:
        with _TimedRequest(name, qwen=qwen) as call:
            async with request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as stream:
                yield stream
            usage = (
                stream.usage
            )  # a property here; a method in some pydantic-ai versions
            call.usage = usage() if callable(usage) else usage

    model.request = timed_request
    model.request_stream = timed_request_stream
    if qwen:
        model._rpent_qwen_wait = True
    else:
        model._rpent_request_clock = True


def instrument_qwen_model(model: Any) -> Any:
    """With ``RPENT_QWEN_WAIT=1``, time every request of ``model`` if its name is a Qwen model's.

    The model's own ``request`` and ``request_stream`` are replaced on the instance,
    so every caller is covered, below any retry or escalation wrapper and also by
    callers that unwrap those; its type and settings are unchanged. Once a Qwen model
    is timed, any other model built later in the process (the hybrid's GPT-6 senior)
    is only logged: its requests are never excluded. With the switch off, and for a
    process without a Qwen model (GPT-6 alone), every model is returned untouched.
    """
    if os.environ.get(QWEN_WAIT_ENV) != "1":
        return model
    name = str(getattr(model, "model_name", "") or "")
    if getattr(model, "_rpent_qwen_wait", False) or getattr(
        model, "_rpent_request_clock", False
    ):
        return model
    if "qwen" not in name.lower():
        if (
            _qwen.enabled
        ):  # the request log needs both clocks at every request of the run
            _install(model, name, qwen=False)
        return model
    _qwen.configure_from_env()
    _install(model, name, qwen=True)
    from rpent.utils.logging import get_logger

    a, b, c, d = _qwen.coef
    get_logger("qwen_wait").info(
        "Qwen API wait excluded for %s (%s=1): F = %g + %g*U + %g*C + %g*O/100 s; "
        "wall-clock cap %g x the active budget",
        name,
        QWEN_WAIT_ENV,
        a,
        b,
        c,
        d,
        _qwen.wall_factor,
    )
    return model


def qwen_wall_cap_s(timeout_s: float) -> float | None:
    """The wall-clock safety net for a budget of ``timeout_s`` (None unless the rule is on)."""
    return _qwen.wall_factor * float(timeout_s) if _qwen.enabled else None


class ActiveClock:
    """Wall clock that excludes perception queueing and API retry backoff (and Qwen API wait, when on)."""

    def __init__(self, toolkit: Any) -> None:
        self.toolkit = toolkit
        self.started = time.perf_counter()
        self._queue0 = excluded_wait_s(toolkit)
        self._retry0 = api_retry_wait_s()
        self._qwen0 = qwen_wait_s()
        self._qwen_calls0 = qwen_calls()

    def queue_wait_s(self) -> float:
        return max(0.0, excluded_wait_s(self.toolkit) - self._queue0)

    def retry_wait_s(self) -> float:
        return max(0.0, api_retry_wait_s() - self._retry0)

    def qwen_wait_excluded_s(self) -> float:
        return max(0.0, qwen_wait_s() - self._qwen0)

    def excluded_s(self) -> float:
        return self.queue_wait_s() + self.retry_wait_s() + self.qwen_wait_excluded_s()

    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started

    def active_s(self) -> float:
        return max(0.0, self.elapsed_s() - self.excluded_s())

    def stats(self) -> dict[str, Any]:
        """Timing fields for planner stats."""
        stats = {
            "elapsed_s": round(self.elapsed_s(), 3),
            "active_elapsed_s": round(self.active_s(), 3),
            "excluded_wait_s": round(self.excluded_s(), 3),
            "perception_wait_s": round(self.queue_wait_s(), 3),
            "api_retry_wait_s": round(self.retry_wait_s(), 3),
            "resource_timing": (
                self.toolkit.resource_timing()
                if callable(getattr(self.toolkit, "resource_timing", None))
                else {}
            ),
        }
        if qwen_wait_enabled():
            stats.update(
                qwen_wait_excluded_s=round(self.qwen_wait_excluded_s(), 3),
                qwen_calls=qwen_calls() - self._qwen_calls0,
                qwen_wall_cap_factor=_qwen.wall_factor,
            )
        return stats


async def run_with_active_timeout(
    awaitable: Awaitable[T],
    *,
    timeout_s: float,
    toolkit: Any,
    poll_s: float = 0.2,
) -> T:
    """Run an awaitable with a timeout that excludes queue and retry waits.

    With the default toolkit and no retries this is equivalent to a normal
    wall-clock timeout. With the Qwen API-wait rule on, the timeout never fires
    while a Qwen request is in flight, and :class:`WallCapReached` is raised at
    the wall-clock safety net (``RPENT_QWEN_WAIT_WALL_FACTOR`` x ``timeout_s``).
    """
    task = asyncio.create_task(awaitable)
    clock = ActiveClock(toolkit)
    cap = qwen_wall_cap_s(timeout_s)
    if cap is None:
        return await _run_budget(task, clock, timeout_s, cap, poll_s)
    previous, _qwen.clock = _qwen.clock, clock
    _qwen.log(
        {
            "kind": "budget",
            "event": "start",
            "t": round(time.time(), 3),
            "budget_s": float(timeout_s),
            "wall_cap_s": cap,
        }
    )
    outcome = "error"
    try:
        result = await _run_budget(task, clock, timeout_s, cap, poll_s)
        outcome = "done"
        return result
    except asyncio.TimeoutError:
        outcome = "timeout"
        raise
    except WallCapReached:
        outcome = "wall_cap"
        raise
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    finally:
        _qwen.log(
            {
                "kind": "budget",
                "event": "end",
                "t": round(time.time(), 3),
                "outcome": outcome,
                "budget_s": float(timeout_s),
                **_qwen.clocks(),
                "perception_wait_s": round(clock.queue_wait_s(), 3),
                "api_retry_wait_s": round(clock.retry_wait_s(), 3),
                "qwen_wait_excluded_s": round(clock.qwen_wait_excluded_s(), 3),
            }
        )
        _qwen.clock = previous


async def _run_budget(
    task: "asyncio.Task[T]",
    clock: ActiveClock,
    timeout_s: float,
    cap: float | None,
    poll_s: float,
) -> T:
    try:
        while not task.done():
            if cap is not None and clock.elapsed_s() >= cap:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                raise WallCapReached(
                    f"API planner stopped at the {WALL_CAP_MARKER}: {cap:.0f}s of wall time = "
                    f"{_qwen.wall_factor:g} x the {timeout_s:g}s active budget ({QWEN_WAIT_WALL_FACTOR_ENV})"
                )
            remaining = timeout_s - clock.active_s()
            if remaining <= 0:
                if cap is not None and qwen_calls_in_flight() > 0:
                    remaining = poll_s  # re-checked once the Qwen request returned
                else:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    raise asyncio.TimeoutError
            wait = min(max(0.01, poll_s), remaining)
            if cap is not None:
                wait = max(0.01, min(wait, cap - clock.elapsed_s()))
            try:
                return await asyncio.wait_for(asyncio.shield(task), timeout=wait)
            except asyncio.TimeoutError:
                continue
        return await task
    except asyncio.CancelledError:
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        raise


def wait_thread_with_active_timeout(
    thread, *, timeout_s: float, toolkit: Any, poll_s: float = 0.2
) -> bool:
    """Join a blocking SDK worker while excluding shared-resource queue waits."""
    clock = ActiveClock(toolkit)
    while thread.is_alive():
        remaining = timeout_s - clock.active_s()
        if remaining <= 0:
            return False
        thread.join(timeout=min(max(0.01, poll_s), remaining))
    return True
