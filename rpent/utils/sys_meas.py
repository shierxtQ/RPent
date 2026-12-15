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

"""Shared-RLDX serving queue, timing telemetry, and budget accounting for RoboCasa.

Every switch is an environment variable that is unset (off) by default. Each call site tests its variable with
``os.environ`` before it imports this module, so with every switch unset this module is never imported and the code
runs as before. A set flag accepts "1" (on) or "0" (off); any other value raises, so a misspelt setting fails loudly.
Call sites: robots/robocasa/env_server.py (RoboCasaEnvFacade.__init__, before robosuite.make),
robots/robocasa/vla_server.py (main: before the model loads, and before serve), robots/robocasa/robot_spec.py
(_spawn_vla_server: the agent's VLA RPC client), robots/robocasa/toolkit.py (RoboCasaToolkit.excluded_wait_s and
resource_timing).

Env server (the episode's robosuite process):
  SYS_COUNTER_FIX=1         robocasa ``Counter.get_reset_regions`` deduplicates its left/right counter-top geoms in
                            append order, ``list(dict.fromkeys(valid_geoms))``, instead of ``list(set(valid_geoms))``
                            (robocasa/models/fixtures/counter.py:813), patched before ``robosuite.make``. The set
                            iterates by object address, so the side a seeded draw picks varied per process.

RLDX server (robots/robocasa/vla_server.py):
  SYS_VLA_FIFO=1            ``vla.predict`` requests reach the model one at a time in strict arrival order (FifoGate)
                            instead of the facade's RWLock write-lock race (rpc_facade.py:162-163, rwlock.py:48-59:
                            ``notify_all`` wakes waiters in no fixed order). Arrival = the TCP accept, numbered in the
                            server's single accept thread (TimedServer.process_request) before the request's thread
                            starts and before its body is read or decoded. SYS_VLA_FIFO_SKIP_S (default 10): a
                            connection still unread that long after its accept stops blocking the queue (logged).
                            The http transport only.
  SYS_VLA_TIMING=<path>     one JSONL row per ``vla.predict``: accept (arrival) and its number, body read, decode,
                            FIFO turn, compute start (the RPC write lock held), compute end (after
                            ``torch.cuda.synchronize()``), reply; batch size; CUDA allocated / per-request peak /
                            reserved memory; live sessions. Session register / drop rows, FIFO skip rows.
                            ``{port}`` and ``{pid}`` in the path are replaced.
  Reported timing:          with SYS_VLA_TIMING, SYS_VLA_FIFO or SYS_VLA_QUEUE_EXCLUDE in the server's environment,
                            every ``vla.predict`` reply envelope gains a ``sys_timing`` key next to ``ok`` /
                            ``result``: queue_s = compute start - accept, compute_s = compute end - compute start,
                            and the stamps. ``check_response`` reads only ``ok`` / ``error`` / ``traceback`` /
                            ``result``, so clients that ignore the key are unaffected.
  SYS_VLA_SEED=<int>        (replay tests) inside the write lock, before each predict, seed torch (CPU and CUDA),
                            numpy and random with ``seed + k``, k = the request's ordinal in its session: the
                            policy's initial noise (rldx/model/core/rldx.py:603, ``torch.randn`` on the default CUDA
                            generator) then no longer depends on other sessions' requests.
  SYS_VLA_MEM_FRACTION=<f>  ``torch.cuda.set_per_process_memory_fraction(f, 0)`` before the model loads.

Agent process (rpent: planner, toolkit, RLDX skill and its VLA client):
  SYS_VLA_QUEUE_EXCLUDE=1   the RoboCasa toolkit's ``excluded_wait_s()`` returns the summed server-reported
                            ``queue_s`` of this process's ``vla.predict`` calls, so shared-RLDX queueing is excluded
                            from the planner budget (``ActiveClock``) and the per-tool limit (``_watch_tool_time``), as
                            the LIBERO toolkit does for its perception arbiter (robots/libero/toolkit.py). A wait is
                            credited when its reply arrives (the client cannot split an in-flight request). The
                            server must report timing (the switch in its environment, or SYS_VLA_TIMING /
                            SYS_VLA_FIFO); replies without it are counted as missing, never guessed.
  SYS_VLA_CLIENT_LOG=1      one JSONL row per ``vla.predict`` in ``<output dir>/sys_vla_client.jsonl`` (session id,
                            send / receive time, the server's ``sys_timing``).
  Either of the two:        the VLA client reads ``sys_timing`` (same request bytes, same result) and the toolkit's
                            ``resource_timing()`` adds the VLA totals to the planner stats.

How the base server queues: ``ThreadingHTTPServer`` runs each request in its own thread (rpent/utils/rpc/http_rpc.py
207-224, one connection per request); the handler reads and decodes the body (http_rpc.py:178-185), then
``vla.predict``, which is not in ``_readonly_methods`` (vla_server.py:97), takes the facade's exclusive RWLock write
lock (rpc_facade.py:162-163). RLDXPolicy holds its own ``_infer_lock`` around the forward pass
(rldx/policy/policy_runtime.py:383-384). One request is on the model at a time, batch size 1.
"""

from __future__ import annotations

import functools
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from rpent.utils.logging import get_logger

logger = get_logger("sys_meas")

FLAGS = (
    "SYS_COUNTER_FIX",
    "SYS_VLA_QUEUE_EXCLUDE",
    "SYS_VLA_CLIENT_LOG",
    "SYS_VLA_FIFO",
)
SERVER_VARS = (
    "SYS_VLA_TIMING",
    "SYS_VLA_SEED",
    "SYS_VLA_MEM_FRACTION",
    "SYS_VLA_FIFO_SKIP_S",
)
ALL_VARS = FLAGS + SERVER_VARS
SCHEMA = "sys_meas/2"
PREDICT = "vla.predict"


# --------------------------------------------------------------------------------------------- switches
def _flag(name: str) -> bool:
    value = os.environ.get(name, "")
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(
        f"{name}={value!r}: a measurement switch must be 1 (on), 0 or unset (off)"
    )


def counter_fix_enabled() -> bool:
    return _flag("SYS_COUNTER_FIX")


def queue_exclude_enabled() -> bool:
    return _flag("SYS_VLA_QUEUE_EXCLUDE")


def client_log_enabled() -> bool:
    return _flag("SYS_VLA_CLIENT_LOG")


def fifo_enabled() -> bool:
    return _flag("SYS_VLA_FIFO")


def client_timing_enabled() -> bool:
    """The VLA client reads the server's sys_timing (either client switch)."""
    exclude, log = queue_exclude_enabled(), client_log_enabled()
    return exclude or log


def vla_timing_path(port: int | None) -> str | None:
    raw = os.environ.get("SYS_VLA_TIMING", "")
    if not raw:
        return None
    if not os.path.isabs(raw):
        raise ValueError(f"SYS_VLA_TIMING={raw!r}: an absolute path is required")
    return raw.replace("{port}", str(port if port is not None else "na")).replace(
        "{pid}", str(os.getpid())
    )


def vla_seed_base() -> int | None:
    raw = os.environ.get("SYS_VLA_SEED", "")
    if raw == "":
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"SYS_VLA_SEED={raw!r}: an integer is required") from None
    if value < 0:
        raise ValueError("SYS_VLA_SEED must be >= 0")
    return value


def vla_mem_fraction() -> float | None:
    raw = os.environ.get("SYS_VLA_MEM_FRACTION", "")
    if raw == "":
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            f"SYS_VLA_MEM_FRACTION={raw!r}: a number in (0, 1] is required"
        ) from None
    if not (0.0 < value <= 1.0):
        raise ValueError(
            f"SYS_VLA_MEM_FRACTION={raw!r}: a number in (0, 1] is required"
        )
    return value


def fifo_skip_s() -> float:
    raw = os.environ.get("SYS_VLA_FIFO_SKIP_S", "")
    if raw == "":
        return 10.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            f"SYS_VLA_FIFO_SKIP_S={raw!r}: a positive number of seconds is required"
        ) from None
    if not (value > 0 and math.isfinite(value)):
        raise ValueError(
            f"SYS_VLA_FIFO_SKIP_S={raw!r}: a positive number of seconds is required"
        )
    return value


def server_reports_timing() -> bool:
    """The RLDX server adds ``sys_timing`` to vla.predict replies (what SYS_VLA_QUEUE_EXCLUDE clients credit)."""
    timing = bool(os.environ.get("SYS_VLA_TIMING"))
    return timing or fifo_enabled() or queue_exclude_enabled()


def active_switches() -> dict[str, str]:
    return {k: os.environ[k] for k in ALL_VARS if os.environ.get(k)}


# --------------------------------------------------------------------------------------------- clock, JSONL
class _Clock:
    """Epoch seconds from the monotonic perf_counter: exact differences, epoch-aligned with other processes."""

    def __init__(self) -> None:
        self.wall0, self.pc0 = time.time(), time.perf_counter()

    def now(self) -> float:
        return self.wall0 + (time.perf_counter() - self.pc0)


CLOCK = _Clock()


class _Jsonl:
    def __init__(self, path: str) -> None:
        self.path = path
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = open(path, "a", buffering=1)

    def write(self, row: dict[str, Any]) -> None:
        line = json.dumps(row, separators=(",", ":"), default=str) + "\n"
        with self._lock:
            self._fh.write(line)


def _r(x: float | None, nd: int = 6) -> float | None:
    return None if x is None else round(float(x), nd)


def _d(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else round(b - a, 6)


# --------------------------------------------------------------------------------------------- (a) counter fix
COUNTER_OLD = "valid_geoms = list(set(valid_geoms))"
COUNTER_NEW = "valid_geoms = list(dict.fromkeys(valid_geoms))"


def apply_counter_fix() -> str:
    """Recompile ``Counter.get_reset_regions`` with the order-preserving dedup (as startstate's ss_trace.py
    --fix-counter). Idempotent; raises if the line is not in the method exactly once. Returns a log line."""
    import inspect
    import textwrap

    import robocasa.models.fixtures.counter as cm

    current = cm.Counter.get_reset_regions
    if getattr(current, "_sys_counter_fix", False):
        return "[sys_meas] SYS_COUNTER_FIX=1: Counter.get_reset_regions already patched"
    src = inspect.getsource(current)
    if src.count(COUNTER_OLD) != 1:
        raise RuntimeError(
            f"SYS_COUNTER_FIX: {COUNTER_OLD!r} found {src.count(COUNTER_OLD)} times in "
            f"{cm.__file__} Counter.get_reset_regions (expected once)"
        )
    namespace: dict[str, Any] = {}
    code = compile(
        textwrap.dedent(src.replace(COUNTER_OLD, COUNTER_NEW)),
        cm.__file__ + "#sys_counter_fix",
        "exec",
    )
    exec(code, cm.__dict__, namespace)  # noqa: S102 - the installed method, one line changed
    fixed = namespace["get_reset_regions"]
    fixed._sys_counter_fix = True
    fixed.__wrapped_original__ = current
    cm.Counter.get_reset_regions = fixed
    _, line = inspect.getsourcelines(current)
    offset = next(i for i, text in enumerate(src.splitlines()) if COUNTER_OLD in text)
    return (
        f"[sys_meas] SYS_COUNTER_FIX=1: {cm.__file__}:{line + offset} Counter.get_reset_regions now uses "
        f"{COUNTER_NEW!r}"
    )


# --------------------------------------------------------------------------------------------- (d) memory fraction
def apply_vla_mem_fraction() -> float | None:
    """SYS_VLA_MEM_FRACTION: cap PyTorch's caching allocator on cuda:0 before the model loads."""
    fraction = vla_mem_fraction()
    if fraction is None:
        return None
    import torch

    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    total = torch.cuda.get_device_properties(0).total_memory
    logger.info(
        "SYS_VLA_MEM_FRACTION=%s: allocator cap %.0f MiB of %.0f MiB on cuda:0",
        fraction,
        fraction * total / 2**20,
        total / 2**20,
    )
    return fraction


# --------------------------------------------------------------------------------------------- (e) FIFO gate
_METHOD_RE = re.compile(rb'\A\s*\{\s*"method"\s*:\s*"([^"\\]{1,200})"')


def peek_method(body: bytes) -> str | None:
    """The RPC method from the raw request body without decoding it: ``HttpRpcClient.call`` serialises
    ``{"method": ..., "args": ..., ...}`` with the method first. None if the body does not start that way (the caller
    then classifies after the full JSON decode)."""
    m = _METHOD_RE.match(body[:300])
    return m.group(1).decode("utf-8", "replace") if m else None


class FifoGate:
    """Strict arrival-order admission of ``vla.predict`` requests (SYS_VLA_FIFO=1).

    Every accepted connection gets the next arrival number in the server's single accept thread (``enter``, called
    by TimedServer.process_request before the connection's thread starts). A connection whose body is not a predict
    is ``resolve``d as soon as its method is known (peeked from the raw body, before JSON decoding); a connection
    that never sends a request (a port probe) is resolved when its handler returns. A predict decodes its body, then
    ``acquire`` waits until no predict holds the turn and every connection numbered before it is resolved; it holds
    the turn through the facade's dispatch (session check, write lock, the model) and ``release``s it before its
    reply is encoded. So predicts reach the model in accept order, one at a time, while later ones decode in
    parallel. A connection still unread (no method known) ``skip_s`` after its accept stops blocking (a ``fifo_skip``
    row); should it then turn out to be a predict, it is the oldest waiter and takes the next turn. A connection that
    carries a second request (HTTP keep-alive, which HttpRpcClient never uses) gets a new number at that request.
    """

    def __init__(
        self,
        skip_s: float = 10.0,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.skip_s = float(skip_s)
        self._cond = threading.Condition(threading.Lock())
        self._last = 0
        self._pending: dict[
            int, list[Any]
        ] = {}  # arrival number -> [state "new" | "wait" | "run", accept time]
        self._running: int | None = None
        self._skipped: set[int] = set()
        self._on_event = on_event
        self.granted = 0
        self.skips = 0

    def enter(self, t_accept: float) -> int:
        with self._cond:
            self._last += 1
            self._pending[self._last] = ["new", t_accept]
            return self._last

    def resolve(self, aseq: int) -> None:
        """Idempotent: the connection no longer blocks (not a predict, served, failed, or closed)."""
        with self._cond:
            if self._pending.pop(aseq, None) is not None:
                if self._running == aseq:
                    self._running = None
                self._cond.notify_all()

    release = resolve

    def mark_predict(self, aseq: int) -> None:
        """The body is a vla.predict, being decoded: it blocks later predicts and is never skipped."""
        with self._cond:
            entry = self._pending.get(aseq)
            if entry is not None and entry[0] == "new":
                entry[0] = "pred"

    def _head(self, now: float) -> tuple[int | None, float | None]:
        """The smallest arrival number that blocks, and when a skip would change it. States: "new" (no method known
        yet: the only state that is skipped once stale), "pred" (a predict being decoded), "wait", "run"."""
        for s in sorted(self._pending):
            state, t = self._pending[s]
            if state == "new" and now - t >= self.skip_s:
                if s not in self._skipped:
                    self._skipped.add(s)
                    self.skips += 1
                    if self._on_event is not None:
                        self._on_event(
                            {
                                "event": "fifo_skip",
                                "t": _r(now),
                                "aseq": s,
                                "age_s": _r(now - t),
                            }
                        )
                continue
            return s, (t + self.skip_s if state == "new" else None)
        return None, None

    def acquire(self, aseq: int) -> float:
        """Wait for ``aseq``'s turn (a decoded vla.predict); returns the seconds it waited."""
        t0 = CLOCK.now()
        with self._cond:
            entry = self._pending.get(aseq)
            if entry is None:  # resolved early by a handler error path: queue it now
                entry = self._pending[aseq] = ["wait", t0]
            entry[0] = "wait"
            while True:
                now = CLOCK.now()
                head, deadline = self._head(now)
                if self._running is None and head == aseq:
                    break
                self._cond.wait(
                    None if deadline is None else max(0.001, deadline - now)
                )
            entry[0] = "run"
            self._running = aseq
            self.granted += 1
        return CLOCK.now() - t0

    def state(self) -> dict[str, Any]:
        with self._cond:
            return {
                "pending": len(self._pending),
                "running": self._running,
                "granted": self.granted,
                "skips": self.skips,
                "last_aseq": self._last,
            }


# --------------------------------------------------------------------------------------------- (b) server timing
_REQ = (
    threading.local()
)  # per request thread: t_accept and aseq (server), ctx (handler)


def _batch_size(args: tuple, kwargs: dict) -> int | None:
    obs = args[0] if args else kwargs.get("obs_dict")
    if isinstance(obs, dict):
        for key in sorted(obs):
            shape = getattr(obs[key], "shape", None)
            if key.startswith("video.") and shape:
                return int(shape[0])
        for value in obs.values():
            shape = getattr(value, "shape", None)
            if shape:
                return int(shape[0])
    return None


def _cuda_torch():
    """torch, when this process already initialised CUDA (the real server); None otherwise (stub tests): this module
    never initialises CUDA itself."""
    torch = sys.modules.get("torch")
    try:
        if (
            torch is not None
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        ):
            return torch
    except Exception:
        pass
    return None


class VlaServerTiming:
    """Per-request timing, memory and optional seeding around the facade's ``vla.predict`` handler."""

    def __init__(
        self,
        *,
        path: str | None,
        seed_base: int | None,
        port: int | None,
        facade: Any = None,
        gate: FifoGate | None = None,
    ):
        self.path, self.seed_base, self.port, self.facade, self.gate = (
            path,
            seed_base,
            port,
            facade,
            gate,
        )
        self.out = _Jsonl(path) if path else None
        self._lock = threading.Lock()
        self._seq = 0
        self._session_k: dict[str, int] = {}
        self._cum_peak = 0

    # ---- rows
    def write(self, row: dict[str, Any]) -> None:
        if self.out is not None:
            self.out.write(row)

    def _sessions(self) -> dict[str, int | None]:
        live = getattr(self.facade, "_sessions", None)
        registry = None
        try:
            registry = len(self.facade.policy.policy.registry._sessions)
        except Exception:
            pass
        return {
            "sessions_live": len(live) if isinstance(live, dict) else None,
            "registry_sessions": registry,
        }

    def memory(self) -> dict[str, Any]:
        torch = _cuda_torch()
        if torch is None:
            return {}
        return {
            "alloc_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
            "reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 1),
            "max_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        }

    def start_row(self) -> dict[str, Any]:
        torch = sys.modules.get("torch")
        row = {
            "event": "server_start",
            "schema": SCHEMA,
            "t": _r(CLOCK.now()),
            "pid": os.getpid(),
            "port": self.port,
            "seed_base": self.seed_base,
            "switches": active_switches(),
            "fifo": self.gate is not None,
            "fifo_skip_s": self.gate.skip_s if self.gate is not None else None,
            "torch": getattr(torch, "__version__", None),
            **self.memory(),
            **self._sessions(),
        }
        cuda = _cuda_torch()
        if cuda is not None:
            props = cuda.cuda.get_device_properties(0)
            row.update(
                device=props.name,
                total_mib=round(props.total_memory / 2**20, 1),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
        return row

    def session_event(self, event: str, session_id: str) -> None:
        self.write(
            {
                "event": event,
                "t": _r(CLOCK.now()),
                "sid": session_id,
                **self._sessions(),
                **self.memory(),
            }
        )

    # ---- seeding
    def _seed(self, seed: int) -> None:
        random.seed(seed)
        np = sys.modules.get("numpy")
        if np is not None:
            np.random.seed(seed % 2**32)
        torch = sys.modules.get("torch")
        if torch is not None:
            torch.manual_seed(seed)  # CPU and every CUDA device's default generator

    # ---- the predict wrapper (runs inside the facade's write lock)
    def wrap_predict(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def predict(*args: Any, session_id: str, **kwargs: Any) -> Any:
            return self._call(fn, args, kwargs, session_id)

        predict._sys_meas_wrapped = fn  # type: ignore[attr-defined]
        return predict

    def _call(
        self, fn: Callable[..., Any], args: tuple, kwargs: dict, session_id: str
    ) -> Any:
        t_start = CLOCK.now()  # the write lock is held from here on (rpc_facade.py:162)
        ctx = getattr(_REQ, "ctx", None)
        with self._lock:
            k = self._session_k.get(session_id, 0)
            self._session_k[session_id] = k + 1
            self._seq += 1
            seq = self._seq
        seed = None if self.seed_base is None else self.seed_base + k
        if seed is not None:
            self._seed(seed)
        torch = _cuda_torch()
        mem = torch is not None and self.out is not None
        alloc0 = None
        if mem:
            torch.cuda.reset_peak_memory_stats()
            alloc0 = torch.cuda.memory_allocated()
        error = None
        try:
            result = fn(*args, session_id=session_id, **kwargs)
            if torch is not None:
                torch.cuda.synchronize()
            return result
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]
            raise
        finally:
            t_end = CLOCK.now()
            row: dict[str, Any] = {
                "seq": seq,
                "sid": session_id,
                "k": k,
                "seed": seed,
                "t_compute_start": _r(t_start),
                "t_compute_end": _r(t_end),
                "compute_s": _d(t_start, t_end),
                "batch": _batch_size(args, kwargs),
                "error": error,
            }
            if mem:
                peak = torch.cuda.max_memory_allocated()
                self._cum_peak = max(self._cum_peak, peak)
                row.update(
                    alloc0_mib=round(alloc0 / 2**20, 1),
                    alloc1_mib=round(torch.cuda.memory_allocated() / 2**20, 1),
                    peak_mib=round(peak / 2**20, 1),
                    cum_peak_mib=round(self._cum_peak / 2**20, 1),
                    reserved_mib=round(torch.cuda.memory_reserved() / 2**20, 1),
                )
            if self.out is not None:
                row.update(self._sessions())
            if ctx is not None:
                ctx["predict"] = (
                    row  # the HTTP handler adds arrival / reply times, replies, and logs the row
                )
            elif self.out is not None:
                self.write(
                    {"event": "predict", "t": _r(t_end), "handler": False, **row}
                )

    # ---- the reply envelope and the full row (HTTP handler)
    @staticmethod
    def envelope(ctx: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
        arrive = (
            ctx.get("t_accept")
            if ctx.get("t_accept") is not None
            else ctx.get("t_post")
        )
        start = pred.get("t_compute_start")
        return {
            "v": 2,
            "seq": pred.get("seq"),
            "k": pred.get("k"),
            "aseq": ctx.get("aseq"),
            "fifo": ctx.get("fifo", False),
            "t_arrive": _r(arrive),
            "t_compute_start": start,
            "t_compute_end": pred.get("t_compute_end"),
            "queue_s": _d(arrive, start),
            "compute_s": pred.get("compute_s"),
            "lock_wait_s": _d(ctx.get("t_decoded"), start),
            "fifo_wait_s": _r(ctx.get("fifo_wait_s")),
            "batch": pred.get("batch"),
        }

    def log_predict(self, ctx: dict[str, Any], ok: Any) -> None:
        if self.out is None:
            return
        pred = ctx.get("predict") or {}
        arrive = (
            ctx.get("t_accept")
            if ctx.get("t_accept") is not None
            else ctx.get("t_post")
        )
        start = pred.get("t_compute_start")
        row = {
            "event": "predict",
            "t": _r(ctx.get("t_reply")),
            "handler": True,
            "ok": bool(ok),
            "aseq": ctx.get("aseq"),
            "fifo": ctx.get("fifo", False),
            "t_accept": _r(ctx.get("t_accept")),
            "t_post": _r(ctx.get("t_post")),
            "t_body": _r(ctx.get("t_body")),
            "t_decoded": _r(ctx.get("t_decoded")),
            "t_turn": _r(ctx.get("t_turn")),
            "t_encoded": _r(ctx.get("t_encoded")),
            "t_reply": _r(ctx.get("t_reply")),
            "accept_to_post_s": _d(ctx.get("t_accept"), ctx.get("t_post")),
            "recv_s": _d(ctx.get("t_post"), ctx.get("t_body")),
            "decode_s": _d(ctx.get("t_body"), ctx.get("t_decoded")),
            "fifo_wait_s": _r(ctx.get("fifo_wait_s")),
            "lock_wait_s": _d(ctx.get("t_decoded"), start),
            "queue_s": _d(arrive, start),
            "encode_s": _d(pred.get("t_compute_end"), ctx.get("t_encoded")),
            "reply_s": _d(ctx.get("t_encoded"), ctx.get("t_reply")),
            "bytes_in": ctx.get("bytes_in"),
            "bytes_out": ctx.get("bytes_out"),
            "write_error": ctx.get("write_error"),
            "sid": pred.get("sid", ctx.get("sid")),
            **{k: v for k, v in pred.items() if k != "sid"},
        }
        self.write(row)


def _timed_server_classes():
    from rpent.utils.rpc.http_rpc import (
        HttpRpcServer,
        _from_json,
        _HttpRpcHandler,
        _NumpyEncoder,
        logger,
    )
    from rpent.utils.rpc.rpc_facade import make_error_response

    class TimedHandler(_HttpRpcHandler):
        """``_HttpRpcHandler.do_POST`` (http_rpc.py:172-204) line for line, plus time stamps, the FIFO gate (when on)
        and, for a ``vla.predict`` that reached the model, the ``sys_timing`` envelope key."""

        def do_POST(self) -> None:
            timing: VlaServerTiming = self.server.sys_timing  # type: ignore[attr-defined]
            gate: FifoGate | None = self.server.sys_gate  # type: ignore[attr-defined]
            t_post = CLOCK.now()
            # one request per connection (HttpRpcClient, HTTP/1.0): the accept stamp and number are consumed here, a
            # second request on a kept-alive connection gets its own number at this point
            t_accept, aseq = (
                getattr(_REQ, "t_accept", None),
                getattr(_REQ, "aseq", None),
            )
            _REQ.t_accept = _REQ.aseq = None
            if gate is not None and aseq is None:
                aseq = gate.enter(t_post)
            ctx: dict[str, Any] = {
                "t_accept": t_accept,
                "t_post": t_post,
                "aseq": aseq,
                "fifo": gate is not None,
            }
            _REQ.ctx = ctx
            try:
                self._timed_post(timing, gate, ctx)
            finally:
                _REQ.ctx = None
                if gate is not None and aseq is not None:
                    gate.resolve(aseq)

        def _timed_post(
            self, timing: VlaServerTiming, gate: FifoGate | None, ctx: dict[str, Any]
        ) -> None:
            if self.path != "/call":
                self.send_response(404)
                self.end_headers()
                return
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length) if content_length > 0 else b""
            ctx["t_body"], ctx["bytes_in"] = CLOCK.now(), len(body)
            aseq = ctx.get("aseq")
            gated = gate is not None and aseq is not None
            if gated:
                peeked = peek_method(body)  # before JSON / array decoding
                if peeked == PREDICT:
                    gate.mark_predict(aseq)
                elif peeked is not None:
                    gate.resolve(aseq)  # not a predict: never blocks the queue
            method = None
            try:
                request = json.loads(body)
                method = request["method"]
                if gated and method != PREDICT:
                    gate.resolve(aseq)
                args = tuple(_from_json(v) for v in request.get("args", []))
                kwargs = {
                    k: _from_json(v) for k, v in request.get("kwargs", {}).items()
                }
                session_id = request.get("session_id")
                ctx.update(t_decoded=CLOCK.now(), method=method, sid=session_id)
                turn = gated and method == PREDICT
                if turn:
                    ctx["fifo_wait_s"] = gate.acquire(aseq)
                    ctx["t_turn"] = CLOCK.now()
                try:
                    if session_id is None:
                        result = self.server.dispatch(method, args, kwargs)  # type: ignore[attr-defined]
                    else:
                        result = self.server.dispatch(  # type: ignore[attr-defined]
                            method, args, kwargs, session_id=session_id
                        )
                finally:
                    if turn:
                        gate.release(aseq)
                response: dict = {"ok": True, "result": result}
            except Exception as exc:
                response = make_error_response(exc)
            pred = ctx.get("predict")
            if method == PREDICT and pred is not None:
                response["sys_timing"] = timing.envelope(ctx, pred)

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            try:
                payload = json.dumps(response, cls=_NumpyEncoder).encode("utf-8")
                ctx["t_encoded"], ctx["bytes_out"] = CLOCK.now(), len(payload)
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError) as exc:
                logger.debug("rpc http write failed: %s", exc)
                ctx["write_error"] = str(exc)
            ctx["t_reply"] = CLOCK.now()
            if method == PREDICT:
                timing.log_predict(ctx, response.get("ok"))

    class TimedServer(HttpRpcServer):
        """``HttpRpcServer`` that stamps (and, with FIFO, numbers) each connection when it is accepted, in the
        server's accept thread before the connection's thread starts."""

        def __init__(
            self,
            server_address,
            dispatch,
            timing: VlaServerTiming,
            gate: FifoGate | None = None,
        ):
            self.sys_timing = timing
            self.sys_gate = gate
            self._sys_accept: dict[int, tuple[float, int | None]] = {}
            self._sys_accept_lock = threading.Lock()
            super().__init__(server_address, dispatch)
            self.RequestHandlerClass = TimedHandler

        def process_request(self, request, client_address):
            stamp = CLOCK.now()
            aseq = self.sys_gate.enter(stamp) if self.sys_gate is not None else None
            with self._sys_accept_lock:
                self._sys_accept[id(request)] = (stamp, aseq)
            try:
                super().process_request(request, client_address)
            except BaseException:
                with self._sys_accept_lock:
                    self._sys_accept.pop(id(request), None)
                if aseq is not None:
                    self.sys_gate.resolve(aseq)
                raise

        def finish_request(self, request, client_address):
            with self._sys_accept_lock:
                stamp, aseq = self._sys_accept.pop(id(request), (None, None))
            _REQ.t_accept, _REQ.aseq = stamp, aseq
            try:
                super().finish_request(request, client_address)
            finally:
                _REQ.t_accept = _REQ.aseq = None
                if aseq is not None:
                    self.sys_gate.resolve(
                        aseq
                    )  # a connection that never sent a request (a port probe)

    return TimedServer, TimedHandler


def _bind_timed(
    timing: VlaServerTiming,
    gate: FifoGate | None,
    original: Callable[..., Any],
    transport,
    host,
    port,
    dispatch,
):
    """``RpcFacade._bind_and_announce`` (rpc_facade.py:249-271) with the timed HTTP server."""
    if transport != "http":
        if gate is not None:
            raise ValueError(
                "SYS_VLA_FIFO=1 needs the http transport (--transport http)"
            )
        return original(transport, host, port, dispatch)
    from rpent.utils.rpc.rpc_facade import logger

    server_cls, _ = _timed_server_classes()
    server = server_cls((host, port), dispatch, timing, gate)
    bound_host, bound_port = server.server_address
    client_host = "127.0.0.1" if bound_host == "0.0.0.0" else bound_host
    url = f"{transport}://{client_host}:{bound_port}"
    print(f"RPC server listening on {url}", flush=True)
    logger.info("RPC server listening on %s", url)
    return server


def attach_vla_server(facade: Any, *, port: int | None) -> VlaServerTiming | None:
    """The RLDX server switches: wrap the facade's ``vla.predict`` handler (SYS_VLA_SEED, or any reporting switch)
    and, when the server reports timing (SYS_VLA_TIMING, SYS_VLA_FIFO, SYS_VLA_QUEUE_EXCLUDE), its HTTP server: the
    timed server and handler, with the FIFO gate when SYS_VLA_FIFO=1. On the instance; the classes are untouched.
    Returns None when no switch applies."""
    path, seed, fifo, report = (
        vla_timing_path(port),
        vla_seed_base(),
        fifo_enabled(),
        server_reports_timing(),
    )
    if not report and seed is None:
        return None
    timing = VlaServerTiming(path=path, seed_base=seed, port=port, facade=facade)
    gate = FifoGate(fifo_skip_s(), on_event=timing.write) if fifo else None
    timing.gate = gate
    facade._rpc[PREDICT] = timing.wrap_predict(facade._rpc[PREDICT])
    if report:
        facade._bind_and_announce = functools.partial(
            _bind_timed, timing, gate, facade._bind_and_announce
        )
    if path is not None:
        register, on_drop = facade.register_session, facade._on_session_drop

        def register_session(session_id: str) -> dict:
            out = register(session_id)
            timing.session_event("session_register", session_id)
            return out

        def _on_session_drop(session_id: str) -> None:
            try:
                on_drop(session_id)
            finally:
                timing.session_event("session_drop", session_id)

        facade.register_session = register_session
        facade._on_session_drop = _on_session_drop
        timing.write(timing.start_row())
    logger.info(
        "RLDX server switches %s: reported timing %s, FIFO %s%s, timing log %s, per-request seed base %s",
        active_switches(),
        report,
        fifo,
        f" (skip {gate.skip_s:g} s)" if gate is not None else "",
        path,
        seed,
    )
    return timing


# --------------------------------------------------------------------------------------------- (c) client side
_ACC_LOCK = threading.Lock()
_ACC: dict[str, float] = {
    "predicts": 0,
    "with_timing": 0,
    "missing_timing": 0,
    "errors": 0,
    "queue_s": 0.0,
    "compute_s": 0.0,
    "rtt_s": 0.0,
}


def vla_queue_wait_s() -> float:
    """Summed server-reported queue_s of this process's completed vla.predict calls."""
    with _ACC_LOCK:
        return float(_ACC["queue_s"])


def vla_client_totals() -> dict[str, Any]:
    with _ACC_LOCK:
        out = dict(_ACC)
    out.update(
        queue_s=round(out["queue_s"], 3),
        compute_s=round(out["compute_s"], 3),
        rtt_s=round(out["rtt_s"], 3),
        queue_excluded=queue_exclude_enabled(),
    )
    return out


def _finite_nonneg(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x >= 0 else None


def _timed_client_class():
    from rpent.utils.rpc.http_rpc import (
        DEFAULT_TIMEOUT_S,
        HttpRpcClient,
        _from_json,
        _NumpyEncoder,
    )
    from rpent.utils.rpc.rpc_client import RpcError, check_response

    class TimedHttpRpcClient(HttpRpcClient):
        """``HttpRpcClient`` whose ``call`` is ``HttpRpcClient.call`` (http_rpc.py:99-140) line for line: the same
        request bytes and the same result or error. For ``vla.predict`` it also records the reply's ``sys_timing``."""

        def __init__(
            self,
            base_url: str,
            *,
            enable_sessions: bool = False,
            log_path: str | None = None,
        ) -> None:
            super().__init__(base_url, enable_sessions=enable_sessions)
            self._sys_log = _Jsonl(log_path) if log_path else None
            self._sys_seq = 0

        def call(
            self,
            method: str,
            args: tuple = (),
            kwargs: dict | None = None,
            *,
            timeout_s: float | None = None,
        ) -> Any:
            payload = {
                "method": method,
                "args": list(args),
                "kwargs": kwargs or {},
                "session_id": self._session_id,
            }
            body = json.dumps(payload, cls=_NumpyEncoder).encode("utf-8")
            url = f"{self._base_url}/call"
            request_timeout = timeout_s if timeout_s is not None else DEFAULT_TIMEOUT_S

            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t_send = CLOCK.now()
            try:
                open_request = (
                    self._opener.open if self._opener else urllib.request.urlopen
                )
                with open_request(req, timeout=request_timeout) as resp:
                    raw = resp.read()
            except urllib.error.HTTPError as exc:
                raw = exc.read()
            except OSError as exc:
                if method == PREDICT:
                    self._sys_record(
                        t_send,
                        CLOCK.now(),
                        None,
                        ok=False,
                        error=str(exc)[:200],
                        size=len(body),
                    )
                raise RpcError(method, f"HTTP request failed: {exc}") from exc
            t_recv = CLOCK.now()

            try:
                response = _from_json(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise RpcError(method, f"invalid JSON response: {exc}") from exc

            if method == PREDICT:
                sys_timing = (
                    response.get("sys_timing") if isinstance(response, dict) else None
                )
                ok = bool(isinstance(response, dict) and response.get("ok"))
                self._sys_record(t_send, t_recv, sys_timing, ok=ok, size=len(body))
            return check_response(response, method)

        def _sys_record(
            self,
            t_send: float,
            t_recv: float,
            sys_timing: Any,
            *,
            ok: bool,
            size: int,
            error: str | None = None,
        ) -> None:
            timing = sys_timing if isinstance(sys_timing, dict) else None
            queue = _finite_nonneg(timing.get("queue_s")) if timing else None
            compute = _finite_nonneg(timing.get("compute_s")) if timing else None
            with _ACC_LOCK:
                self._sys_seq += 1
                seq = self._sys_seq
                _ACC["predicts"] += 1
                _ACC["rtt_s"] += t_recv - t_send
                if not ok:
                    _ACC["errors"] += 1
                if queue is None:
                    _ACC["missing_timing"] += 1
                else:
                    _ACC["with_timing"] += 1
                    _ACC["queue_s"] += queue
                    _ACC["compute_s"] += compute or 0.0
            if self._sys_log is not None:
                self._sys_log.write(
                    {
                        "seq": seq,
                        "sid": self._session_id,
                        "pid": os.getpid(),
                        "t_send": _r(t_send),
                        "t_recv": _r(t_recv),
                        "rtt_s": _d(t_send, t_recv),
                        "ok": ok,
                        "bytes_out": size,
                        "error": error,
                        "server": timing,
                    }
                )

    return TimedHttpRpcClient


def vla_rpc_client(endpoint: str, output_dir: Any):
    """The agent's VLA RPC client when a client switch is on (http endpoints only)."""
    from rpent.utils.rpc.client_utils import parse_endpoint

    protocol, host, port = parse_endpoint(endpoint)
    if protocol != "http":
        raise ValueError(
            f"SYS_VLA_QUEUE_EXCLUDE / SYS_VLA_CLIENT_LOG need an http VLA endpoint, got {endpoint!r}"
        )
    log_path = (
        os.path.join(str(output_dir), "sys_vla_client.jsonl")
        if client_log_enabled() and output_dir
        else None
    )
    client = _timed_client_class()(
        f"http://{host}:{port}", enable_sessions=True, log_path=log_path
    )
    logger.info(
        "VLA client switches %s: queue exclusion %s, log %s",
        active_switches(),
        queue_exclude_enabled(),
        log_path,
    )
    return client
