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

"""Shared-RLDX serving switches (rpent/utils/sys_meas.py): the FIFO gate, the reported queue time, its exclusion.

In-process only: a stub facade (no model, no GPU) behind the module's timed HTTP server on a loopback port."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from rpent.robots.components.vla_facade_base import BaseVLAFacade
from rpent.utils import sys_meas
from rpent.utils.rpc.client_utils import wait_for_ready
from rpent.utils.rpc.http_rpc import HttpRpcClient

SWITCHES = sys_meas.ALL_VARS


@pytest.fixture(autouse=True)
def _no_switches(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)


def test_flags_accept_only_0_1_or_unset(monkeypatch):
    assert sys_meas.fifo_enabled() is False
    monkeypatch.setenv("SYS_VLA_FIFO", "1")
    assert sys_meas.fifo_enabled() is True
    monkeypatch.setenv("SYS_VLA_FIFO", "0")
    assert sys_meas.fifo_enabled() is False
    monkeypatch.setenv("SYS_VLA_FIFO", "yes")
    with pytest.raises(ValueError):
        sys_meas.fifo_enabled()
    monkeypatch.setenv("SYS_VLA_FIFO_SKIP_S", "-1")
    with pytest.raises(ValueError):
        sys_meas.fifo_skip_s()


def test_server_reports_timing_only_with_a_switch(monkeypatch):
    assert sys_meas.server_reports_timing() is False
    for name, value in (
        ("SYS_VLA_QUEUE_EXCLUDE", "1"),
        ("SYS_VLA_FIFO", "1"),
        ("SYS_VLA_TIMING", "/tmp/x.jsonl"),
    ):
        monkeypatch.setenv(name, value)
        assert sys_meas.server_reports_timing() is True
        monkeypatch.delenv(name)


def test_peek_method_reads_the_raw_body():
    assert (
        sys_meas.peek_method(b'{"method": "vla.predict", "args": []}') == "vla.predict"
    )
    assert sys_meas.peek_method(b'{"method": "healthz", "args": []}') == "healthz"
    assert sys_meas.peek_method(b'{"args": [], "method": "vla.predict"}') is None


def test_gate_grants_in_arrival_order():
    gate = sys_meas.FifoGate(skip_s=5.0)
    seqs = [gate.enter(sys_meas.CLOCK.now()) for _ in range(5)]
    gate.resolve(seqs[1])  # not a predict
    grants, lock = [], threading.Lock()

    def waiter(s):
        gate.mark_predict(s)
        gate.acquire(s)
        with lock:
            grants.append(s)
        time.sleep(0.01)
        gate.release(s)

    threads = []
    for s in reversed([seqs[0], seqs[2], seqs[3], seqs[4]]):
        t = threading.Thread(target=waiter, args=(s,))
        t.start()
        threads.append(t)
        time.sleep(0.01)
    for t in threads:
        t.join(timeout=10)
    assert grants == [seqs[0], seqs[2], seqs[3], seqs[4]]


def test_gate_skips_an_unread_connection_and_never_a_marked_predict():
    events = []
    gate = sys_meas.FifoGate(skip_s=0.2, on_event=events.append)
    a, b = gate.enter(sys_meas.CLOCK.now()), gate.enter(sys_meas.CLOCK.now())
    t0 = time.perf_counter()
    gate.acquire(b)
    assert 0.15 <= time.perf_counter() - t0 < 2.0
    assert [e["aseq"] for e in events] == [a]
    gate.release(b)
    p, q = gate.enter(sys_meas.CLOCK.now()), gate.enter(sys_meas.CLOCK.now())
    gate.mark_predict(p)
    done = []
    t = threading.Thread(
        target=lambda: (gate.acquire(q), done.append(q), gate.release(q))
    )
    t.start()
    time.sleep(0.4)
    assert not done  # p (being decoded) is not skipped
    gate.acquire(p)
    gate.release(p)
    t.join(timeout=5)
    assert done == [q]


class _StubFacade(BaseVLAFacade):
    def __init__(self, compute_s):
        super().__init__(enable_sessions=True)
        self.compute_s = compute_s

    def predict(self, obs_dict, options, *, session_id):
        time.sleep(self.compute_s)
        return {"action.x": np.full((1, 4, 1), float(len(session_id)), np.float32)}


def _serve(monkeypatch, **switches):
    for name, value in switches.items():
        monkeypatch.setenv(name, value)
    facade = _StubFacade(0.05)
    sys_meas.attach_vla_server(facade, port=None)
    server = facade._bind_and_announce("http", "127.0.0.1", 0, facade._dispatch)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return facade, server, f"http://127.0.0.1:{server.server_address[1]}"


def _burst(url, n, gap_s):
    clients = [HttpRpcClient(url, enable_sessions=True) for _ in range(n)]
    for c in clients:
        wait_for_ready(c, timeout_s=10)
    replies = [None] * n
    start = time.perf_counter() + 0.1

    def go(i):
        while time.perf_counter() < start + i * gap_s:
            time.sleep(0.0005)
        body = {
            "method": "vla.predict",
            "args": [{"x": np.zeros((1, 1), np.float32)}, {}],
            "kwargs": {},
            "session_id": clients[i]._session_id,
        }
        import json
        import urllib.request

        from rpent.utils.rpc.http_rpc import _NumpyEncoder

        req = urllib.request.Request(
            f"{url}/call",
            data=json.dumps(body, cls=_NumpyEncoder).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            req, timeout=30
        ) as resp:
            replies[i] = json.loads(resp.read())

    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    return replies


def test_fifo_serves_predicts_in_arrival_order(monkeypatch):
    _, server, url = _serve(monkeypatch, SYS_VLA_FIFO="1")
    try:
        replies = _burst(url, 8, 0.015)
    finally:
        server.shutdown()
        server.server_close()
    timing = [r["sys_timing"] for r in replies]
    by_start = sorted(range(8), key=lambda i: timing[i]["t_compute_start"])
    assert by_start == list(range(8))  # served in send order
    assert all(
        t["fifo"] is True and t["queue_s"] >= t["fifo_wait_s"] - 1e-6 for t in timing
    )
    assert all(
        abs(t["queue_s"] - (t["t_compute_start"] - t["t_arrive"])) < 1e-5
        for t in timing
    )


def test_queue_exclusion_credits_the_reported_queue(monkeypatch):
    from robots.robocasa.toolkit import RoboCasaToolkit

    toolkit = RoboCasaToolkit.__new__(RoboCasaToolkit)
    assert (
        toolkit.excluded_wait_s() == 0.0 and toolkit.resource_timing() == {}
    )  # switches off: the base values
    monkeypatch.setenv("SYS_VLA_QUEUE_EXCLUDE", "1")
    _, server, url = _serve(
        monkeypatch
    )  # the switch in the server's environment: it reports timing
    before = sys_meas.vla_queue_wait_s()
    try:
        client = sys_meas.vla_rpc_client(url, None)
        wait_for_ready(client, timeout_s=10)
        reply = [
            client.call("vla.predict", args=({"x": np.zeros((1, 1), np.float32)}, {}))
            for _ in range(3)
        ]
    finally:
        server.shutdown()
        server.server_close()
    assert all("action.x" in r for r in reply)
    totals = toolkit.resource_timing()["vla"]
    assert totals["queue_excluded"] is True and totals["with_timing"] >= 3
    assert toolkit.excluded_wait_s() == pytest.approx(sys_meas.vla_queue_wait_s())
    assert sys_meas.vla_queue_wait_s() >= before
