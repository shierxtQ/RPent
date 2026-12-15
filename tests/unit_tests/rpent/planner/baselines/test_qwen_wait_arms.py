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

"""The Qwen API-wait rule (``RPENT_QWEN_WAIT=1``) in the baseline arms: COPE's draft batch, hsp_lite's replan clock.

With the rule off every row stays as before; with it on, COPE's 4 drafts are one batch that excludes
``max(0, wall - max_i F_i)`` (their per-request exclusion suppressed), and the timed replan runs on the
budget's new-rule active time. The evidence replays both.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from rpent.planner import cope as CP
from rpent.planner import escalation as E
from rpent.planner import spec_verify as spec_
from rpent.planner import timing
from scripts.ecc_robocasa import baseline_evidence as BE
from scripts.ecc_robocasa import cope_evidence as CE
from scripts.ecc_robocasa import hybrid_episode as HE
from tests.unit_tests.rpent.planner.baselines.world import (
    AGENT_TOOLS,
    START,
    TASK,
    Scripted,
    World,
    drive,
    note_of,
    rows,
    tool_defs,
)

#: F = 0.05 + 0.02 per 1k uncached + 0.01 per 1k cached + 0.01 per 100 output tokens.
COEF = "0.05,0.02,0.01,0.01"
COEF_T = (0.05, 0.02, 0.01, 0.01)
#: A draft's usage, and its F: 0.05 + 0.02 * 3 + 0.01 * 1 + 0.01 * 0.5 = 0.125 s.
USAGE = RequestUsage(input_tokens=4000, cache_read_tokens=1000, output_tokens=50)
F_DRAFT = 0.125


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    for name in (
        timing.QWEN_WAIT_ENV,
        timing.QWEN_WAIT_F_ENV,
        timing.QWEN_WAIT_WALL_FACTOR_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    timing.reset_qwen_wait()
    yield
    timing.reset_qwen_wait()


def _on(monkeypatch: pytest.MonkeyPatch, coef: str = COEF) -> None:
    monkeypatch.setenv(timing.QWEN_WAIT_ENV, "1")
    monkeypatch.setenv(timing.QWEN_WAIT_F_ENV, coef)


# -- COPE -----------------------------------------------------------------------------------------------------


def _cope_worker(delay_s: float, *, steps: list[Any], fail: tuple[int, ...] = ()):
    """COPE's worker: 4 drafts per step (each ``delay_s``, the scripted usage), the gate picks candidate 1."""
    state = {"n": 0}

    async def reply(messages, info):
        if note_of(messages).startswith("[gate]"):
            return ModelResponse(
                parts=[TextPart('{"selection": 1, "reason": "ok"}')], usage=USAGE
            )
        k = state["n"]
        state["n"] += 1
        await asyncio.sleep(delay_s)
        if k % 4 in fail:
            raise RuntimeError("draft failed (scripted)")
        step = k // 4
        name = steps[step] if step < len(steps) else "finish"
        name, args = (
            name
            if isinstance(name, tuple)
            else (
                name,
                {"status": "success", "summary": "ok"} if name == "finish" else {},
            )
        )
        return ModelResponse(
            parts=[TextPart("rationale"), ToolCallPart(name, dict(args))], usage=USAGE
        )

    return FunctionModel(reply, model_name="qwen3.8-27b")


def _cope(tmp_path, worker) -> CP.CopeModel:
    return CP.CopeModel(
        worker,
        Scripted([], name="gpt-6-astra", default=("choose_draft", {"code": "A"})).model,
        spec=CP.cope_spec("wrapper"),
        worker_settings={"extra_body": {"enable_thinking": False}},
        senior_settings={"openai_reasoning_effort": "high"},
        log_path=tmp_path / "escalation.jsonl",
        task=TASK,
        senior_max_images=40,
    )


def _want(tmp_path=None, *, qwen_wait: bool) -> dict:
    want = BE.expected_for(
        "cope",
        worker="qwen3.8-27b",
        senior="gpt-6-astra",
        task=TASK,
        senior_effort="high",
        senior_max_images=40,
        gate_retry="wrapper",
    )
    if qwen_wait:
        want["qwen_wait_batch"] = CE.BATCH_RULE
    return want


def test_cope_with_the_rule_off_writes_the_rows_it_always_wrote(tmp_path):
    model = _cope(tmp_path, _cope_worker(0.0, steps=[*START, "navigate_to"]))
    drive(model, World(), 4, params=tool_defs(*AGENT_TOOLS))
    log = rows(tmp_path / "escalation.jsonl")
    assert "qwen_wait_batch" not in log[0]["config"]
    assert not [r for r in log if CP.BATCH_KEY in r]
    check = BE.check(tmp_path / "escalation.jsonl", _want(qwen_wait=False))
    assert check["ok"], check["problems"]
    assert "qwen_batches" not in check["counts"]["baseline"]


def test_cope_drafts_are_one_batch_under_the_rule(tmp_path, monkeypatch):
    _on(monkeypatch)
    worker = timing.instrument_qwen_model(
        _cope_worker(0.3, steps=[*START, "navigate_to"])
    )
    timing.set_qwen_wait_log(tmp_path / "request_clock.jsonl")
    model = _cope(tmp_path, worker)
    drive(model, World(), 4, params=tool_defs(*AGENT_TOOLS))
    log = rows(tmp_path / "escalation.jsonl")
    assert log[0]["config"]["qwen_wait_batch"] == "max_F"
    batches = [r for r in log if CP.BATCH_KEY in r]
    steps = [r for r in log if CP.STEP_KEY in r]
    assert len(batches) == len(steps) >= 3
    for b in batches:
        samples = [
            r
            for r in log
            if r.get("reason") == CP.SAMPLE and r["request"] == b[CP.BATCH_KEY]
        ]
        assert b["wall_s"] == samples[0]["batch_latency_s"] >= 0.3
        assert b["F_s"] == [[i, F_DRAFT] for i in range(4)] and b["max_F_s"] == F_DRAFT
        assert b["excluded_s"] == pytest.approx(b["wall_s"] - F_DRAFT, abs=1e-3)
    clock = [
        json.loads(x)
        for x in (tmp_path / "request_clock.jsonl").read_text().splitlines()
    ]
    drafts = [r for r in clock if r["kind"] == "qwen" and r["suppressed"]]
    gates = [r for r in clock if r["kind"] == "qwen" and not r["suppressed"]]
    batch_records = [r for r in clock if r["kind"] == "qwen_batch"]
    # each draft ran suppressed (nothing excluded per draft); the batch excluded its own once; the gate per call
    assert len(drafts) == 4 * len(batches) and all(
        r["excluded_s"] == 0.0 for r in drafts
    )
    assert [r["request"] for r in batch_records] == [b[CP.BATCH_KEY] for b in batches]
    assert [r["excluded_s"] for r in batch_records] == [
        b["excluded_s"] for b in batches
    ]
    assert len(gates) == len(batches) and all(
        r["excluded_s"] == pytest.approx(max(0.0, r["latency_s"] - F_DRAFT), abs=1e-3)
        for r in gates
    )
    assert timing.qwen_wait_s() == pytest.approx(
        sum(b["excluded_s"] for b in batches) + sum(r["excluded_s"] for r in gates),
        abs=0.01,
    )
    check = BE.check(
        tmp_path / "escalation.jsonl", _want(qwen_wait=True), qwen_wait=COEF_T
    )
    assert check["ok"], check["problems"]
    assert check["counts"]["baseline"]["qwen_batches"] == len(batches)
    # Replayed against the rule: off, a wrong F, a tampered exclusion, a missing batch row.
    assert not BE.check(tmp_path / "escalation.jsonl", _want(qwen_wait=False))["ok"]
    assert not BE.check(
        tmp_path / "escalation.jsonl",
        _want(qwen_wait=True),
        qwen_wait=(0.0, 0.0, 0.0, 0.0),
    )["ok"]
    for edit in ("tamper", "drop"):
        edited = []
        for r in log:
            if CP.BATCH_KEY in r and r[CP.BATCH_KEY] == batches[1][CP.BATCH_KEY]:
                if edit == "drop":
                    continue
                r = {**r, "excluded_s": r["excluded_s"] + 0.5}
            edited.append(r)
        path = tmp_path / f"{edit}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in edited))
        assert not BE.check(path, _want(qwen_wait=True), qwen_wait=COEF_T)["ok"], edit


def test_a_batch_whose_drafts_beat_f_excludes_nothing_and_failed_drafts_drop_out(
    tmp_path, monkeypatch
):
    # F = 1 s per draft above a 0.05 s batch: nothing excluded; two failed drafts are not in max F.
    _on(monkeypatch, "1.0,0,0,0")
    worker = timing.instrument_qwen_model(
        _cope_worker(0.05, steps=[*START], fail=(1, 3))
    )
    model = _cope(tmp_path, worker)
    drive(model, World(), 2, params=tool_defs(*AGENT_TOOLS))
    batch = next(r for r in rows(tmp_path / "escalation.jsonl") if CP.BATCH_KEY in r)
    assert (batch["drafts"], batch["returned"]) == (4, 2)
    assert (
        [i for i, _ in batch["F_s"]] == [0, 2]
        and batch["max_F_s"] == 1.0
        and batch["excluded_s"] == 0.0
    )
    check = BE.check(
        tmp_path / "escalation.jsonl",
        _want(qwen_wait=True),
        qwen_wait=(1.0, 0.0, 0.0, 0.0),
    )
    assert check["ok"], check["problems"]


def test_a_batch_with_no_returned_draft_excludes_its_whole_wall(tmp_path, monkeypatch):
    _on(monkeypatch)
    worker = timing.instrument_qwen_model(
        _cope_worker(0.05, steps=[], fail=(0, 1, 2, 3))
    )
    model = _cope(tmp_path, worker)
    entries, latency = asyncio.run(
        spec_.send_samples(
            worker,
            [ModelRequest.user_text_prompt("go")],
            None,
            ModelRequestParameters(),
            4,
            10.0,
        )
    )
    model._exclude_batch(1, entries, latency)
    batch = next(r for r in rows(tmp_path / "escalation.jsonl") if CP.BATCH_KEY in r)
    assert (
        batch["returned"] == 0
        and batch["max_F_s"] == 0.0
        and batch["excluded_s"] == pytest.approx(latency, abs=1e-3)
    )


# -- hsp_lite's timed replan -------------------------------------------------------------------------------


class BudgetClock:
    """A stand-in for the running budget's ActiveClock (run_with_active_timeout registers the real one)."""

    def __init__(self) -> None:
        self.active, self.wall = 0.0, 0.0

    def active_s(self) -> float:
        return self.active

    def elapsed_s(self) -> float:
        return self.wall


def ret(name, payload, index):
    return ModelRequest(
        parts=[ToolReturnPart(name, [json.dumps(payload)], tool_call_id=f"c{index}")]
    )


READY = [
    ModelRequest.user_text_prompt("start"),
    ret("view_env_state", {"step": 0}, 1),
    ret("read_text_file", {"path": "memory/MEMORY.md"}, 2),
]


def _hsp_lite(tmp_path, worker_name="qwen3.8-27b"):
    worker = FunctionModel(
        lambda m, i: ModelResponse(parts=[ToolCallPart("move_to", {})]),
        model_name=worker_name,
    )
    senior = FunctionModel(
        lambda m, i: ModelResponse(parts=[ToolCallPart("segment", {})]),
        model_name="gpt-6-astra",
    )
    return E.EscalationModel(
        worker,
        senior,
        log_path=tmp_path / "escalation.jsonl",
        time_replan_s=900.0,
        checkin=10**9,
        errors=10**9,
        max_vetoes=0,
        max_share=1.0,
        stall="off",
    )


def ask(model, messages):
    return asyncio.run(model.request(messages, None, ModelRequestParameters()))


def test_the_replan_runs_on_the_budgets_active_clock_under_the_rule(
    tmp_path, monkeypatch
):
    _on(monkeypatch)
    timing.instrument_qwen_model(
        FunctionModel(lambda m, i: ModelResponse(parts=[]), model_name="qwen3.8-27b")
    )
    clock = BudgetClock()
    monkeypatch.setattr(timing._qwen, "clock", clock)
    model = _hsp_lite(tmp_path)
    assert ask(model, READY).parts[0].tool_name == "segment"  # the plan turn
    clock.active, clock.wall = (
        899.0,
        2400.0,
    )  # wall time far past 900 s: not due on the active clock
    assert ask(model, READY).parts[0].tool_name == "move_to"
    clock.active, clock.wall = 905.5, 2500.0
    assert ask(model, READY).parts[0].tool_name == "segment"
    clock.active, clock.wall = 1805.0, 4000.0  # next due at 905.5 + 900 = 1805.5
    assert ask(model, READY).parts[0].tool_name == "move_to"
    clock.active, clock.wall = 1806.0, 4100.0
    assert ask(model, READY).parts[0].tool_name == "segment"
    log = rows(tmp_path / "escalation.jsonl")
    assert log[0]["config"]["time_replan_clock"] == "active_new"
    seen = [r["seen"] for r in log if r.get("reason") == "time_replan"]
    assert seen == [
        {
            "elapsed_s": 905.5,
            "due_s": 900.0,
            "interval_s": 900.0,
            "clock": "active_new",
            "wall_s": 2500.0,
        },
        {
            "elapsed_s": 1806.0,
            "due_s": 1805.5,
            "interval_s": 900.0,
            "clock": "active_new",
            "wall_s": 4100.0,
        },
    ]
    cfg = {
        "worker": {"model": "openai-chat:qwen3.8-27b"},
        "senior": {"model": "openai:gpt-6-astra", "max_share": 0.34},
        "episode": {"env": {"RPENT_QWEN_WAIT": "1", "RPENT_QWEN_WAIT_F": COEF}},
    }
    lite = {"max_share": 1.0, "max_vetoes": 0, "stall": "off", "time_replan_s": 900.0}
    want = HE.expected_routing(
        cfg, HE.Rule(plan=True, checkin=10**9, errors=10**9), lite=lite
    )
    assert want["time_replan_clock"] == "active_new"
    check = HE.check_escalation(tmp_path / "escalation.jsonl", want)
    assert check["ok"], check["problems"]
    # The old rule's expectation (no clock) and tampered rows are caught.
    off = HE.expected_routing(
        {**cfg, "episode": {"env": {}}},
        HE.Rule(plan=True, checkin=10**9, errors=10**9),
        lite=lite,
    )
    assert (
        "time_replan_clock" not in off
        and not HE.check_escalation(tmp_path / "escalation.jsonl", off)["ok"]
    )
    for edit in ({"clock": None}, {"wall_s": 100.0}):
        edited = []
        for r in log:
            if r.get("reason") == "time_replan" and r["seen"]["due_s"] == 900.0:
                r = {
                    **r,
                    "seen": {
                        k: v for k, v in {**r["seen"], **edit}.items() if v is not None
                    },
                }
            edited.append(r)
        path = tmp_path / "edited.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in edited))
        assert not HE.check_escalation(path, want)["ok"], edit


def test_without_a_running_budget_nothing_is_due_and_off_keeps_the_wall_clock(
    tmp_path, monkeypatch
):
    _on(monkeypatch)
    timing.instrument_qwen_model(
        FunctionModel(lambda m, i: ModelResponse(parts=[]), model_name="qwen3.8-27b")
    )
    model = _hsp_lite(tmp_path)
    model.planned = True
    model.next_time_replan = 0.0  # overdue, but no budget clock is registered
    assert ask(model, READY).parts[0].tool_name == "move_to"
    timing.reset_qwen_wait()
    off = _hsp_lite(tmp_path / "off")
    assert (
        off.replan_clock is None and off._started > 0
    )  # the wall clock (time.monotonic())
    assert (
        "time_replan_clock"
        not in rows(tmp_path / "off" / "escalation.jsonl")[0]["config"]
    )
