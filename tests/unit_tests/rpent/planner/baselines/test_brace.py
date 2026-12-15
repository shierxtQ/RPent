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

"""BRACE without E-RECAP on the RoboCasa worker/senior pair: the controller, a scripted episode, the evidence.

The controller cases follow the repository's ``docs/CONTROLLER.md`` (mode
priority, budgets, state update). The episode runs through the real wrapper
with scripted models; its log is replayed by the evidence check, which
recomputes every controller decision.
"""

from __future__ import annotations

import json
import math
import time

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)

from robots.robocasa import baselines as lb
from rpent.planner import brace
from rpent.planner.baselines import PLANNER_LABEL, baseline_model
from rpent.planner.brace import (
    BraceController,
    BraceHyperparams,
    BraceModel,
    BraceParams,
    BraceState,
    StructuredOutput,
)
from scripts.ecc_robocasa import baseline_evidence as BE
from tests.unit_tests.rpent.planner.baselines.world import (
    AGENT_TOOLS,
    PLAN_JSON,
    START,
    TASK,
    Scripted,
    World,
    drive,
    note_of,
    rows,
    tool_defs,
)

# -- the controller (docs/CONTROLLER.md) -------------------------------------------------------


def _step(hp, state, *, trigger=None, telemetry=None, budget=450):
    return BraceController(hp).step(
        state=state,
        trigger=trigger or {"periodic": True},
        telemetry=telemetry or {},
        remaining_budget=budget,
    )


def test_mode_priority_and_budgets():
    hp = BraceHyperparams(
        slo_ms=250,
        cooldown_steps=3,
        min_commit_window=2,
        partial_budget_ratio=0.6,
        deadlock_window=3,
    )
    d, s = _step(hp, BraceState())
    assert (d.mode, d.reason, d.token_budget, d.time_budget_ms) == (
        "partial_replan",
        "default",
        270,
        238,
    )
    assert s.commit_timer == 2
    d, s = _step(hp, s)
    assert (d.mode, d.reason, d.token_budget, d.time_budget_ms) == (
        "reuse_subplan",
        "commit_window",
        0,
        0,
    )
    d, _ = _step(hp, BraceState(), trigger={"deadlock": True})
    assert (d.mode, d.token_budget) == ("full_replan", 450)
    d, s = _step(hp, BraceState(), telemetry={"churn": True})
    assert (d.mode, d.reason, d.rollback_flag) == ("defer_replan", "churn", True)
    assert s.cooldown_timer == 3 and s.consecutive_defers == 1
    d, _ = _step(hp, s)
    assert (d.mode, d.reason) == ("defer_replan", "cooldown")
    d, _ = _step(hp, BraceState(), telemetry={"lat_total_ms": 300.0})
    assert (d.mode, d.reason, d.hazard_slo) == ("partial_replan", "slo", True)
    # No progress for deadlock_window decisions: a full replan.
    state = BraceState()
    for _ in range(3):
        d, state = _step(hp, state, telemetry={"progress": 0.0})
    assert (d.mode, d.reason, d.hazard_deadlock) == ("full_replan", "deadlock", True)


def test_the_defer_guard_forces_a_replan():
    hp = BraceHyperparams(slo_ms=0, max_consecutive_defers=2)
    state = BraceState(consecutive_defers=2)
    d, _ = _step(hp, state, telemetry={"churn": True})
    assert (d.mode, d.reason) == ("partial_replan", "churn+defer_guard")


def test_structured_output_parsing():
    out = StructuredOutput.parse("Here:\n" + PLAN_JSON)
    assert out.plan_patches == [
        "navigate to the counter",
        "rldx_skill the whole task",
    ]
    out = StructuredOutput.parse(
        "Observations: cucumber on the counter\nConflicts: none\nPlan patches: grasp it\n"
    )
    assert out.observations == ["cucumber on the counter"] and out.plan_patches == [
        "grasp it"
    ]
    assert StructuredOutput.parse("just text").observations == ["just text"]


# -- the runner ----------------------------------------------------------------------------------


def _model(tmp_path, worker, senior, params=None):
    return BraceModel(
        worker.model,
        senior.model,
        templates=lb.BRACE_TEMPLATES,
        scorer=lb.progress_scorer(TASK),
        params=params,
        log_path=tmp_path / "escalation.jsonl",
        task=TASK,
        observe=lb.observe,
        act_tools=lb.ACT_TOOLS,
    )


def _expected(params=None):
    want = BE.expected_for("brace", worker="qwen", senior="gpt6", task=TASK)
    if params is not None:
        want["params"] = params.config()
    return want


def _marks(tmp_path, kind):
    return [r for r in rows(tmp_path / "escalation.jsonl") if r.get("brace") == kind]


def _slow_senior(seconds):
    def reply(messages):
        time.sleep(seconds)
        return ModelResponse(parts=[TextPart(PLAN_JSON)])

    return reply


def test_periodic_triggers_churn_failure_and_giveup(tmp_path):
    """SLO 250 ms against a 0.3 s planner: every planner call violates it, so the next
    periodic trigger is deferred (churn), the one after replans again."""
    senior = Scripted([], name="gpt6", default=_slow_senior(0.3))
    worker = Scripted(
        [*START]
        + ["move_to"] * 24
        + [
            ("finish", {"status": "stuck", "summary": "no"}),
            "move_to",
            ("finish", {"status": "stuck", "summary": "no"}),
        ],
        name="qwen",
        default="move_to",
    )
    _, responses = drive(
        _model(tmp_path, worker, senior), World(), 41, params=tool_defs(*AGENT_TOOLS)
    )
    decisions = _marks(tmp_path, "decision")
    shown = [
        (d["t"], d["trigger_type"], d["decision"]["mode"], d["decision"]["reason"])
        for d in decisions
    ]
    assert shown[:3] == [
        (0, "periodic", "partial_replan", "default"),
        (10, "periodic", "defer_replan", "churn"),
        (20, "periodic", "partial_replan", "default"),
    ]
    assert shown[3][1:] == (
        "failure",
        "defer_replan",
        "churn",
    )  # the give-up, right after a slow call
    senior_rows = [
        r for r in rows(tmp_path / "escalation.jsonl") if r.get("role") == "senior"
    ]
    assert [r["reason"] for r in senior_rows] == ["brace_partial", "brace_partial"]
    assert all(r["latency_s"] >= 0.3 for r in senior_rows)
    # The planner's update is in the worker's request right after it, and in the shared history.
    assert "[BRACE plan update 1 (mode partial_replan, trigger periodic)]" in note_of(
        worker.seen[2]
    )
    assert any(
        "[BRACE plan update" in p.content
        for p in responses[2].parts
        if isinstance(p, TextPart)
    )
    # The planner prompt is added to the shared conversation, which holds the scene's images;
    # the planner may call only the corpus file tools.
    first_prompt = note_of(senior.seen[0])
    assert "[A] TASK" in first_prompt and "Pick the cucumber" in first_prompt
    assert '"obj_inside_cab":false' in first_prompt and first_prompt.startswith(
        "[harness]"
    )
    assert "robot0_base_pos=[0.85,-0.93,0.7]" in first_prompt
    assert any(
        isinstance(x, BinaryContent)
        for m in senior.seen[0]
        if isinstance(m, ModelRequest)
        for part in m.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, list)
        for x in part.content
    )
    assert senior.tools[0] == ["read_text_file", "list_dir"]
    assert _marks(tmp_path, "giveup_passed")
    assert [
        p.tool_name for p in responses[-1].parts if isinstance(p, ToolCallPart)
    ] == ["finish"]
    check = BE.check(tmp_path / "escalation.jsonl", _expected())
    assert check["ok"], check["problems"]
    counts = check["counts"]["baseline"]
    assert counts["planner_calls"] == 2 and counts["slo_violations"] == 2
    assert counts["by_mode"] == {"partial_replan": 2, "defer_replan": 2}


def test_failure_trigger_after_repeated_action_errors(tmp_path):
    senior = Scripted([], name="gpt6", default=f"text:{PLAN_JSON}")
    worker = Scripted([*START], name="qwen", default="move_to")
    drive(_model(tmp_path, worker, senior), World(error_at=(3, 4)), 10)
    decisions = _marks(tmp_path, "decision")
    assert [(d["t"], d["trigger_type"]) for d in decisions] == [
        (0, "periodic"),
        (4, "failure"),
    ]
    assert decisions[1]["decision"]["mode"] == "partial_replan"
    check = BE.check(tmp_path / "escalation.jsonl", _expected())
    assert check["ok"], check["problems"]


def test_tampered_decisions_are_mismatches(tmp_path):
    senior = Scripted([], name="gpt6", default=_slow_senior(0.3))
    worker = Scripted([*START], name="qwen", default="move_to")
    drive(_model(tmp_path, worker, senior), World(), 24)
    genuine = rows(tmp_path / "escalation.jsonl")

    def problems(edited):
        path = tmp_path / "edited.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in edited))
        result = BE.check(path, _expected())
        assert not result["ok"]
        return " ".join(result["problems"])

    def edit_decision(index, change):
        out, seen = [], 0
        for r in genuine:
            if r.get("brace") == "decision":
                if seen == index:
                    r = change(json.loads(json.dumps(r)))
                seen += 1
            out.append(r)
        return out

    def flip(r):
        r["decision"]["mode"] = "partial_replan"
        r["decision"]["reason"] = "default"
        r["planner_called"] = True
        return r

    assert "differs from the controller" in problems(edit_decision(1, flip))

    def fake_latency(r):
        r["telemetry"]["lat_total_ms"] = 10.0
        r["telemetry"]["churn"] = False
        return r

    assert "lat_total_ms" in problems(edit_decision(1, fake_latency))
    no_periodic = [
        r for r in genuine if not (r.get("brace") == "decision" and r.get("t") == 10)
    ]
    assert "no periodic trigger at t=[10]" in problems(no_periodic)
    extra_call = genuine + [
        {
            "request": 30,
            "role": "senior",
            "reason": "brace_full",
            "model": "gpt6",
            "latency_s": 1.0,
        }
    ]
    assert "without a planner decision" in problems(extra_call)


def test_params_and_templates_are_frozen():
    config = BE.method_config("brace")
    assert config["params"] == BraceParams().config()
    assert config["params"]["hparams"] == {
        "slo_ms": 250,
        "recovery_horizon": 5,
        "progress_epsilon": 0.02,
        "deadlock_window": 10,
        "cooldown_steps": 0,
        "min_commit_window": 0,
        "churn_threshold": 0.35,
        "churn_ema_alpha": 0.2,
        "slo_guard_ratio": 0.95,
        "partial_budget_ratio": 1.0,
        "max_consecutive_defers": 0,
    }
    assert config["prompts_sha256"] == brace.templates_sha256(lb.BRACE_TEMPLATES)


@pytest.mark.parametrize("interval", [10])
def test_the_periodic_schedule_counts_executor_steps(interval):
    assert [
        t
        for t in range(31)
        if brace.periodic_trigger(t=t, interval_steps=interval, last_replan_step=-1)
    ] == [
        0,
        10,
        20,
        30,
    ]


def test_a_replanning_call_may_read_files_first(tmp_path):
    """The planner's reads go to the agent at the same controller step; their results
    (here an error) are not the executor's, and the call's latency is the sum of its requests'."""
    senior = Scripted(
        [("read_text_file", {"path": "global/missing.md"}), f"text:{PLAN_JSON}"],
        name="gpt6",
        default=f"text:{PLAN_JSON}",
    )
    worker = Scripted([*START], name="qwen", default="move_to")
    model = _model(tmp_path, worker, senior)
    _, responses = drive(
        model, World(error_at=(1,)), 15, params=tool_defs(*AGENT_TOOLS)
    )
    assert responses[2].parts[0] == TextPart(PLANNER_LABEL)
    assert [p.tool_name for p in responses[2].parts[1:]] == ["read_text_file"]
    assert any(
        "[BRACE plan update 1" in p.content
        for p in responses[3].parts
        if isinstance(p, TextPart)
    )
    decisions = _marks(tmp_path, "decision")
    # Act 1 failed at t=0; had the planner's failed read counted, t=1 would be a failure trigger.
    assert [(d["t"], d["trigger_type"]) for d in decisions] == [
        (0, "periodic"),
        (10, "periodic"),
    ]
    sen = [r for r in rows(tmp_path / "escalation.jsonl") if r.get("role") == "senior"]
    assert [(r["reason"], r["planner_round"], r["reads"]) for r in sen[:2]] == [
        ("brace_partial", 0, 1),
        ("brace_partial", 1, 0),
    ]
    assert math.isclose(
        decisions[1]["telemetry"]["lat_total_ms"],
        (sen[0]["latency_s"] + sen[1]["latency_s"]) * 1000.0,
        abs_tol=1e-9,
    )
    assert _marks(tmp_path, "plan")[0]["requests"] == 2
    assert (
        model.worker_steps == model.requests - 1
    )  # the read round is no executor step
    check = BE.check(tmp_path / "escalation.jsonl", _expected())
    assert check["ok"], check["problems"]
    assert check["counts"]["baseline"]["read_rounds"] == 1


def test_the_slo_comes_from_the_environment(tmp_path, monkeypatch):
    senior = Scripted([], name="gpt-6-astra", default=f"text:{PLAN_JSON}")
    worker = Scripted([*START], name="qwen3.6-27b", default="move_to")

    def build(path):
        return baseline_model(
            "brace",
            worker.model,
            senior.model,
            worker_settings={},
            senior_settings={},
            log_path=path,
            task=TASK,
        )

    monkeypatch.setenv("RPENT_BRACE_SLO_MS", "18500")
    model = build(tmp_path / "escalation.jsonl")
    assert model.p.slo_ms == 18500 and model.controller.hparams.slo_ms == 18500
    drive(model, World(), 8)
    want = BE.expected_for(
        "brace", worker="qwen3.6-27b", senior="gpt-6-astra", task=TASK, slo_ms=18500
    )
    assert BE.check(tmp_path / "escalation.jsonl", want)["ok"]
    default = BE.expected_for(
        "brace", worker="qwen3.6-27b", senior="gpt-6-astra", task=TASK
    )
    assert not BE.check(tmp_path / "escalation.jsonl", default)["ok"]
    for bad in ("0", "-5", "12.5", "fast", "3600001"):
        monkeypatch.setenv("RPENT_BRACE_SLO_MS", bad)
        with pytest.raises(ValueError, match="RPENT_BRACE_SLO_MS"):
            build(tmp_path / f"bad_{bad}.jsonl")
    with pytest.raises(ValueError, match="BRACE arms only"):
        BE.method_config("hsp_plan", slo_ms=100)


def test_a_death_on_a_model_call_still_replays(tmp_path):
    def boom(messages):
        raise ModelHTTPError(status_code=502, model_name="qwen", body="bad gateway")

    senior = Scripted([], name="gpt6", default=f"text:{PLAN_JSON}")
    worker = Scripted([*START, "move_to", "move_to", boom], name="qwen")
    with pytest.raises(ModelHTTPError):
        drive(_model(tmp_path, worker, senior), World(), 9)
    check = BE.check(tmp_path / "escalation.jsonl", _expected())
    assert check["ok"], check["problems"]
    assert check["counts"]["baseline"]["died"] is True
    assert check["counts"]["worker_errors"] == 1


def test_only_action_failures_raise_the_failure_trigger(tmp_path):
    """File and perception errors between two failed actions neither count nor reset."""
    senior = Scripted([], name="gpt6", default=f"text:{PLAN_JSON}")
    worker = Scripted(
        [
            *START,
            "move_to",
            ("read_text_file", {"path": "global/missing.md"}),
            ("back_project_batch", {"pixels": [[1, 2]], "note": "missing"}),
            "move_to",
            ("back_project_batch", {"pixels": [[1, 2]], "note": "missing"}),
            ("read_text_file", {"path": "global/missing.md"}),
        ],
        name="qwen",
        default="move_to",
    )
    drive(_model(tmp_path, worker, senior), World(error_at=(1, 2)), 10)
    decisions = _marks(tmp_path, "decision")
    # The two failed move_to calls (acts 1 and 2, at t=0 and t=3) trigger at t=4;
    # the four query errors alone would have triggered at t=2 and t=6.
    assert [(d["t"], d["trigger_type"]) for d in decisions] == [
        (0, "periodic"),
        (4, "failure"),
    ]
    check = BE.check(tmp_path / "escalation.jsonl", _expected())
    assert check["ok"], check["problems"]


def test_a_planner_call_cut_by_the_planner_timeout_replays(tmp_path):
    """The planner timeout cancels the run during a GPT-6 call: the wrapper logs it, the replay ends there."""
    import asyncio

    def cancelled(messages):
        raise asyncio.CancelledError

    senior = Scripted(
        [f"text:{PLAN_JSON}", cancelled], name="gpt6", default=f"text:{PLAN_JSON}"
    )
    worker = Scripted([*START], name="qwen", default="move_to")
    with pytest.raises(asyncio.CancelledError):
        drive(_model(tmp_path, worker, senior, BraceParams(slo_ms=10**6)), World(), 30)
    last = rows(tmp_path / "escalation.jsonl")[-1]
    assert (
        last["role"] == "senior" and last["cancelled"] is True and "error" not in last
    )
    want = _expected(BraceParams(slo_ms=10**6))
    check = BE.check(tmp_path / "escalation.jsonl", want)
    assert check["ok"], check["problems"]
    assert check["counts"]["baseline"]["cancelled"] is True
    # Without the cancelled row the log just stops after the decision: a mismatch,
    # unless the runner saw the planner time out.
    cut = [r for r in rows(tmp_path / "escalation.jsonl") if not r.get("cancelled")]
    path = tmp_path / "cut.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in cut))
    assert not BE.check(path, want)["ok"]
    assert BE.check(path, want, timed_out=True)["ok"]


def test_task_progress_feeds_the_controller(tmp_path):
    """RoboCasa reports task progress: a raised required predicate is progress, so the
    controller's no-progress count restarts (BRACE's deadlock hazard reads it)."""
    senior = Scripted([], name="gpt6", default=f"text:{PLAN_JSON}")
    worker = Scripted([*START], name="qwen", default="move_to")
    drive(
        _model(tmp_path, worker, senior, BraceParams(slo_ms=10**6)),
        World(progress_at={12: {"obj_inside_cab": True}}),
        26,
    )
    decisions = _marks(tmp_path, "decision")
    progress = [d["telemetry"]["progress"] for d in decisions]
    assert progress[:3] == [0.0, 0.0, 1.0], progress
    assert [d["state_after"]["no_progress_steps"] for d in decisions[:3]] == [1, 2, 0]
    check = BE.check(
        tmp_path / "escalation.jsonl", _expected(BraceParams(slo_ms=10**6))
    )
    assert check["ok"], check["problems"]


def test_the_robocasa_scorer_counts_required_predicates():
    obs = lb.observe(
        {
            "step": 3,
            "state": {},
            "task_progress": {"obj_inside_cab": True},
            "success": True,
        }
    )
    assert lb.progress_scorer(TASK)(obs) == 2.0
    assert (
        lb.progress_scorer(TASK)(
            lb.observe({"step": 3, "state": {}, "task_progress": {}, "success": False})
        )
        == 0.0
    )
