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

"""The VLA-takeover arm of the final test: arm keys, launch, evidence replay, end to end.

Genuine logs come from RPent's real escalation wrapper (a false mismatch would stop
a paid run); tampered logs and a switch that is off where the arm needs it on (or
the other way round) must be mismatches. No model request, simulator or GPU.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import random
from pathlib import Path

import pytest

from scripts.ecc_robocasa import final_test as FT
from scripts.ecc_robocasa import hybrid_episode as HE
from tests.unit_tests.ecc_robocasa.test_final_test_runner import ARMS, FinalEnv
from tests.unit_tests.ecc_robocasa.test_gpt6_launcher import (  # noqa: F401
    _knobs,
    launch,
)

pytest.importorskip("pydantic_ai")

TAKEOVER_ARM = {
    "planner": "hybrid",
    "memory": "s1",
    "rule": "s2",
    "corrections": "none",
    "vla_takeover": True,
}
VLA_ENV = (
    "RPENT_ESCALATION_VLA_TAKEOVER",
    "RPENT_ESCALATION_VLA_TAKEOVER_TMAX",
    "RPENT_ESCALATION_VLA_TAKEOVER_MAX",
    "RPENT_ESCALATION_VLA_TAKEOVER_TASK",
    "RPENT_ESCALATION_VLA_TAKEOVER_TRIGGER",
)
#: What the random trigger adds.
RANDOM_ENV = ("RPENT_ESCALATION_VLA_TAKEOVER_P", "RPENT_ESCALATION_VLA_TAKEOVER_KEY")
RANDOM_KNOBS = {
    "tmax": 8,
    "max": 2,
    "trigger": "random",
    "p": 0.05,
    "key": "r__CloseFridge_s1_r1",
}


# -- the arm -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arm",
    [
        TAKEOVER_ARM,
        {**TAKEOVER_ARM, "vla_takeover_tmax": 3, "vla_takeover_max": 1},
        {**TAKEOVER_ARM, "vla_takeover": False},
        {**TAKEOVER_ARM, "vla_takeover_trigger": "vla_fail"},
        {**TAKEOVER_ARM, "vla_takeover_trigger": "random", "vla_takeover_p": 0.05},
        {**TAKEOVER_ARM, "vla_takeover_trigger": "random", "vla_takeover_p": 1},
        {
            "planner": "hybrid",
            "memory": "s1",
            "rule": "fixed",
            "plan": True,
            "checkin": 6,
            "errors": 2,
            "vla_takeover": True,
        },
    ],
)
def test_valid_takeover_arms(arm):
    FT.validate_arm("arm_1", arm)


@pytest.mark.parametrize(
    "arm, message",
    [
        ({**TAKEOVER_ARM, "vla_takeover": "yes"}, "true or false"),
        ({"planner": "qwen", "memory": "cloud", "vla_takeover": True}, "hybrid arm"),
        ({"planner": "gpt6", "memory": "cloud", "vla_takeover": True}, "hybrid arm"),
        ({**TAKEOVER_ARM, "vla_takeover": False, "vla_takeover_tmax": 8}, "only"),
        ({**TAKEOVER_ARM, "vla_takeover_tmax": 0}, "positive integer"),
        ({**TAKEOVER_ARM, "vla_takeover_max": True}, "positive integer"),
        (
            {**TAKEOVER_ARM, "vla_takeover_trigger": "often"},
            "vla_takeover_trigger must be",
        ),
        ({**TAKEOVER_ARM, "vla_takeover_trigger": "random"}, "vla_takeover_p in"),
        (
            {**TAKEOVER_ARM, "vla_takeover_trigger": "random", "vla_takeover_p": 0},
            "vla_takeover_p in",
        ),
        (
            {**TAKEOVER_ARM, "vla_takeover_trigger": "random", "vla_takeover_p": 1.5},
            "vla_takeover_p in",
        ),
        ({**TAKEOVER_ARM, "vla_takeover_p": 0.1}, "random trigger only"),
        (
            {**TAKEOVER_ARM, "vla_takeover": False, "vla_takeover_trigger": "random"},
            "only",
        ),
    ],
)
def test_invalid_takeover_arms(arm, message):
    with pytest.raises(ValueError, match=message):
        FT.validate_arm("arm_1", arm)


# -- the launcher ----------------------------------------------------------------------------


def test_launcher_exports_the_switch_for_the_takeover_arm_only(launch):  # noqa: F811
    takeover = _knobs("hybrid", vla_takeover={"tmax": 8, "max": 4})
    proc, on = launch(takeover)
    assert proc.returncode == 0, proc.stderr
    assert "vla_takeover=tmax8,max4" in proc.stdout
    assert {k: on["env"].get(k) for k in VLA_ENV} == dict(
        zip(VLA_ENV, ("1", "8", "4", "CloseFridge", "vla_fail"), strict=True)
    )
    assert not [k for k in RANDOM_ENV if k in on["env"]]
    proc, off = launch(_knobs("hybrid"))
    assert proc.returncode == 0, proc.stderr
    differing = {
        k
        for k in set(on["env"]) | set(off["env"])
        if on["env"].get(k) != off["env"].get(k)
    }
    assert differing == set(VLA_ENV)
    assert on["argv"] == off["argv"]
    # A switch inherited from the parent environment never reaches another arm's cell.
    proc, inherited = launch(
        _knobs("hybrid"), overrides=dict.fromkeys(VLA_ENV + RANDOM_ENV, "1")
    )
    assert proc.returncode == 0, proc.stderr
    assert not [k for k in VLA_ENV + RANDOM_ENV if k in inherited["env"]]
    assert "vla_takeover" not in proc.stdout


def test_launcher_exports_the_random_trigger(launch):  # noqa: F811
    proc, on = launch(_knobs("hybrid", vla_takeover=RANDOM_KNOBS))
    assert proc.returncode == 0, proc.stderr
    assert "vla_takeover=tmax8,max2,random,p0.05" in proc.stdout
    assert {k: on["env"].get(k) for k in VLA_ENV + RANDOM_ENV} == dict(
        zip(
            VLA_ENV + RANDOM_ENV,
            ("1", "8", "2", "CloseFridge", "random", "0.05", "r__CloseFridge_s1_r1"),
            strict=True,
        )
    )
    for overrides, fragment in (
        ({"ECC_RC_VLA_TAKEOVER_P": "0"}, "must be a decimal in (0, 1]"),
        ({"ECC_RC_VLA_TAKEOVER_P": "1e-05"}, "must be a decimal in (0, 1]"),
        ({"ECC_RC_VLA_TAKEOVER_KEY": ""}, "must be a job id"),
        ({"ECC_RC_VLA_TAKEOVER_KEY": "a/b"}, "must be a job id"),
        ({"ECC_RC_VLA_TAKEOVER_TRIGGER": "often"}, "must be vla_fail or random"),
        ({"ECC_RC_VLA_TAKEOVER_TRIGGER": "vla_fail"}, "need the random trigger"),
    ):
        proc, _ = launch(
            _knobs("hybrid", vla_takeover=RANDOM_KNOBS), overrides=overrides
        )
        assert proc.returncode == 2 and fragment in proc.stderr, (
            overrides,
            proc.stderr,
        )


def test_launcher_refuses_a_bad_takeover_launch(launch):  # noqa: F811
    takeover = _knobs("hybrid", vla_takeover={"tmax": 8, "max": 4})
    for overrides, fragment in (
        ({"ECC_RC_VLA_TAKEOVER": "yes"}, "ECC_RC_VLA_TAKEOVER must be 0 or 1"),
        ({"ECC_RC_VLA_TAKEOVER_TMAX": "0"}, "ECC_RC_VLA_TAKEOVER_TMAX must be"),
        ({"ECC_RC_VLA_TAKEOVER_MAX": ""}, "ECC_RC_VLA_TAKEOVER_MAX must be"),
        ({"ECC_RC_ESCALATION": "0"}, "needs the senior"),
    ):
        proc, _ = launch(takeover, overrides=overrides)
        assert proc.returncode == 2 and fragment in proc.stderr, (
            overrides,
            proc.stderr,
        )


@pytest.mark.skipif(
    not os.environ.get("ECC_RC_PRE_TAKEOVER_HYBRID_CELL"),
    reason="needs the launcher before the VLA takeover (ECC_RC_PRE_TAKEOVER_HYBRID_CELL)",
)
def test_launches_without_the_takeover_are_unchanged(launch, tmp_path):  # noqa: F811
    old = Path(os.environ["ECC_RC_PRE_TAKEOVER_HYBRID_CELL"])
    assert "ECC_RC_VLA_TAKEOVER" not in old.read_text()
    corrections = tmp_path / "corrections_used.md"
    corrections.write_text("- [s1_a1.1] (candidate; trigger: checkin) fix: c\n")
    cases = [
        {"knobs": _knobs("hybrid")},
        {"knobs": _knobs("hybrid", plan=False, checkin=12, errors=4)},
        {"knobs": _knobs("qwen")},
        {"knobs": _knobs("gpt6")},
        {"knobs": None, "stage_rule": HE.Rule(plan=True, checkin=6, errors=2)},
        {
            "knobs": None,
            "stage_rule": HE.Rule(plan=True, checkin=5, errors=2),
            "corrections": corrections,
        },
    ]
    for case in cases:
        knobs = case.pop("knobs")
        new_proc, new = launch(knobs, **case)
        old_proc, before = launch(knobs, script=old, **case)
        assert new_proc.returncode == old_proc.returncode == 0, (
            new_proc.stderr,
            old_proc.stderr,
        )
        assert new_proc.stdout == old_proc.stdout
        assert new == before


# -- the evidence check ----------------------------------------------------------------------


def _expected(plan, checkin, errors, *, takeover=None, max_share=0.34):
    cfg = {
        "senior": {"max_share": max_share, "model": "openai:gpt-6-astra"},
        "worker": {"model": "openai-chat:qwen3.6-27b"},
    }
    return HE.expected_routing(
        cfg, HE.Rule(plan, checkin, errors), vla_takeover=takeover
    )


def _drive(out: Path, rng: random.Random, *, plan, checkin, errors, takeover, requests):
    """A random RoboCasa-like episode through the real wrapper; returns the log path."""
    from pydantic_ai.messages import (
        ModelRequest,
        ModelResponse,
        TextPart,
        ToolCallPart,
        ToolReturnPart,
    )
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.models.function import FunctionModel

    from robots.robocasa import progress
    from rpent.planner.escalation import EscalationModel, VlaTakeover

    task = "KettleBoiling"
    keys = [key for key, _ in progress.REQ[task]]

    def worker(messages, info):
        if rng.random() < 0.06:
            return ModelResponse(
                parts=[ToolCallPart("finish", {"status": "failure", "summary": "x"})]
            )
        tool = rng.choice(
            ["rldx_skill", "rldx_skill", "rldx_arm", "move_to", "view_env_state"]
            + ["read_text_file"] * 2
        )
        return ModelResponse(parts=[ToolCallPart(tool, {})])

    def senior(messages, info):
        draw = rng.random()
        if draw < 0.08:
            return ModelResponse(parts=[TextPart("Approach from the left.")])
        if draw < 0.11:
            return ModelResponse(
                parts=[ToolCallPart("finish", {"status": "stuck", "summary": "y"})]
            )
        tool = rng.choice(["rldx_skill", "move_to", "view_env_state"])
        return ModelResponse(parts=[ToolCallPart(tool, {})])

    model = EscalationModel(
        FunctionModel(worker, model_name="qwen3.6-27b"),
        FunctionModel(senior, model_name="gpt-6-astra"),
        checkin=checkin,
        max_share=0.34,
        plan=plan,
        errors=errors,
        log_path=out / "escalation.jsonl",
        senior_max_images=40,
        vla_takeover=VlaTakeover(
            progress_event=functools.partial(progress.progress_event, task),
            tmax=takeover["tmax"],
            max_takeovers=takeover["max"],
            task=task,
            predicates=len(keys),
            grasp_event=functools.partial(progress.grasp_event, task),
            trigger=takeover.get("trigger", "vla_fail"),
            p=takeover.get("p", 0.0),
            key=takeover.get("key", ""),
        )
        if takeover
        else None,
    )
    state = dict.fromkeys(keys, False)
    steps = [dict(state)]
    history = [ModelRequest.user_text_prompt("Do the task.")]
    for i in range(requests):
        response = asyncio.run(model.request(history, None, ModelRequestParameters()))
        calls = [p for p in response.parts if isinstance(p, ToolCallPart)]
        if not calls or calls[0].tool_name == "finish":
            break
        call = ToolCallPart(calls[0].tool_name, {}, tool_call_id=f"c{i}")
        history.append(ModelResponse(parts=[call]))
        if call.tool_name in ("rldx_skill", "rldx_arm", "move_to"):
            if rng.random() < 0.1:
                payload = {"error": "bad arguments"}
            else:
                if rng.random() < 0.15:
                    state[rng.choice(keys)] = rng.random() < 0.8
                steps.append(dict(state))
                grasped = rng.random() < 0.3
                payload = {
                    "step": len(steps) - 1,
                    "task_progress": dict(state),
                    "state": {
                        "robot0_gripper_qpos": [0.02, 0.02] if grasped else [0, 0]
                    },
                    "log": {
                        "command": {"action": call.tool_name},
                        "result": {
                            "ok": True,
                            "grasped": grasped,
                            "grasp_obj": rng.choice(["kettle", "pot", "distr_cup"])
                            if grasped
                            else None,
                        },
                    },
                }
        elif call.tool_name == "view_env_state":
            payload = {"step": len(steps) - 1, "task_progress": steps[-1]}
        else:
            payload = {"content": "memory"}
        history.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        call.tool_name, [json.dumps(payload)], tool_call_id=f"c{i}"
                    )
                ]
            )
        )
    return out / "escalation.jsonl"


@pytest.mark.parametrize("trigger", ["vla_fail", "random"])
def test_genuine_takeover_logs_never_mismatch(tmp_path, trigger):
    rng = random.Random(20261109)
    fired = 0
    for i in range(80):
        plan, checkin, errors = (
            rng.choice(HE.LEADER_LADDER).plan,
            rng.choice([6, 12]),
            2,
        )
        takeover = {
            "tmax": rng.choice([1, 3, 8]),
            "max": rng.choice([1, 4]),
            "task": "KettleBoiling",
            "trigger": trigger,
        }
        if trigger == "random":
            takeover.update(
                p=rng.choice([0.05, 0.2, 0.6]), key=f"s2_rules_random__T_s{i}_r1"
            )
        out = tmp_path / f"e{i}"
        out.mkdir()
        log = _drive(
            out,
            rng,
            plan=plan,
            checkin=checkin,
            errors=errors,
            takeover=takeover,
            requests=rng.randint(5, 70),
        )
        check = HE.check_escalation(
            log, _expected(plan, checkin, errors, takeover=takeover)
        )
        assert check["ok"], (i, check["problems"])
        counts = check["counts"]["vla_takeover"]
        assert counts["takeovers"] <= takeover["max"]
        reason = "random_takeover" if trigger == "random" else "vla_takeover"
        assert counts["turns"] == check["counts"]["senior_by_reason"][reason]
        assert counts["trigger"] == trigger
        if trigger == "random":
            draws = check["evidence"]["random_draws"]
            assert draws["below_p"] == counts["takeovers"] <= draws["eligible"]
        fired += counts["takeovers"]
    assert fired >= 40  # the scripted episodes do take over


def _takeover_log(tmp_path, name="t", **kwargs):
    out = tmp_path / name
    out.mkdir()
    settings = {"plan": False, "checkin": 12, "errors": 2, "requests": 40}
    settings.update(kwargs)
    takeover = settings.pop("takeover", {"tmax": 3, "max": 2, "task": "KettleBoiling"})
    rng = random.Random(settings.pop("seed", 7))
    return _drive(out, rng, takeover=takeover, **settings), takeover


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_takeover_evidence_mismatches(tmp_path):
    log, takeover = _takeover_log(tmp_path, seed=3)
    rows = _rows(log)
    starts = [r for r in rows if "vla_takeover" in r]
    assert starts, "the scripted episode must take over"
    expected = _expected(False, 12, 2, takeover=takeover)
    assert HE.check_escalation(log, expected)["ok"]

    # The same log checked as an arm without the takeover.
    problems = HE.check_escalation(log, _expected(False, 12, 2))["problems"]
    assert any("this arm runs without it" in p for p in problems)
    assert any("reason 'vla_takeover'" in p for p in problems)

    # A config row with other settings, or none, for a takeover arm.
    for change, fragment in (
        ({"tmax": 8}, "vla_takeover.tmax"),
        ({"max": 4}, "vla_takeover.max"),
        ({"task": "OpenDrawer"}, "vla_takeover.task"),
    ):
        edited = [dict(r) for r in rows]
        edited[0] = {
            "config": {
                **rows[0]["config"],
                "vla_takeover": {**rows[0]["config"]["vla_takeover"], **change},
            }
        }
        problems = HE.check_escalation(_write(tmp_path / "c.jsonl", edited), expected)[
            "problems"
        ]
        assert any(fragment in p for p in problems), (change, problems)
    edited = [
        {"config": {k: v for k, v in rows[0]["config"].items() if k != "vla_takeover"}},
        *rows[1:],
    ]
    problems = HE.check_escalation(_write(tmp_path / "d.jsonl", edited), expected)[
        "problems"
    ]
    assert any("the VLA takeover is off" in p for p in problems)

    # A takeover request turned into a worker request.
    first = next(r for r in rows if r.get("reason") == "vla_takeover")
    edited = [
        {**r, "role": "worker", "reason": None, "model": "qwen3.6-27b"}
        if r is first
        else r
        for r in rows
    ]
    problems = HE.check_escalation(_write(tmp_path / "e.jsonl", edited), expected)[
        "problems"
    ]
    assert any("during a VLA takeover" in p for p in problems)

    # A takeover longer than tmax, or more takeovers than max.
    tight = {**takeover, "tmax": 1}
    edited = [
        {
            "config": {
                **rows[0]["config"],
                "vla_takeover": {**rows[0]["config"]["vla_takeover"], "tmax": 1},
            }
        },
        *rows[1:],
    ]
    if any(r.get("turns", 0) > 1 for r in rows if "vla_takeover_end" in r):
        problems = HE.check_escalation(
            _write(tmp_path / "f.jsonl", edited),
            _expected(False, 12, 2, takeover=tight),
        )["problems"]
        assert any("tmax=1" in p for p in problems), problems
    if len(starts) > 1:
        few = {**takeover, "max": 1}
        edited = [
            {
                "config": {
                    **rows[0]["config"],
                    "vla_takeover": {**rows[0]["config"]["vla_takeover"], "max": 1},
                }
            },
            *rows[1:],
        ]
        problems = HE.check_escalation(
            _write(tmp_path / "g.jsonl", edited), _expected(False, 12, 2, takeover=few)
        )["problems"]
        assert any("exceeds max=1" in p for p in problems), problems


def test_takeover_counts_reach_the_episode_record(tmp_path):
    log, takeover = _takeover_log(tmp_path, seed=3)
    check = HE.check_escalation(log, _expected(False, 12, 2, takeover=takeover))
    record = HE.episode_record(tmp_path / "missing", {}, check, usage={})
    assert record["vla_takeover"] == check["counts"]["vla_takeover"]
    assert (
        record["gpt_calls_by_reason"]["vla_takeover"] == record["vla_takeover"]["turns"]
    )
    plain = HE.check_escalation(
        tmp_path / "none.jsonl", _expected(False, 12, 2), result_valid=False
    )
    assert "vla_takeover" not in HE.episode_record(
        tmp_path / "missing", {}, plain, usage={}
    )


# -- end to end ----------------------------------------------------------------------------


@pytest.fixture
def fe(ecc, tmp_path):
    return FinalEnv(ecc, tmp_path)


def test_two_arms_run_end_to_end_with_their_evidence(fe, monkeypatch):
    monkeypatch.setitem(
        ARMS,
        "s2_rules_takeover",
        {**TAKEOVER_ARM, "vla_takeover_tmax": 3, "vla_takeover_max": 2},
    )
    config = fe.config(arms=("s2_rules", "s2_rules_takeover"), seeds=(1,))
    fe.ecc.set_scenario(
        {
            "default": {"kind": "fail", "requests": 16},
            "s2_rules_takeover:CloseFridge": {
                "kind": "solve",
                "requests": 16,
                "progress_at": [5],
            },
        }
    )
    plan = fe.cli("plan", "--config", str(config), "--run-id", "ft1")
    assert plan.returncode == 0, plan.stderr
    assert (
        "VLA takeover arms ['s2_rules_takeover']: launcher switch ECC_RC_VLA_TAKEOVER present"
        in plan.stdout
    )
    assert "first launch of VLA takeover arm s2_rules_takeover" in plan.stdout
    assert (
        "ECC_RC_VLA_TAKEOVER=1 ECC_RC_VLA_TAKEOVER_MAX=2 ECC_RC_VLA_TAKEOVER_TMAX=3"
        in plan.stdout
    )

    fe.go(config)
    for task in ("CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor"):
        base = fe.record(f"s2_rules__{task}_s1_r1")
        arm = fe.record(f"s2_rules_takeover__{task}_s1_r1")
        assert base["valid"] and base["evidence_ok"], base["episode"]["evidence"]
        assert arm["valid"] and arm["evidence_ok"], arm["episode"]["evidence"]
        assert "vla_takeover" not in base["episode"]
        assert "vla_takeover" not in base["episode"]["gpt_calls_by_reason"]
        assert base["knobs"].get("vla_takeover") is None
        assert arm["knobs"]["vla_takeover"] == {
            "tmax": 3,
            "max": 2,
            "trigger": "vla_fail",
        }
        counts = arm["episode"]["vla_takeover"]
        assert 1 <= counts["takeovers"] <= 2, counts
        assert (
            arm["episode"]["gpt_calls_by_reason"]["vla_takeover"]
            == counts["turns"]
            >= 1
        )
        assert arm["episode"]["evidence"]["config_row"]["vla_takeover"]["task"] == task
    progressed = fe.record("s2_rules_takeover__CloseFridge_s1_r1")["episode"][
        "vla_takeover"
    ]
    assert progressed["ends"]["progress"] >= 1, progressed
    score = fe.cli("score", "--config", str(config), "--run-id", "ft1")
    assert score.returncode == 0, score.stderr
    assert "vla_takeover" in score.stdout


def test_a_takeover_arm_whose_cells_lack_the_switch_is_a_mismatch(fe, monkeypatch):
    monkeypatch.setitem(ARMS, "s2_rules_takeover", TAKEOVER_ARM)
    config = fe.config(arms=("s2_rules_takeover",), seeds=(1,), tasks=("CloseFridge",))
    fe.ecc.set_scenario(
        {"default": {"kind": "fail", "requests": 12, "no_vla_takeover": True}}
    )
    fe.go(config)
    progress = fe.progress()
    assert any(r.get("event") == "evidence_mismatch" for r in progress), progress[-5:]


def test_random_takeover_evidence_recomputes_every_draw(tmp_path):
    takeover = {
        "tmax": 3,
        "max": 2,
        "task": "KettleBoiling",
        "trigger": "random",
        "p": 0.15,
        "key": "s2_rules_random__KettleBoiling_s2_r1",
    }
    log, _ = _takeover_log(tmp_path, seed=11, takeover=takeover, requests=60)
    rows = _rows(log)
    expected = _expected(False, 12, 2, takeover=takeover)
    check = HE.check_escalation(log, expected)
    assert check["ok"], check["problems"]
    starts = [r for r in rows if "vla_takeover" in r]
    assert starts and {r.get("reason") for r in rows if r.get("role") == "senior"} == {
        "random_takeover"
    }

    def problems(edited, exp=expected, name="x.jsonl"):
        return HE.check_escalation(_write(tmp_path / name, edited), exp)["problems"]

    # Another key or p: the draws no longer match.
    for change in ({"key": "s2_rules_random__KettleBoiling_s3_r1"}, {"p": 0.02}):
        other = _expected(False, 12, 2, takeover={**takeover, **change})
        assert any("draw" in p or "config row" in p for p in problems(rows, other)), (
            change
        )
    # A start row dropped (with its turns as worker turns), or one added where the draw is high.
    first = starts[0]["request"]
    dropped = [r for r in rows if r is not starts[0]]
    assert any(
        "no random takeover started" in p for p in problems(dropped, name="d.jsonl")
    )
    late = next(
        n
        for n in range(1, 61)
        if HE.takeover_draw(takeover["key"], n) >= takeover["p"] and n > first + 4
    )
    added = [
        *rows,
        {"request": late, "vla_takeover": 9, "after": {"draw": 0.9, "p": 0.15}},
    ]
    assert any(
        ">= p" in p or "while one was running" in p
        for p in problems(added, name="a.jsonl")
    )
    # The takeover turns logged with the vla_fail reason, or the trigger missing in the config row.
    swapped = [
        {**r, "reason": "vla_takeover"} if r.get("reason") == "random_takeover" else r
        for r in rows
    ]
    assert any("reason 'vla_takeover'" in p for p in problems(swapped, name="s.jsonl"))
    config = {
        **rows[0]["config"],
        "vla_takeover": {**rows[0]["config"]["vla_takeover"], "trigger": "vla_fail"},
    }
    assert any(
        "vla_takeover.trigger" in p
        for p in problems([{"config": config}, *rows[1:]], name="t.jsonl")
    )
    # The same log read as a vla_fail arm.
    vla_fail = _expected(
        False,
        12,
        2,
        takeover={
            k: v for k, v in takeover.items() if k not in ("trigger", "p", "key")
        },
    )
    assert problems(rows, vla_fail, name="v.jsonl")


def test_draws_agree_with_the_wrapper():
    from rpent.planner.escalation import takeover_draw

    for n in range(1, 300):
        assert HE.takeover_draw("s2_rules_random__X_s1_r1", n) == takeover_draw(
            "s2_rules_random__X_s1_r1", n
        )


def test_three_arms_run_end_to_end_with_their_evidence(fe, monkeypatch):
    monkeypatch.setitem(
        ARMS,
        "s2_rules_vlafail",
        {**TAKEOVER_ARM, "vla_takeover_tmax": 8, "vla_takeover_max": 2},
    )
    monkeypatch.setitem(
        ARMS,
        "s2_rules_random",
        {
            **TAKEOVER_ARM,
            "vla_takeover_tmax": 8,
            "vla_takeover_max": 2,
            "vla_takeover_trigger": "random",
            "vla_takeover_p": 0.2,
        },
    )
    config = fe.config(
        arms=("s2_rules", "s2_rules_vlafail", "s2_rules_random"), seeds=(1,)
    )
    fe.ecc.set_scenario(
        {"default": {"kind": "fail", "requests": 24, "progress_at": [9]}}
    )
    plan = fe.cli("plan", "--config", str(config), "--run-id", "ft1")
    assert plan.returncode == 0, plan.stderr
    assert "VLA takeover arms ['s2_rules_vlafail', 's2_rules_random']" in plan.stdout
    assert "VLA takeover tmax 8 max 2 trigger random p 0.2" in plan.stdout
    assert "VLA takeover tmax 8 max 2 trigger vla_fail" in plan.stdout
    fe.go(config)
    seen = {}
    for task in ("CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor"):
        for arm in ("s2_rules", "s2_rules_vlafail", "s2_rules_random"):
            rec = fe.record(f"{arm}__{task}_s1_r1")
            assert rec["valid"] and rec["evidence_ok"], (
                arm,
                rec["episode"]["evidence"],
            )
            seen.setdefault(arm, []).append(rec)
    for rec in seen["s2_rules"]:
        assert (
            "vla_takeover" not in rec["episode"]
            and rec["knobs"].get("vla_takeover") is None
        )
    for rec in seen["s2_rules_random"]:
        knobs = rec["knobs"]["vla_takeover"]
        assert knobs == {
            "tmax": 8,
            "max": 2,
            "trigger": "random",
            "p": 0.2,
            "key": rec["job_id"],
        }
        row = rec["episode"]["evidence"]["config_row"]["vla_takeover"]
        assert (row["trigger"], row["p"], row["key"], row["grasp"]) == (
            "random",
            0.2,
            rec["job_id"],
            True,
        )
        assert "random_draws" in rec["episode"]["evidence"]
    assert (
        sum(r["episode"]["vla_takeover"]["takeovers"] for r in seen["s2_rules_random"])
        >= 1
    )
    assert (
        sum(r["episode"]["vla_takeover"]["takeovers"] for r in seen["s2_rules_vlafail"])
        >= 1
    )
    score = fe.cli("score", "--config", str(config), "--run-id", "ft1")
    assert score.returncode == 0, score.stderr
    assert (
        "takeovers (random)" in score.stdout and "takeovers (vla_fail)" in score.stdout
    )


def test_a_random_arm_whose_cells_ignore_the_trigger_is_a_mismatch(fe, monkeypatch):
    monkeypatch.setitem(
        ARMS,
        "s2_rules_random",
        {**TAKEOVER_ARM, "vla_takeover_trigger": "random", "vla_takeover_p": 0.3},
    )
    config = fe.config(arms=("s2_rules_random",), seeds=(1,), tasks=("CloseFridge",))
    fe.ecc.set_scenario(
        {
            "default": {
                "kind": "fail",
                "requests": 12,
                "vla_bug": {"TRIGGER": "vla_fail"},
            }
        }
    )
    fe.go(config)
    assert any(r.get("event") == "evidence_mismatch" for r in fe.progress())
