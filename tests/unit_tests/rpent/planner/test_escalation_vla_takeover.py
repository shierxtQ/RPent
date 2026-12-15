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

"""The VLA takeover: the senior acts after a VLA call that shows no task progress.

Scripted episodes run through the real ``EscalationModel``: the worker and the
senior are scripted functions, and every act call records the next step with
the task progress the script gives it, as RoboCasa's act results do.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel

from rpent.planner.escalation import (
    EscalationModel,
    VlaTakeover,
    escalation_from_env,
    vla_takeover_from_env,
)

ACT = frozenset({"rldx_skill", "rldx_arm", "move_to", "scripted_grasp"})


def flags_progress(before, after, success_before, success_after):
    """Stub progress judge: success, or more true flags than before."""
    if success_after and not success_before:
        return "success"
    if sum(map(bool, after.values())) > sum(map(bool, (before or {}).values())):
        return "score"
    return None


class World:
    """Recorded steps: an act call records the next one, view_env_state shows the latest."""

    def __init__(self, progress=None, *, success_at=(), interrupted_at=(), start=True):
        self.progress = progress or {}
        self.success_at = set(success_at)
        self.interrupted_at = set(interrupted_at)
        self.steps = [({"a": False, "b": False}, False)]
        self.start = start

    def result(self, tool: str, args: dict) -> dict:
        if tool in ACT:
            k = len(self.steps)
            tp = {**self.steps[-1][0], **self.progress.get(k, {})}
            self.steps.append((tp, k in self.success_at))
        elif tool != "view_env_state":
            return {"ok": True}
        k = len(self.steps) - 1 if args.get("step") is None else args["step"]
        tp, success = self.steps[k]
        out = {"step": k, "task_progress": tp, "success": success, "log": {}}
        if tool in ACT and k in self.interrupted_at:
            out["interrupted"] = True
        return out


class Script:
    """Scripted worker and senior: each answers with the next tool of its list."""

    def __init__(self, worker, senior):
        self.worker = list(worker)
        self.senior = list(senior)
        self.notes: list[tuple[str, str]] = []

    def model(self, role):
        queue = self.worker if role == "worker" else self.senior

        def reply(messages, info: AgentInfo) -> ModelResponse:
            note = " ".join(
                p.content
                for p in messages[-1].parts
                if isinstance(p, UserPromptPart) and isinstance(p.content, str)
            )
            self.notes.append((role, note))
            item = queue.pop(0) if queue else "view_env_state"
            if isinstance(item, ModelResponse):
                return item
            name, _, step = item.partition("@")
            args = {"by": role} | ({"step": int(step)} if step else {})
            return ModelResponse(parts=[ToolCallPart(name, args)])

        return FunctionModel(reply, model_name=role)


def episode(script, world, requests, *, log=None, **kwargs):
    """Run ``requests`` requests; returns the routed (role, tool) of each reply."""
    takeover = kwargs.pop("vla", None)
    model = EscalationModel(
        script.model("worker"),
        script.model("senior"),
        log_path=log,
        vla_takeover=takeover,
        **kwargs,
    )
    messages = [ModelRequest.user_text_prompt("start")]
    routed = []
    for i in range(requests):
        response = asyncio.run(model.request(messages, None, ModelRequestParameters()))
        calls = [p for p in response.parts if isinstance(p, ToolCallPart)]
        routed.append((calls[0].args_as_dict().get("by"), calls[0].tool_name))
        if calls[0].tool_name == "finish":
            break
        call = ToolCallPart(calls[0].tool_name, calls[0].args, tool_call_id=f"c{i}")
        messages.append(ModelResponse(parts=[call]))
        payload = world.result(call.tool_name, call.args_as_dict())
        messages.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        call.tool_name, [json.dumps(payload)], tool_call_id=f"c{i}"
                    )
                ]
            )
        )
    return model, routed


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def vla(**kwargs):
    return VlaTakeover(progress_event=flags_progress, task="T", **kwargs)


def test_failed_vla_call_hands_the_senior_control_until_progress(tmp_path):
    log = tmp_path / "escalation.jsonl"
    script = Script(
        worker=["view_env_state", "rldx_skill", "move_to", "move_to"],
        senior=["move_to", "rldx_skill", "view_env_state"],
    )
    # Step 1 (the worker's VLA call) changes nothing; step 3 (the senior's VLA call) raises a flag.
    world = World({3: {"a": True}})
    model, routed = episode(
        script, world, 6, log=log, plan=False, checkin=50, vla=vla(tmax=8)
    )

    assert routed == [
        ("worker", "view_env_state"),
        ("worker", "rldx_skill"),  # step 1: no progress
        ("senior", "move_to"),  # takeover turn 1
        ("senior", "rldx_skill"),  # takeover turn 2: step 3 raises a flag
        ("worker", "move_to"),  # control is back
        ("worker", "move_to"),  # a failed move is no trigger
    ]
    assert "takeover turn 1 of at most 8" in script.notes[2][1]
    assert "takeover turn 2 of at most 8" in script.notes[3][1]
    assert "Control returns to the worker" in script.notes[2][1]
    logged = rows(log)
    assert logged[0]["config"]["vla_takeover"] == {
        "tmax": 8,
        "max": 4,
        "task": "T",
        "predicates": 0,
        "tools": ["rldx_arm", "rldx_skill"],
        "trigger": "vla_fail",
        "grasp": False,
    }
    marks = [r for r in logged if any(k.startswith("vla_takeover") for k in r)]
    assert marks == [
        {"request": 3, "vla_takeover": 1, "after": {"tool": "rldx_skill", "step": 1}},
        {
            "request": 5,
            "vla_takeover_end": 1,
            "why": "progress",
            "turns": 2,
            "event": "score",
        },
    ]
    seniors = [r for r in logged if r.get("role") == "senior"]
    assert [(r["request"], r["reason"]) for r in seniors] == [
        (3, "vla_takeover"),
        (4, "vla_takeover"),
    ]
    # Exempt from the share cap; the check-in count restarts after the takeover.
    assert (model.vla_requests, model.senior_requests, model.vla_takeovers) == (2, 0, 1)
    assert model.since_senior == 2


def test_tmax_returns_control_and_own_failures_never_chain(tmp_path):
    log = tmp_path / "escalation.jsonl"
    script = Script(
        worker=["view_env_state", "rldx_arm", "rldx_skill", "rldx_skill"],
        senior=["rldx_skill"] * 3 + ["rldx_skill"] * 3,
    )
    model, routed = episode(
        script,
        World(),
        12,
        log=log,
        plan=False,
        checkin=50,
        vla=vla(tmax=3, max_takeovers=2),
    )

    roles = [role for role, _ in routed]
    assert roles == [
        "worker",
        "worker",  # rldx_arm fails: takeover 1
        "senior",
        "senior",
        "senior",  # tmax 3: the senior's own failed VLA calls start nothing
        "worker",  # rldx_skill fails: takeover 2
        "senior",
        "senior",
        "senior",
        "worker",  # rldx_skill fails, but the budget of 2 takeovers is spent
        "worker",
        "worker",
    ]
    ends = [r for r in rows(log) if "vla_takeover_end" in r]
    assert [(r["request"], r["why"], r["turns"]) for r in ends] == [
        (6, "tmax", 3),
        (10, "tmax", 3),
    ]
    assert (model.vla_takeovers, model.vla_requests) == (2, 6)


@pytest.mark.parametrize(
    "case,world,worker,kwargs",
    [
        # the VLA call raised a flag / solved the task
        (
            "progress",
            World({2: {"b": True}}),
            ["view_env_state", "move_to", "rldx_skill"],
            {},
        ),
        (
            "success",
            World(success_at={2}),
            ["view_env_state", "move_to", "rldx_skill"],
            {},
        ),
        # the previous step was never seen: the call cannot be judged
        ("unseen start", World(), ["rldx_skill", "move_to", "move_to"], {}),
        # a tool cancelled at the planner's limit
        (
            "interrupted",
            World(interrupted_at={1}),
            ["view_env_state", "rldx_skill", "move_to"],
            {},
        ),
        # before the plan turn (plan on, read at request 6)
        (
            "before the plan",
            World(),
            ["view_env_state", "rldx_skill", "move_to"],
            {"plan": True},
        ),
    ],
)
def test_no_takeover_without_an_unproductive_vla_call(case, world, worker, kwargs):
    script = Script(worker=worker, senior=["move_to"] * 3)
    settings = {"plan": False, "checkin": 50, **kwargs}
    model, routed = episode(script, world, 3, vla=vla(), **settings)

    assert [role for role, _ in routed] == ["worker"] * 3, case
    assert model.vla_takeovers == 0


def _two_call_reply(world, tools):
    """The request after one view and one reply with two tool calls (both results judged)."""
    model = EscalationModel(
        Script(worker=["move_to"], senior=[]).model("worker"),
        Script(worker=[], senior=["move_to"]).model("senior"),
        plan=False,
        checkin=50,
        vla_takeover=vla(),
    )
    messages = [ModelRequest.user_text_prompt("start")]
    for i, names in enumerate((["view_env_state"], tools)):
        calls = [
            ToolCallPart(n, {}, tool_call_id=f"c{i}{j}") for j, n in enumerate(names)
        ]
        returns = [
            ToolReturnPart(
                c.tool_name,
                [json.dumps(world.result(c.tool_name, {}))],
                tool_call_id=c.tool_call_id,
            )
            for c in calls
        ]
        messages += [ModelResponse(parts=calls), ModelRequest(parts=returns)]
    asyncio.run(model.request(messages, None, ModelRequestParameters()))
    return model.vla_takeovers


def test_progress_later_in_the_same_reply_blocks_the_trigger():
    # The VLA call (step 1) failed, the move after it (step 2) raised a flag.
    assert _two_call_reply(World({2: {"a": True}}), ["rldx_skill", "move_to"]) == 0
    # The move (step 1) raised a flag, the VLA call after it (step 2) failed.
    assert _two_call_reply(World({1: {"a": True}}), ["move_to", "rldx_skill"]) == 1


def test_viewing_an_earlier_step_is_not_progress():
    """view_env_state of an older step shows a recorded state again; it is not judged."""
    script = Script(
        worker=[
            "view_env_state",
            "move_to",
            "view_env_state@0",
            "rldx_skill",
            "move_to",
        ],
        senior=["move_to"],
    )
    world = World({1: {"a": True}})
    model, routed = episode(script, world, 5, plan=False, checkin=50, vla=vla())
    # step 1 raised a flag; viewing step 0 again changes nothing; the VLA call at step 2 failed.
    assert [role for role, _ in routed] == ["worker"] * 4 + ["senior"]


def test_share_cap_exemption_and_checkin_after_the_takeover(tmp_path):
    log = tmp_path / "escalation.jsonl"
    script = Script(
        worker=["view_env_state", "read_text_file", "rldx_skill"] + ["move_to"] * 6,
        senior=["move_to"] * 3,
    )
    # After the plan turn, a cap of 0.1 blocks every check-in up to request 10
    # (1 senior request >= 0.1 x 10); the takeover runs all the same.
    model, routed = episode(
        script,
        World(),
        9,
        log=log,
        plan=True,
        checkin=2,
        max_share=0.1,
        vla=vla(tmax=2),
    )
    assert [role for role, _ in routed] == [
        "worker",
        "worker",
        "senior",  # plan
        "worker",  # rldx_skill fails
        "senior",  # takeover turns 1-2, above the cap
        "senior",
        "worker",
        "worker",
        "worker",  # a check-in is due, but the cap holds
    ]
    assert "set the overall strategy" in script.notes[2][1]
    assert (model.senior_requests, model.vla_requests) == (1, 2)

    script = Script(
        worker=["view_env_state", "rldx_skill"] + ["move_to"] * 6,
        senior=["move_to"] * 4,
    )
    model, routed = episode(
        script, World(), 8, plan=False, checkin=2, max_share=1.0, vla=vla(tmax=2)
    )
    # Takeover at 3-4; the check-in comes after 2 more worker requests, at 7.
    assert [role for role, _ in routed] == [
        "worker",
        "worker",
        "senior",
        "senior",
        "worker",
        "worker",
        "senior",
        "worker",
    ]
    assert script.notes[6][1].startswith(
        "[harness] You are the senior planner. A faster"
    )


def test_senior_finish_in_a_takeover_is_logged_and_not_reviewed(tmp_path):
    log = tmp_path / "escalation.jsonl"
    finish = ModelResponse(
        parts=[
            TextPart("The drawer is jammed."),
            ToolCallPart(
                "finish", {"by": "senior", "status": "stuck", "summary": "jammed"}
            ),
        ]
    )
    script = Script(worker=["view_env_state", "rldx_skill"], senior=["move_to", finish])
    model, routed = episode(
        script, World(), 6, log=log, plan=False, checkin=50, vla=vla()
    )

    assert routed[-1] == ("senior", "finish")
    marks = [r for r in rows(log) if "vla_takeover_finish" in r]
    assert marks == [
        {"request": 4, "vla_takeover_finish": 1, "status": "stuck", "summary": "jammed"}
    ]
    assert model.vetoes == 0


def test_text_only_takeover_reply_goes_to_the_worker_and_counts_as_a_turn(tmp_path):
    log = tmp_path / "escalation.jsonl"
    text = ModelResponse(parts=[TextPart("Open the gripper first.")])
    script = Script(
        worker=["view_env_state", "rldx_skill", "move_to"], senior=[text, "move_to"]
    )
    model, routed = episode(
        script, World(), 4, log=log, plan=False, checkin=50, vla=vla(tmax=2)
    )

    assert routed[2] == ("worker", "move_to")  # the guidance went to the worker
    assert routed[3] == ("senior", "move_to")  # takeover turn 2
    after = [r for r in rows(log) if r.get("reason") == "after_vla_takeover"]
    assert len(after) == 1 and model.vla_requests == 2


def test_the_switches_are_exclusive_and_budgets_positive():
    script = Script(worker=[], senior=[])
    with pytest.raises(ValueError, match="exclusive"):
        EscalationModel(
            script.model("worker"),
            script.model("senior"),
            takeover=3,
            vla_takeover=vla(),
        )
    for bad in ({"tmax": 0}, {"max_takeovers": 0}):
        with pytest.raises(ValueError, match="VLA takeover budget"):
            vla(**bad)


def test_switch_off_logs_and_notes_nothing_new(tmp_path):
    log = tmp_path / "escalation.jsonl"
    script = Script(
        worker=["view_env_state"] + ["rldx_skill"] * 7, senior=["move_to"] * 3
    )
    model, routed = episode(script, World(), 8, log=log, plan=False, checkin=3)

    assert [role for role, _ in routed] == ["worker"] * 3 + ["senior"] + [
        "worker"
    ] * 3 + ["senior"]
    assert not [r for r in rows(log) if any(k.startswith("vla_takeover") for k in r)]
    assert "vla_takeover" not in rows(log)[0]["config"]
    assert not any("takeover" in note for _, note in script.notes)


def _worker():
    return FunctionModel(
        lambda m, i: ModelResponse(parts=[ToolCallPart("view_env_state", {})]),
        model_name="worker",
    )


@pytest.fixture
def senior_env(monkeypatch):
    for name, value in {
        "RPENT_ESCALATION": "1",
        "RPENT_ESCALATION_MODEL": "openai:gpt-6-astra",
        "RPENT_ESCALATION_BASE_URL": "http://127.0.0.1:9/v1",
        "RPENT_ESCALATION_KEY_ENV": "FAKE_SENIOR_KEY",
        "FAKE_SENIOR_KEY": "fake",
    }.items():
        monkeypatch.setenv(name, value)
    for name in (
        "RPENT_ESCALATION_TAKEOVER",
        "RPENT_ESCALATION_VLA_TAKEOVER",
        "RPENT_ESCALATION_VLA_TAKEOVER_TMAX",
        "RPENT_ESCALATION_VLA_TAKEOVER_MAX",
        "RPENT_ESCALATION_VLA_TAKEOVER_TASK",
        "RPENT_ESCALATION_VLA_TAKEOVER_TRIGGER",
        "RPENT_ESCALATION_VLA_TAKEOVER_P",
        "RPENT_ESCALATION_VLA_TAKEOVER_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_environment_switch_builds_the_takeover_for_the_task(tmp_path, senior_env):
    assert vla_takeover_from_env() is None
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER", "1")
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER_TASK", "KettleBoiling")
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER_TMAX", "5")
    model = escalation_from_env(_worker(), output_dir=tmp_path, reasoning_effort="none")
    config = rows(tmp_path / "escalation.jsonl")[0]["config"]
    assert config["vla_takeover"] == {
        "tmax": 5,
        "max": 4,
        "task": "KettleBoiling",
        "predicates": 3,
        "tools": ["rldx_arm", "rldx_skill"],
        "trigger": "vla_fail",
        "grasp": True,
    }
    # The task's own progress table judges the steps.
    judge = model.vla_takeover.progress_event
    assert judge({"burner_on": False}, {"burner_on": True}, False, False) == "score"
    assert judge({"burner_on": True}, {"burner_on": True}, False, False) is None


def test_environment_switch_refuses_an_unknown_task(tmp_path, senior_env):
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER", "1")
    with pytest.raises(ValueError, match="TASK"):
        escalation_from_env(_worker(), output_dir=tmp_path, reasoning_effort="none")
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER_TASK", "NoSuchTask")
    with pytest.raises(ValueError, match="NoSuchTask"):
        escalation_from_env(_worker(), output_dir=tmp_path, reasoning_effort="none")
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER", "0")
    escalation_from_env(_worker(), output_dir=tmp_path, reasoning_effort="none")
    assert "vla_takeover" not in rows(tmp_path / "escalation.jsonl")[0]["config"]


# -- the grasp rule and the random trigger -------------------------------------------


class GraspWorld(World):
    """World whose VLA results report grasps (``log.result``) and the gripper joints (``state``)."""

    def __init__(self, grasps=None, progress=None):
        super().__init__(progress)
        self.grasps = grasps or {}

    def result(self, tool, args):
        out = super().result(tool, args)
        if tool in ACT and "step" in out:
            k = out["step"]
            obj = self.grasps.get(k)
            out["log"] = {
                "command": {"action": tool},
                "result": {"grasped": obj is not None, "grasp_obj": obj, "ok": True},
            }
            out["state"] = {"robot0_gripper_qpos": [0.02, 0.02] if obj else [0.0, 0.0]}
        return out


def grasp_vla(**kwargs):
    import functools

    from robots.robocasa import progress

    return VlaTakeover(
        progress_event=flags_progress,
        grasp_event=functools.partial(progress.grasp_event, "T"),
        task="T",
        **kwargs,
    )


def test_a_new_grasp_is_progress_for_the_trigger_and_the_end(tmp_path):
    log = tmp_path / "escalation.jsonl"
    # Step 1: the worker's VLA call grasps the bread (progress, no takeover); step 2 drops it
    # (takeover); step 3, the senior's VLA call, grasps it again (the takeover ends).
    world = GraspWorld({1: "bread", 3: "bread"})
    script = Script(
        worker=["view_env_state", "rldx_skill", "rldx_skill", "move_to"],
        senior=["rldx_skill", "move_to"],
    )
    model, routed = episode(
        script, world, 5, log=log, plan=False, checkin=50, vla=grasp_vla()
    )
    assert [role for role, _ in routed] == [
        "worker",
        "worker",  # grasped: no takeover
        "worker",  # dropped: takeover
        "senior",  # grasps again
        "worker",
    ]
    marks = [r for r in rows(log) if any(k.startswith("vla_takeover") for k in r)]
    assert marks[0]["after"] == {"tool": "rldx_skill", "step": 2}
    assert marks[1] == {
        "request": 5,
        "vla_takeover_end": 1,
        "why": "progress",
        "turns": 1,
        "event": "grasp",
    }
    assert rows(log)[0]["config"]["vla_takeover"]["grasp"] is True
    # Without the grasp rule the first VLA call already starts a takeover.
    script = Script(
        worker=["view_env_state", "rldx_skill", "rldx_skill", "move_to"],
        senior=["rldx_skill", "move_to"],
    )
    model, routed = episode(
        script,
        GraspWorld({1: "bread", 3: "bread"}),
        3,
        plan=False,
        checkin=50,
        vla=vla(),
    )
    assert [role for role, _ in routed] == ["worker", "worker", "senior"]


def test_a_distractor_or_the_same_object_is_no_new_grasp():
    for grasps in ({1: "distr_cup"}, {1: "bread", 2: "bread"}):
        script = Script(
            worker=["view_env_state", "rldx_skill", "rldx_skill"], senior=["move_to"]
        )
        _, routed = episode(
            script, GraspWorld(grasps), 3, plan=False, checkin=50, vla=grasp_vla()
        )
        if (
            2 in grasps
        ):  # step 1 grasped (no takeover), step 2 still holds it: no progress
            assert [role for role, _ in routed] == ["worker", "worker", "worker"]
        else:  # a distractor grasp is a failed call
            assert [role for role, _ in routed] == ["worker", "worker", "senior"]


def test_takeover_draw_is_fixed_by_key_and_request():
    from rpent.planner.escalation import takeover_draw

    values = [takeover_draw("arm__Task_s1_r1", n) for n in range(1, 200)]
    assert values == [takeover_draw("arm__Task_s1_r1", n) for n in range(1, 200)]
    assert all(0 <= v < 1 for v in values) and len(set(values)) == len(values)
    assert takeover_draw("arm__Task_s1_r1", 7) != takeover_draw("arm__Task_s2_r1", 7)
    import hashlib

    digest = hashlib.sha256(b"k|3").digest()
    assert takeover_draw("k", 3) == int.from_bytes(digest[:8], "big") / 2**64


def random_vla(key, p, **kwargs):
    return VlaTakeover(
        progress_event=flags_progress,
        task="T",
        trigger="random",
        p=p,
        key=key,
        **kwargs,
    )


def test_random_trigger_starts_where_the_draw_is_below_p(tmp_path):
    from rpent.planner.escalation import takeover_draw

    key, p = "s2_rules_random__T_s1_r1", 0.3
    log = tmp_path / "escalation.jsonl"
    script = Script(
        worker=["view_env_state"] + ["move_to"] * 40, senior=["move_to"] * 40
    )
    model, routed = episode(
        script,
        World(),
        30,
        log=log,
        plan=False,
        checkin=50,
        vla=random_vla(key, p, tmax=2, max_takeovers=3),
    )
    logged = rows(log)
    starts = [r for r in logged if "vla_takeover" in r]
    ends = [r for r in logged if "vla_takeover_end" in r]
    # Replay the rule: outside a takeover (and not where one just ended) the draw decides.
    expected, active, turns, n_start = [], False, 0, 0
    for n in range(1, 31):
        if active:
            if turns < 2:
                turns += 1
                continue
            active = False
            continue  # the request where it ended never starts another
        if n_start < 3 and takeover_draw(key, n) < p:
            expected.append(n)
            active, turns, n_start = True, 1, n_start + 1
    assert [r["request"] for r in starts] == expected and len(expected) == 3
    assert all(
        r["after"] == {"draw": takeover_draw(key, r["request"]), "p": p} for r in starts
    )
    assert [(r["why"], r["turns"]) for r in ends] == [("tmax", 2)] * 3
    seniors = [r for r in logged if r.get("role") == "senior"]
    assert {r["reason"] for r in seniors} == {"random_takeover"}
    assert len(seniors) == 6 and model.vla_requests == 6 and model.senior_requests == 0
    note = next(n for role, n in script.notes if role == "senior")
    assert "takeover turn 1 of at most 2" in note and "VLA" not in note
    assert logged[0]["config"]["vla_takeover"] == {
        "tmax": 2,
        "max": 3,
        "task": "T",
        "predicates": 0,
        "tools": ["rldx_arm", "rldx_skill"],
        "trigger": "random",
        "grasp": False,
        "p": p,
        "key": key,
    }


def test_random_takeover_ends_at_progress_and_waits_for_the_plan(tmp_path):
    from rpent.planner.escalation import takeover_draw

    key = next(f"k{i}" for i in range(1000) if takeover_draw(f"k{i}", 2) < 0.5)
    log = tmp_path / "escalation.jsonl"
    # Plan on: the plan turn is request 3 (memory and the state read); request 2's draw
    # is below p but comes before the plan turn.
    script = Script(
        worker=["view_env_state", "read_text_file"] + ["move_to"] * 30,
        senior=["move_to", "rldx_skill", "move_to"] + ["move_to"] * 30,
    )
    world = World({5: {"a": True}})
    model, routed = episode(
        script, world, 12, log=log, plan=True, checkin=50, vla=random_vla(key, 0.5)
    )
    logged = rows(log)
    starts = [r["request"] for r in logged if "vla_takeover" in r]
    plan_at = next(r["request"] for r in logged if r.get("reason") == "plan")
    assert plan_at == 3 and starts and min(starts) > plan_at
    for r in logged:
        if "vla_takeover_end" in r and r["why"] == "progress":
            assert r["event"] == "score"


def test_random_trigger_refuses_bad_settings(senior_env):
    for bad in (
        {"trigger": "random", "p": 0.0, "key": "k"},
        {"trigger": "random", "p": 1.5, "key": "k"},
        {"trigger": "random", "p": 0.1, "key": ""},
        {"trigger": "vla_fail", "p": 0.1},
        {"trigger": "sometimes"},
    ):
        with pytest.raises(ValueError):
            VlaTakeover(progress_event=flags_progress, **bad)
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER", "1")
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER_TASK", "KettleBoiling")
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER_TRIGGER", "random")
    with pytest.raises(ValueError, match="P in"):
        vla_takeover_from_env()
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER_P", "0.05")
    with pytest.raises(ValueError, match="KEY"):
        vla_takeover_from_env()
    senior_env.setenv(
        "RPENT_ESCALATION_VLA_TAKEOVER_KEY", "s2_rules_random__KettleBoiling_s1_r1"
    )
    built = vla_takeover_from_env()
    assert (built.trigger, built.p, built.key, built.reason) == (
        "random",
        0.05,
        "s2_rules_random__KettleBoiling_s1_r1",
        "random_takeover",
    )
    senior_env.setenv("RPENT_ESCALATION_VLA_TAKEOVER_TRIGGER", "often")
    with pytest.raises(ValueError, match="TRIGGER"):
        vla_takeover_from_env()
