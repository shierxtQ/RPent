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

"""HSP-Plan on the RoboCasa worker/senior pair: scripted episodes through the real wrapper.

The senior (planner) and the worker (executor) are scripted; act calls record
steps in a scripted RoboCasa world. The worker starts as the escalation's worker
does (it reads memory, then the initial scene), so the planner plans at the
third request, on the shared conversation. Every episode's log is replayed by
the evidence check, which must accept genuine logs and refuse tampered ones.
"""

from __future__ import annotations

import json

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from robots.robocasa import baselines as lb
from rpent.planner import hsp_plan
from rpent.planner.baselines import PLANNER_LABEL
from rpent.planner.hsp_plan import HspParams, HspPlanModel, SceneGraph
from scripts.ecc_robocasa import baseline_evidence as BE
from tests.unit_tests.rpent.planner.baselines.world import (
    AGENT_TOOLS,
    INVALID_PROBLEM,
    MEMORY_TEXT,
    START,
    TASK,
    VALID_PROBLEM,
    Scripted,
    World,
    drive,
    note_of,
    rows,
    tool_defs,
)


def _model(tmp_path, worker, senior, params=None):
    return HspPlanModel(
        worker.model,
        senior.model,
        templates=lb.HSP_TEMPLATES,
        domain=lb.hsp_domain(),
        params=params,
        log_path=tmp_path / "escalation.jsonl",
        task=TASK,
        observe=lb.observe,
        act_tools=lb.ACT_TOOLS,
    )


def _expected(params=None):
    want = BE.expected_for("hsp_plan", worker="qwen", senior="gpt6", task=TASK)
    if params is not None:
        want["params"] = params.config()
    return want


def _check(tmp_path, params=None):
    return BE.check(tmp_path / "escalation.jsonl", _expected(params))


def _marks(tmp_path, kind=None):
    return [
        r
        for r in rows(tmp_path / "escalation.jsonl")
        if "hsp_plan" in r and (kind is None or r["hsp_plan"] == kind)
    ]


def _calls(tmp_path, role):
    return [r for r in rows(tmp_path / "escalation.jsonl") if r.get("role") == role]


def _tools(responses):
    return [
        p.tool_name for r in responses for p in r.parts if isinstance(p, ToolCallPart)
    ]


def _returns(messages, tool):
    return [
        "".join(map(str, p.content)) if isinstance(p.content, list) else str(p.content)
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.tool_name == tool
    ]


def _has_image(messages):
    return any(
        isinstance(x, BinaryContent)
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, list)
        for x in p.content
    )


def test_plan_revision_execution_report_and_replan(tmp_path):
    senior = Scripted(
        [f"text:{INVALID_PROBLEM}", f"text:{VALID_PROBLEM}", f"text:{VALID_PROBLEM}"],
        name="gpt6",
    )
    worker = Scripted(
        [
            *START,  # memory, then the initial scene: the escalation's plan rule
            # sub-goal 1: (pick cucumber counter)
            ("rldx_skill", {"prompt": "pick the cucumber"}),
            "text:[SUBGOAL DONE] the cucumber is lifted",
            # sub-goal 2: (navigate counter cabinet)
            ("navigate_to", {"xy": [1.2, -1.6]}),
            ("navigate_to", {"xy": [1.2, -1.7]}),
            "text:[SUBGOAL FAILED] the path to the cabinet is blocked",
            ("rldx_skill", {"prompt": "place the cucumber in the cabinet"}),
            ("finish", {"status": "success", "summary": "done"}),
        ],
        name="qwen",
    )
    _, responses = drive(
        _model(tmp_path, worker, senior),
        World(success_at=4),
        13,
        params=tool_defs(*AGENT_TOOLS),
    )
    assert _tools(responses) == [
        "read_text_file",
        "view_env_state",
        "rldx_skill",
        "navigate_to",
        "navigate_to",
        "rldx_skill",
        "finish",
    ]
    assert [r["reason"] for r in _calls(tmp_path, "senior")] == [
        "hsp_plan",
        "hsp_revise",
        "hsp_replan",
    ]
    verify = _marks(tmp_path, "verify")
    assert [v["ok"] for v in verify] == [False, True, True]
    assert "unknown predicate 'on'" in verify[0]["feedback"]
    assert verify[1]["plan"] == [
        "(pick cucumber counter)",
        "(navigate counter cabinet)",
        "(place cucumber cabinet)",
    ]
    first, revise, replan = senior.seen
    text = note_of  # the planner prompt is added to the newest request
    assert "unknown predicate 'on'" in text(revise) and "(on cucumber table)" in text(
        revise
    )
    assert "(define (domain robocasa-kitchen)" in text(first)
    assert "Pick the cucumber from the counter" in text(first)
    # The shared conversation: the executor's memory read and the scene's images are in it,
    # and the planner may call only the corpus file tools.
    assert any(MEMORY_TEXT in r for r in _returns(first, "read_text_file"))
    assert _has_image(first) and "3 more round(s) of reads" in text(first)
    assert senior.tools == [["read_text_file", "list_dir"]] * 3
    assert "Failure: reported (" in text(
        replan
    ) and "path to the cabinet is blocked" in text(replan)
    assert "Full scene-graph memory" in text(
        replan
    ) and "grasp_after(rldx_skill) = obj" in text(replan)
    assert "progress(obj_inside_cab) = false" in text(first)
    assert "base_at(agent) = [0.85, -0.93]" in text(first)
    # Bounded context: sub-goal 2's first executor request sees the task message and
    # sub-goal 1's last action and result only.
    sub2 = worker.seen[4]
    seen_tools = [
        p.tool_name
        for m in sub2
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ToolCallPart)
    ]
    assert seen_tools == ["rldx_skill"], seen_tools
    assert "Current verified sub-goal 2 of 3: (navigate counter cabinet)" in note_of(
        sub2
    )
    assert "Local scene graph" in note_of(sub2) and "eef_at(agent)" in note_of(sub2)
    assert "state.success is true" in note_of(worker.seen[-1])
    ends = [(m["index"], m["why"], m["steps"]) for m in _marks(tmp_path, "subgoal_end")]
    assert ends == [(1, "achieved", 1), (2, "reported", 2)]
    check = _check(tmp_path)
    assert check["ok"], check["problems"]
    base = check["counts"]["baseline"]
    assert (
        base["plans"],
        base["replans"],
        base["verify_failures"],
        base["subgoals_achieved"],
    ) == (2, 1, 1, 1)
    assert check["counts"]["senior_by_reason"] == {
        "hsp_plan": 1,
        "hsp_revise": 1,
        "hsp_replan": 1,
    }
    assert check["counts"]["worker_calls"] == len(_calls(tmp_path, "worker")) == 9


@pytest.mark.parametrize(
    ("world", "items", "why"),
    [
        (World(), ["move_to"] * 10, "step_limit"),
        (World(still_from=1), ["move_to"] * 10, "stagnation"),
        (World(error_at=(2,)), ["move_to"] * 10, "invalid_action"),
        (
            World(),
            ["move_to", "text:I think the cucumber is fine now."] + ["move_to"] * 10,
            "invalid_action",
        ),
        (
            World(),
            ["move_to", ("finish", {"status": "stuck", "summary": "no way"})]
            + ["move_to"] * 10,
            "giveup",
        ),
    ],
)
def test_failure_rules_fire_at_their_thresholds(tmp_path, world, items, why):
    params = HspParams(subgoal_steps=4, stagnation_steps=2)
    senior = Scripted([], name="gpt6", default=f"text:{VALID_PROBLEM}")
    worker = Scripted([*START, *items], name="qwen", default="move_to")
    _, responses = drive(_model(tmp_path, worker, senior, params), world, 10)
    assert all(
        any(isinstance(p, ToolCallPart) for p in r.parts) for r in responses
    )  # the run never stops early
    first_end = _marks(tmp_path, "subgoal_end")[0]
    assert first_end["why"] == why, first_end
    if why == "step_limit":
        assert first_end["steps"] == 4
    if why == "stagnation":
        assert first_end["unchanged"] == 2
    assert _marks(tmp_path, "replan_start")[0]["why"] == why
    check = _check(tmp_path, params)
    assert check["ok"], check["problems"]


def _transcript(path, messages) -> None:
    """The agent's transcript as the api loop writes it: one assistant message per request."""
    out = []
    for message in messages:
        if isinstance(message, ModelResponse):
            out.append({"role": "assistant", "content": []})
        elif isinstance(message, ModelRequest):
            out += [
                {"role": "tool", "name": p.tool_name, "content": json.dumps(p.content)}
                for p in message.parts
                if isinstance(p, ToolReturnPart)
            ]
    path.write_text(json.dumps({"messages": out}))


def test_steps_past_the_limit_after_the_task_is_done_replay(tmp_path):
    # As LIBERO v4-B's hsp_plan__62: the act that completes the task is the sub-goal's
    # last allowed step; the executor then looks again and finishes past the limit.
    params = HspParams(subgoal_steps=4, stagnation_steps=3)
    senior = Scripted([], name="gpt6", default=f"text:{VALID_PROBLEM}")
    done = (
        "finish",
        {"status": "success", "summary": "the cucumber is in the cabinet"},
    )
    worker = Scripted(
        [*START, "move_to", "move_to", "move_to", "rldx_skill", "view_env_state", done],
        name="qwen",
    )
    messages, responses = drive(
        _model(tmp_path, worker, senior, params), World(success_at=4), 12
    )
    assert _tools(responses)[-1] == "finish"
    assert not _marks(tmp_path, "subgoal_end")  # no limit while the task is done
    _transcript(tmp_path / "transcript_PickPlaceCounterToCabinet_s11.json", messages)
    done_at = BE.env_done_requests(tmp_path)
    executor = [r for r in _calls(tmp_path, "worker") if r.get("reason") is None]
    last = [r["request"] for r in executor][-2:]
    assert set(last) <= done_at and min(done_at) == last[0]
    want = _expected(params)
    check = BE.check(tmp_path / "escalation.jsonl", want, done_at=done_at)
    assert check["ok"], check["problems"]
    # Without the env's done flag at those requests, the same steps are beyond the limit.
    for wrong in (None, set(), {last[0] + 5}):
        check = BE.check(tmp_path / "escalation.jsonl", want, done_at=wrong)
        assert check["problems"][:1] == [
            "sub-goal 1: executor step 5 beyond subgoal_steps=4"
        ]


def test_a_success_that_ends_brings_the_limits_back(tmp_path):
    # RoboCasa's success is evaluated at every step: when it ends, the sub-goal's
    # limits apply again (and the replay holds the steps to them again).
    params = HspParams(subgoal_steps=3, stagnation_steps=9)
    senior = Scripted([], name="gpt6", default=f"text:{VALID_PROBLEM}")
    worker = Scripted(
        [*START, "move_to", "move_to", "move_to"], name="qwen", default="move_to"
    )
    messages, _ = drive(
        _model(tmp_path, worker, senior, params),
        World(success_at=3, success_until=4),
        10,
    )
    ends = _marks(tmp_path, "subgoal_end")
    assert ends and ends[0]["why"] == "step_limit" and ends[0]["steps"] > 3
    _transcript(tmp_path / "transcript_x.json", messages)
    check = BE.check(
        tmp_path / "escalation.jsonl",
        _expected(params),
        done_at=BE.env_done_requests(tmp_path),
    )
    assert check["ok"], check["problems"]


def test_env_done_requests_read_the_latest_success(tmp_path):
    assert BE.env_done_requests(tmp_path) == set()  # no transcript
    step = {"step": 3, "state": {}, "task_progress": {}, "success": True}
    messages = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": []},
        {"role": "tool", "name": "read_text_file", "content": '{"path": "m"}'},
        {"role": "assistant", "content": []},
        {"role": "tool", "name": "move_to", "content": json.dumps(step)},
        {"role": "assistant", "content": []},
        {"role": "tool", "name": "write_text_file", "content": "not json"},
        {"role": "assistant", "content": []},
    ]
    (tmp_path / "transcript_x.json").write_text(json.dumps({"messages": messages}))
    assert BE.env_done_requests(tmp_path) == {3, 4, 5}
    messages.insert(
        6,
        {
            "role": "tool",
            "name": "view_env_state",
            "content": json.dumps({**step, "success": False}),
        },
    )
    (tmp_path / "transcript_x.json").write_text(json.dumps({"messages": messages}))
    assert BE.env_done_requests(tmp_path) == {3}
    messages[4]["content"] = json.dumps([json.dumps({**step, "success": False})])
    (tmp_path / "transcript_x.json").write_text(json.dumps({"messages": messages}))
    assert BE.env_done_requests(tmp_path) == set()


def test_the_replanning_budget_ends_the_episode(tmp_path):
    params = HspParams(max_replans=1)
    senior = Scripted([], name="gpt6", default=f"text:{VALID_PROBLEM}")
    worker = Scripted(
        [*START],
        name="qwen",
        default="text:[SUBGOAL FAILED] no cucumber",
    )
    _, responses = drive(_model(tmp_path, worker, senior, params), World(), 7)
    last = responses[-1]
    assert last.model_name == "hsp-plan-harness"
    finish = [p for p in last.parts if isinstance(p, ToolCallPart)][0]
    assert finish.tool_name == "finish" and finish.args_as_dict()["status"] == "stuck"
    check = _check(tmp_path, params)
    assert check["ok"], check["problems"]
    assert check["counts"]["baseline"]["ended"] == "replan_budget"


def test_an_unverified_plan_falls_back_to_the_whole_task(tmp_path):
    senior = Scripted([], name="gpt6", default=f"text:{INVALID_PROBLEM}")
    worker = Scripted(
        [
            *START,
            "rldx_skill",
            ("finish", {"status": "success", "summary": "ok"}),
        ],
        name="qwen",
    )
    drive(_model(tmp_path, worker, senior), World(success_at=1), 6)
    assert [r["reason"] for r in _calls(tmp_path, "senior")] == [
        "hsp_plan",
        "hsp_revise",
        "hsp_revise",
    ]
    subgoals = _marks(tmp_path, "subgoals")[0]
    assert subgoals["verified"] is False and subgoals["subgoals"] == ["(complete-task)"]
    check = _check(tmp_path)
    assert check["ok"], check["problems"]


def test_tampered_logs_are_mismatches(tmp_path):
    senior = Scripted(
        [f"text:{INVALID_PROBLEM}"], name="gpt6", default=f"text:{VALID_PROBLEM}"
    )
    worker = Scripted(
        [
            *START,
            "rldx_skill",
            "text:[SUBGOAL DONE] ok",
            "move_to",
            "move_to",
        ],
        name="qwen",
        default="move_to",
    )
    drive(_model(tmp_path, worker, senior), World(), 8)
    genuine = rows(tmp_path / "escalation.jsonl")
    assert BE.check(tmp_path / "escalation.jsonl", _expected())["ok"]

    def problems(edited):
        path = tmp_path / "edited.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in edited))
        result = BE.check(path, _expected())
        assert not result["ok"]
        return " ".join(result["problems"])

    assert "verify expected" in problems(
        [r for r in genuine if r.get("hsp_plan") != "verify"]
    )
    assert "replayed" in problems(
        [dict(r, steps=9) if r.get("hsp_plan") == "subgoal_end" else r for r in genuine]
    )
    checkin = {
        "request": 9,
        "role": "senior",
        "reason": "checkin",
        "model": "gpt6",
        "latency_s": 1.0,
    }
    assert "reason 'checkin'" in problems(genuine + [checkin])
    bumped = [
        dict(
            r,
            config={
                **r["config"],
                "params": {**r["config"]["params"], "max_replans": 9},
            },
        )
        if "config" in r
        else r
        for r in genuine
    ]
    assert "config row params" in problems(bumped)


def test_the_slice_keeps_recent_relations_around_the_subgoal():
    graph = SceneGraph()
    graph.sync_believed(
        frozenset({("at", "cucumber", "counter"), ("openable", "cabinet")}),
        step=1,
        source="planner",
    )
    graph.put(
        "obs:eef", "eef_at(agent) = [0.10, 0.00, 1.10]", ("agent",), 7, "observed"
    )
    nodes = {"agent", "cucumber", "counter"}
    assert "(at cucumber counter)" in graph.slice(nodes, now=5, tau=5)
    recent = graph.slice(nodes, now=7, tau=5)
    assert (
        "eef_at(agent) = [0.10, 0.00, 1.10]" in recent
        and "(at cucumber counter)" not in recent
    )
    assert any("(openable cabinet)" in r for r in graph.full())


def test_the_templates_and_domain_are_frozen():
    config = BE.method_config("hsp_plan")
    assert config["prompts_sha256"] == hsp_plan.templates_sha256(lb.HSP_TEMPLATES)
    assert config["params"] == HspParams().config()
    for key in hsp_plan.TEMPLATE_KEYS:
        assert key in lb.HSP_TEMPLATES
    assert set(lb.HSP_TEMPLATES["gloss"]) - {"complete-task"} == set(
        hsp_plan.pddl.parse_domain(lb.hsp_domain()).actions
    )


def test_the_planner_reads_the_corpus_through_the_agent(tmp_path):
    """The planner's file reads are handed to the agent and the same call continues."""
    senior = Scripted(
        [
            [
                (
                    "read_text_file",
                    {"path": "task-specific/PickPlaceCounterToCabinet_s0.json"},
                ),
                ("list_dir", {"path": "global"}),
            ],
            f"text:{VALID_PROBLEM}",
        ],
        name="gpt6",
    )
    worker = Scripted(
        [*START, "rldx_skill", "text:[SUBGOAL DONE] lifted", "move_to"],
        name="qwen",
        default="move_to",
    )
    model = _model(tmp_path, worker, senior)
    _, responses = drive(model, World(), 6, params=tool_defs(*AGENT_TOOLS))
    reads = responses[2]
    assert reads.parts[0] == TextPart(PLANNER_LABEL)
    assert [p.tool_name for p in reads.parts[1:]] == ["read_text_file", "list_dir"]
    # The next request continues the same call on the conversation that now holds the reads.
    assert any(
        "(task-specific/PickPlaceCounterToCabinet_s0.json)" in r
        for r in _returns(senior.seen[1], "read_text_file")
    )
    assert "2 more round(s) of reads" in note_of(senior.seen[1])
    sen = _calls(tmp_path, "senior")
    assert [(r["reason"], r["planner_round"], r["reads"]) for r in sen] == [
        ("hsp_plan", 0, 2),
        ("hsp_plan", 1, 0),
    ]
    # The reads are no executor step: sub-goal 1 starts after them and takes one step.
    assert model.requests == 6 and model.worker_steps == 5
    assert [(m["why"], m["steps"]) for m in _marks(tmp_path, "subgoal_end")] == [
        ("achieved", 1)
    ]
    check = _check(tmp_path)
    assert check["ok"], check["problems"]
    assert check["counts"]["baseline"]["read_rounds"] == 1
    assert check["counts"]["senior_calls"] == 2


def test_the_read_budget_bounds_a_planning_round(tmp_path):
    senior = Scripted(
        [], name="gpt6", default=("read_text_file", {"path": "global/GLOBAL_MEMORY.md"})
    )
    worker = Scripted([*START], name="qwen", default="move_to")
    drive(_model(tmp_path, worker, senior), World(), 8, params=tool_defs(*AGENT_TOOLS))
    sen = _calls(tmp_path, "senior")
    assert [(r["reason"], r["planner_round"], r["reads"]) for r in sen] == [
        ("hsp_plan", 0, 1),
        ("hsp_plan", 1, 1),
        ("hsp_plan", 2, 1),
        ("hsp_plan", 3, 0),  # no reads left: its read call is not executed
        ("hsp_revise", 0, 0),
        ("hsp_revise", 0, 0),
    ]
    assert "No file reads remain" in note_of(senior.seen[3])
    assert _marks(tmp_path, "subgoals")[0]["verified"] is False
    check = _check(tmp_path)
    assert check["ok"], check["problems"]
    edited = [
        dict(r, reads=1) if r.get("planner_round") == 3 else r
        for r in rows(tmp_path / "escalation.jsonl")
    ]
    path = tmp_path / "edited.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in edited))
    assert "exceeds planner_read_rounds" in " ".join(
        BE.check(path, _expected())["problems"]
    )


def test_a_death_on_a_model_call_still_replays(tmp_path):
    def boom(messages):
        raise ModelHTTPError(status_code=500, model_name="gpt6", body="boom")

    senior = Scripted([f"text:{VALID_PROBLEM}", boom], name="gpt6")
    worker = Scripted([*START, "text:[SUBGOAL FAILED] no cucumber"], name="qwen")
    with pytest.raises(ModelHTTPError):
        drive(_model(tmp_path, worker, senior), World(), 6)
    last = rows(tmp_path / "escalation.jsonl")[-1]
    assert (
        last["role"] == "senior" and last["reason"] == "hsp_replan" and "error" in last
    )
    check = _check(tmp_path)
    assert check["ok"], check["problems"]
    assert check["counts"]["baseline"]["died"] is True
    # What came before the death must still agree.
    genuine = rows(tmp_path / "escalation.jsonl")
    path = tmp_path / "edited.jsonl"
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in genuine if r.get("hsp_plan") != "verify")
    )
    assert not BE.check(path, _expected())["ok"]


def test_query_errors_are_no_invalid_actions(tmp_path):
    """A missed file read or a perception miss is a query result; an act tool's error is an invalid action."""
    senior = Scripted([], name="gpt6", default=f"text:{VALID_PROBLEM}")
    worker = Scripted(
        [
            *START,
            ("read_text_file", {"path": "task-specific/missing.md"}),
            ("back_project_batch", {"pixels": [[1, 2]], "note": "missing"}),
            "move_to",
        ],
        name="qwen",
        default="move_to",
    )
    drive(_model(tmp_path, worker, senior), World(error_at=(2,)), 8)
    ends = _marks(tmp_path, "subgoal_end")
    assert [(m["why"], m["steps"]) for m in ends] == [("invalid_action", 4)]
    assert ends[0]["detail"].startswith("move_to:")
    check = _check(tmp_path)
    assert check["ok"], check["problems"]


def test_a_plan_cut_by_the_planner_timeout_replays(tmp_path):
    import asyncio

    def cancelled(messages):
        raise asyncio.CancelledError

    senior = Scripted([f"text:{VALID_PROBLEM}", cancelled], name="gpt6")
    worker = Scripted([*START, "text:[SUBGOAL FAILED] no cucumber"], name="qwen")
    with pytest.raises(asyncio.CancelledError):
        drive(_model(tmp_path, worker, senior), World(), 6)
    last = rows(tmp_path / "escalation.jsonl")[-1]
    assert (
        last["role"] == "senior"
        and last["reason"] == "hsp_replan"
        and last["cancelled"] is True
    )
    check = _check(tmp_path)
    assert check["ok"], check["problems"]
    cut = [r for r in rows(tmp_path / "escalation.jsonl") if not r.get("cancelled")]
    path = tmp_path / "cut.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in cut))
    assert not BE.check(path, _expected())["ok"]
    assert BE.check(path, _expected(), timed_out=True)["ok"]
