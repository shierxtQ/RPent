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

"""RouteLLM's routing hook: the placeholder refuses; the plumbing routes and logs a test decision."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters

from rpent.planner import routellm
from rpent.planner.routellm import (
    RouterContext,
    RouterDecision,
    RouterModel,
    RouterSpecRequired,
)
from scripts.ecc_robocasa import baseline_evidence as BE
from scripts.ecc_robocasa import common as C
from tests.unit_tests.rpent.planner.baselines.world import (
    AGENT_TOOLS,
    START,
    TASK,
    TASK_LANGUAGE,
    Scripted,
    World,
    drive,
    note_of,
    rows,
    tool_defs,
)


def test_the_placeholder_refuses():
    with pytest.raises(RouterSpecRequired, match="not specified"):
        asyncio.run(routellm.placeholder_decision(None))  # type: ignore[arg-type]


def test_the_factory_refuses_until_a_spec_is_implemented(tmp_path, monkeypatch):
    worker, senior = Scripted([], name="qwen"), Scripted([], name="gpt6")

    def build():
        return routellm.router_model(
            worker.model,
            senior.model,
            worker_settings={},
            senior_settings={},
            log_path=tmp_path / "escalation.jsonl",
            task=TASK,
        )

    monkeypatch.delenv(routellm.SPEC_ENV, raising=False)
    with pytest.raises(RouterSpecRequired, match="RPENT_ROUTER_SPEC"):
        build()
    spec = tmp_path / "router.json"
    monkeypatch.setenv(routellm.SPEC_ENV, str(spec))
    with pytest.raises(RouterSpecRequired, match="does not exist"):
        build()
    spec.write_text("not json")
    with pytest.raises(RouterSpecRequired, match="not JSON"):
        build()
    spec.write_text(json.dumps({"decision": "placeholder"}))
    with pytest.raises(RouterSpecRequired, match="placeholder"):
        build()
    spec.write_text(json.dumps({"decision": "leader_threshold", "threshold": 0.5}))
    with pytest.raises(RouterSpecRequired, match="leader_threshold"):
        build()
    assert not (tmp_path / "escalation.jsonl").exists()


async def _every_third_to_the_senior(ctx: RouterContext) -> RouterDecision:
    """A test decision: ask the router (the worker's model), route every 3rd request to the senior."""
    reply = await ctx.ask(
        [ModelRequest(parts=[UserPromptPart("route this request: strong or weak?")])]
    )
    text = "".join(p.content for p in reply.parts if isinstance(p, TextPart))
    route = "senior" if ctx.request % 3 == 0 else "worker"
    return RouterDecision(
        route=route, hold=2 if route == "senior" else 1, info={"router": text}
    )


def test_the_plumbing_routes_and_logs(tmp_path):
    worker = Scripted(
        [*START, "text:weak", "navigate_to", "text:weak", "move_to"],
        name="qwen3.6-27b",
        default="move_to",
    )
    # The router's requests go to the worker's model: its script interleaves them.
    worker.items = [
        "text:weak",  # router, request 1
        START[0],
        "text:weak",  # router, request 2
        START[1],
        "text:strong",  # router, request 3 -> the senior answers 3 and 4
        "text:weak",  # router, request 5
        "move_to",
    ]
    senior = Scripted([], name="gpt-6-astra", default="rldx_skill")
    model = RouterModel(
        worker.model,
        senior.model,
        decide=_every_third_to_the_senior,
        decision="test_every_third",
        spec_sha256="0" * 64,
        senior_settings={"openai_reasoning_effort": "high"},
        log_path=tmp_path / "escalation.jsonl",
        task=TASK,
        senior_max_images=40,
    )
    _, responses = drive(model, World(), 5, params=tool_defs(*AGENT_TOOLS))
    log = rows(tmp_path / "escalation.jsonl")
    decisions = [r for r in log if r.get("routellm") == "decision"]
    assert [(d["at"], d["route"], d["fresh"]) for d in decisions] == [
        (1, "worker", True),
        (2, "worker", True),
        (3, "senior", True),
        (4, "senior", False),
        (5, "worker", True),
    ]
    calls = [(r["request"], r["role"], r["reason"]) for r in log if "request" in r]
    assert calls == [
        (1, "router", "router"),
        (1, "worker", "routed"),
        (2, "router", "router"),
        (2, "worker", "routed"),
        (3, "router", "router"),
        (3, "senior", "routed"),
        (4, "senior", "routed"),
        (5, "router", "router"),
        (5, "worker", "routed"),
    ]
    # The routed senior request is the agent's request with every tool.
    assert senior.tools[0] == list(AGENT_TOOLS)
    assert "route this request" in note_of(worker.seen[0])
    want = BE.expected_for(
        "routellm",
        worker="qwen3.6-27b",
        senior="gpt-6-astra",
        task=TASK,
        senior_effort="high",
        senior_max_images=40,
        router_spec_sha256="0" * 64,
        router_decision="test_every_third",
    )
    check = BE.check(tmp_path / "escalation.jsonl", want)
    assert check["ok"], check["problems"]
    assert check["counts"]["router_calls"] == 4 and check["counts"]["senior_calls"] == 2
    assert check["counts"]["baseline"]["by_route"] == {"worker": 3, "senior": 2}
    # Router calls are the worker's model: priced and counted as Qwen's.
    usage = C.usage_from_escalation(tmp_path / "escalation.jsonl")
    assert (usage["worker_calls"], usage["senior_calls"]) == (7, 2)
    # A routed call without its decision, or a router call on a held decision: mismatches.
    for edited in (
        [r for r in log if not (r.get("routellm") and r.get("at") == 2)],
        log
        + [
            {"request": 4, "role": "router", "reason": "router", "model": "qwen3.6-27b"}
        ],
    ):
        path = tmp_path / "edited.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in edited))
        assert not BE.check(path, want)["ok"]


def test_a_decision_must_name_a_route():
    with pytest.raises(ValueError, match="route"):
        RouterDecision(route="gpt5")
    with pytest.raises(ValueError, match="hold"):
        RouterDecision(route="worker", hold=0)


def test_the_router_call_offers_no_tools(tmp_path):
    worker = Scripted(["text:weak", "move_to"], name="qwen3.6-27b")
    senior = Scripted([], name="gpt-6-astra")
    model = RouterModel(
        worker.model,
        senior.model,
        decide=_every_third_to_the_senior,
        decision="t",
        spec_sha256=None,
        log_path=tmp_path / "escalation.jsonl",
    )
    asyncio.run(
        model.request(
            [ModelRequest(parts=[UserPromptPart("task")])],
            None,
            tool_defs("move_to"),
        )
    )
    assert worker.tools == [[], ["move_to"]]
    assert isinstance(
        ModelRequestParameters(allow_text_output=True), ModelRequestParameters
    )


# -- llm_router_v1: the shared design ------------------------------------------------------


class Settings(Scripted):
    """A scripted model that also records each request's model settings."""

    def _reply(self, messages, info):
        self.settings.append(dict(info.model_settings or {}))
        return super()._reply(messages, info)


def _boom(messages):
    raise RuntimeError("HTTP 500 from the router endpoint (retries spent)")


def _design_spec(tmp_path, monkeypatch, tau=3, **extra):
    spec = tmp_path / "router.json"
    spec.write_text(
        json.dumps(
            {
                "decision": "llm_router_v1",
                "tau": tau,
                "prompt_sha256": routellm.router_template_sha256(),
                **extra,
            }
        )
    )
    monkeypatch.setenv(routellm.SPEC_ENV, str(spec))
    return spec


def test_the_router_template_is_frozen():
    # PORT_SPEC_ROBOCASA.md freezes this sha256; a prompt or format edit must change it there too.
    assert routellm.router_template_sha256() == (
        "1d1afcc9258dd8ce665bfce00e5cc9b1f60d64a494cbe8bf0641ea44d7a6dbfc"
    )
    assert routellm.ROUTER_PROMPT.startswith(
        "You are a router for a robot-manipulation agent."
    )
    assert routellm.ROUTER_PROMPT.endswith("5 = almost surely wrong.")


@pytest.mark.parametrize(
    "text,score",
    [("4", 4), (" 3.", 3), ("Score: 5", 5), ("2\n", 2), ("12", 1)],
)
def test_the_score_is_the_first_digit(text, score):
    assert routellm.parse_score(text) == score


@pytest.mark.parametrize("text", ["", "maybe", "0", "9", "- probably wrong"])
def test_a_reply_without_a_score_digit_is_unparsable(text):
    assert routellm.parse_score(text) is None


def test_the_router_sees_the_task_the_previous_action_and_the_newest_result():
    long = "x" * 2500
    messages = [
        ModelRequest(parts=[UserPromptPart("Task: T, split target, seed 11")]),
        ModelResponse(parts=[ToolCallPart("view_env_state", {"step": 0})]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    "view_env_state",
                    json.dumps({"step": 0, "task_language": "Open the drawer."}),
                    tool_call_id="a",
                )
            ]
        ),
        ModelResponse(
            parts=[
                TextPart("moving"),
                ToolCallPart("move_to", '{"xyz": [0.1, 0.2, 0.3]}'),
                ToolCallPart("set_gripper", {"open": True}),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart("move_to", long, tool_call_id="b"),
                RetryPromptPart("bad args", tool_name="set_gripper", tool_call_id="c"),
            ]
        ),
    ]
    view = routellm.router_view(messages, "T")
    assert view == {
        "task": "Open the drawer.",
        "action": 'move_to({"xyz":[0.1,0.2,0.3]}); set_gripper({"open":true})',
        "result": "bad args",
    }
    text = routellm.router_message(turns=2, **{**view, "result": long})
    assert text.startswith(routellm.ROUTER_PROMPT + "\n\nTask: Open the drawer.\n")
    assert "\nTurns so far: 2\n" in text
    assert text.endswith("Newest tool result: " + "x" * routellm.ROUTER_RESULT_CHARS)
    # No instruction in any result: the task's name stands in; no reply yet: no action.
    assert routellm.router_view(messages[:1], "T") == {
        "task": "T",
        "action": "(none)",
        "result": "(none)",
    }


def test_llm_router_v1_scores_routes_and_replays(tmp_path, monkeypatch):
    _design_spec(tmp_path, monkeypatch, tau=3)
    worker = Settings(
        [
            START,  # request 1: no router call
            "text:2",  # router 2 -> worker
            "navigate_to",
            "text:4",  # router 3 -> senior
            "text:I think 3",  # router 4 -> senior (text only, handed to the worker)
            "move_to",  # request 4, after the senior's guidance
            "text:maybe",  # router 5: unparsable -> 1 -> worker
            "move_to",
            _boom,  # router 6: error -> 1 -> worker
            "rldx_skill",
        ],
        name="qwen3.8-27b",
    )
    senior = Settings(["rldx_skill", "text:approach from the left"], name="gpt-6-astra")
    model = routellm.router_model(
        worker.model,
        senior.model,
        worker_settings={"extra_body": {"enable_thinking": False}},
        senior_settings={"openai_reasoning_effort": "high"},
        log_path=tmp_path / "escalation.jsonl",
        task=TASK,
        senior_max_images=40,
    )
    messages, responses = drive(model, World(), 6, params=tool_defs(*AGENT_TOOLS))
    log = rows(tmp_path / "escalation.jsonl")
    config = log[0]["config"]
    assert (config["decision"], config["tau"], config["prompt_sha256"]) == (
        "llm_router_v1",
        3,
        routellm.router_template_sha256(),
    )
    decisions = [r for r in log if r.get("routellm") == "decision"]
    assert [(d["at"], d["route"]) for d in decisions] == [
        (1, "worker"),
        (2, "worker"),
        (3, "senior"),
        (4, "senior"),
        (5, "worker"),
        (6, "worker"),
    ]
    assert [(d["info"].get("score"), d["info"].get("parse")) for d in decisions] == [
        (None, None),
        (2, "ok"),
        (4, "ok"),
        (3, "ok"),
        (1, "unparsable"),
        (1, "error"),
    ]
    calls = [(r["request"], r["role"], r["reason"]) for r in log if "request" in r]
    assert calls == [
        (1, "worker", "routed"),
        (2, "router", "router"),
        (2, "worker", "routed"),
        (3, "router", "router"),
        (3, "senior", "routed"),
        (4, "router", "router"),
        (4, "senior", "routed"),
        (4, "worker", "after_routed"),
        (5, "router", "router"),
        (5, "worker", "routed"),
        (6, "router", "router"),
        (6, "worker", "routed"),
    ]
    router_rows = [r for r in log if r.get("role") == "router"]
    assert [r.get("score") for r in router_rows] == [2, 4, 3, 1, None]
    assert "HTTP 500" in router_rows[-1]["error"]
    # A router call is one user message (no tools), max_tokens 4 with thinking off.
    router_seen = [worker.seen[i] for i in (1, 3, 4, 6, 8)]
    assert all(len(seen) == 1 for seen in router_seen)
    for i in (1, 3, 4, 6, 8):
        assert worker.tools[i] == []
        assert worker.settings[i] == {
            "max_tokens": 4,
            "extra_body": {"enable_thinking": False},
        }
    assert "max_tokens" not in worker.settings[2]
    # What the router saw before request 3: the conversation's first two turns.
    expected = routellm.router_message(
        turns=2, **routellm.router_view(messages[:5], TASK)
    )
    assert note_of(router_seen[1]) == expected
    assert (
        f"Task: {TASK_LANGUAGE}\nTurns so far: 2\nPrevious action: navigate_to({{}})"
        in expected
    )
    # The routed senior gets the design's note; its text-only reply reaches the worker.
    assert routellm.ROUTED_WHY in note_of(senior.seen[0])
    assert "approach from the left" in note_of(worker.seen[5])
    assert responses[3].parts[0].content.startswith(routellm.SENIOR_LABEL)
    want = BE.expected_for(
        "routellm",
        worker="qwen3.8-27b",
        senior="gpt-6-astra",
        task=TASK,
        senior_effort="high",
        senior_max_images=40,
        router_spec_sha256=C.sha256_file(tmp_path / "router.json"),
        router_decision="llm_router_v1",
        router_tau=3,
        router_prompt_sha256=routellm.router_template_sha256(),
    )
    check = BE.check(tmp_path / "escalation.jsonl", want)
    assert check["ok"], check["problems"]
    baseline = check["counts"]["baseline"]
    assert baseline["scores"] == {"2": 1, "4": 1, "3": 1, "1": 2}
    assert (baseline["unparsable"], baseline["router_errors"]) == (1, 1)
    assert baseline["after_routed"] == 1
    assert baseline["by_route"] == {"worker": 4, "senior": 2}
    # A decision that disagrees with its score, or a router row with another score: caught.
    for edit in (
        lambda r: r.get("routellm") == "decision" and r["at"] == 2,
        lambda r: r.get("role") == "router" and r["request"] == 3,
    ):
        edited = []
        for r in log:
            r = json.loads(json.dumps(r))
            if edit(r):
                if "routellm" in r:
                    r["info"]["score"] = 5
                else:
                    r["score"] = 2
            edited.append(r)
        path = tmp_path / "edited.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in edited))
        assert not BE.check(path, want)["ok"]


@pytest.mark.parametrize(
    "spec",
    [
        {"tau": 1},
        {"tau": 6},
        {"tau": None},
        {"tau": 3, "prompt_sha256": "0" * 64},
    ],
)
def test_a_design_spec_needs_a_calibrated_tau_and_this_template(
    tmp_path, monkeypatch, spec
):
    path = tmp_path / "router.json"
    path.write_text(
        json.dumps(
            {
                "decision": "llm_router_v1",
                "prompt_sha256": routellm.router_template_sha256(),
                **spec,
            }
        )
    )
    monkeypatch.setenv(routellm.SPEC_ENV, str(path))
    with pytest.raises(RouterSpecRequired):
        routellm.router_model(
            Scripted([], name="qwen").model,
            Scripted([], name="gpt6").model,
            worker_settings={},
            senior_settings={},
            log_path=tmp_path / "escalation.jsonl",
            task=TASK,
        )
