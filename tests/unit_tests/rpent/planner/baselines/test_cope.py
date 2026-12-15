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

"""COPE baseline on the RoboCasa worker/senior pair: a scripted episode through the real wrapper.

The worker answers its 4 parallel samples and its gate from a script per step;
the senior answers the selections. One episode walks every decision path: a
gate pick, a gate 0, an unparsable gate reply, a gate API error, a rescued
single-quoted reply, a selection out of range, a selection after a tool
error, a step whose samples all failed and a step without candidates. Its log
must pass the evidence check, and edited logs must not.
"""

from __future__ import annotations

import asyncio
import json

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
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel

from rpent.planner import cope, spec_steps, spec_verify
from rpent.planner.baselines import baseline_model
from scripts.ecc_robocasa import baseline_evidence as BE
from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import cope_evidence as CE
from tests.unit_tests.rpent.planner.baselines.world import (
    AGENT_TOOLS,
    TASK,
    World,
    drive,
    note_of,
    rows,
    tool_defs,
)

FINISH = ("finish", {"status": "success", "summary": "the cucumber is in the cabinet"})


class Worker:
    """The worker: each step's 4 samples (in launch order) and its gate reply, from a script.

    ``steps`` lists per step ``(samples, gate)``: ``samples`` 4 items (a tool name,
    ``(name, args)``, ``"text:..."`` or an exception), ``gate`` the gate's reply text
    or an exception (None: the step has no gate). A request whose newest note is
    ``fallback`` is the worker's own request after every sample failed.
    """

    def __init__(self, steps, fallback=None):
        self.steps = list(steps)
        self.samples: list = []
        self.gate = None
        self.fallback = list(fallback or [])
        self.gate_requests: list = []
        self.model = FunctionModel(self._reply, model_name="qwen3.6-27b")

    def _reply(self, messages, info: AgentInfo) -> ModelResponse:
        note = note_of(messages)
        if note.startswith("[gate]"):
            self.gate_requests.append((list(messages), info))
            item, self.gate = self.gate, None
            if isinstance(item, Exception):
                raise item
            return ModelResponse(parts=[TextPart(item)])
        if not self.samples and not self.steps:
            return _response(self.fallback.pop(0) if self.fallback else FINISH)
        if not self.samples:
            samples, self.gate = self.steps.pop(0)
            self.samples = list(samples)
            if not self.samples:  # the worker's own request (all samples failed)
                return _response(self.fallback.pop(0))
        item = self.samples.pop(0)
        if isinstance(item, Exception):
            raise item
        return _response(item)


def _response(item) -> ModelResponse:
    if isinstance(item, str) and item.startswith("text:"):
        return ModelResponse(parts=[TextPart(item[5:])])
    calls = item if isinstance(item, list) else [item]
    parts = [TextPart("rationale for " + str(calls[0]))]
    for call in calls:
        name, args = (call, {}) if isinstance(call, str) else call
        parts.append(ToolCallPart(name, dict(args)))
    return ModelResponse(parts=parts)


class Senior:
    """GPT-6: answers each selection request with the next code (or a text reply)."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.seen: list = []
        self.model = FunctionModel(self._reply, model_name="gpt-6-astra")

    def _reply(self, messages, info: AgentInfo) -> ModelResponse:
        self.seen.append((list(messages), info))
        answer = self.answers.pop(0)
        if answer.startswith("text:"):
            return ModelResponse(parts=[TextPart(answer[5:])])
        return ModelResponse(
            parts=[TextPart("checked"), ToolCallPart("choose_draft", {"code": answer})]
        )


def _model(tmp_path, worker, senior, gate_retry="wrapper", senior_max_images=40):
    return cope.CopeModel(
        worker.model,
        senior.model,
        spec=cope.cope_spec(gate_retry),
        worker_settings={"extra_body": {"enable_thinking": False}},
        senior_settings={"openai_reasoning_effort": "high"},
        log_path=tmp_path / "escalation.jsonl",
        task=TASK,
        senior_max_images=senior_max_images,
    )


def _expected(gate_retry="wrapper"):
    return BE.expected_for(
        "cope",
        worker="qwen3.6-27b",
        senior="gpt-6-astra",
        task=TASK,
        senior_effort="high",
        senior_max_images=40,
        gate_retry=gate_retry,
    )


NAV = ("navigate_to", {"xy": [1.2, -1.6]})
NAV2 = ("navigate_to", {"xy": [2.5, 0.4]})
MOVE = ("move_to", {"xyz": [0.6, -0.9, 1.0]})
MOVE2 = ("move_to", {"xyz": [0.6, -0.5, 1.2]})
GRASP = ("rldx_skill", {"prompt": "pick the cucumber"})
READ = ("read_text_file", {"path": "task-specific/PickPlaceCounterToCabinet.md"})
LOOK = ("view_env_state", {"step": 0})
BOOM = ModelHTTPError(status_code=500, model_name="qwen3.6-27b", body="gateway")

STEPS = [
    # 1: one draft (4/4); the gate picks candidate 1 -> GATE, no GPT-6
    ([READ, READ, READ, READ], '{"selection": 1, "reason": "read the task memory"}'),
    # 2: drafts A (look, samples 0,1) and B (navigate, 2,3); the gate says 0 -> GPT-6 picks B
    ([LOOK, LOOK, NAV, NAV], 'none is safe: {"selection": 0, "reason": "unclear"}'),
    # 3: unparsable gate reply -> GPT-6 names a code not offered, then A after the tool error
    ([MOVE, MOVE2, MOVE, MOVE], "I would go with the second candidate."),
    # 4: the gate's request fails -> gate_error -> GPT-6 answers without choose_draft: FALLBACK (A)
    ([MOVE2, MOVE2, MOVE, NAV2], BOOM),
    # 5: single-quoted reason: rescued selection 2 -> GATE (sample 1)
    ([NAV2, MOVE, MOVE, MOVE], """{"selection": 2, "reason": 'it's safe'}"""),
    # 6: selection out of range -> GPT-6 selects A
    ([MOVE, MOVE, "text:thinking", MOVE2], '{"selection": "7"}'),
    # 7: every sample fails -> the worker's own request (fallback), no gate, no GPT-6
    ([BOOM, BOOM, BOOM, BOOM], None),
    # 8: no candidate (all text): the first sample runs, no gate, no GPT-6 -> the run ends
]


def _episode(tmp_path, *, gate_retry="wrapper"):
    worker = Worker(STEPS, fallback=[GRASP])
    senior = Senior(["B", "Z", "A", "text:I would rather look again", "A"])
    model = _model(tmp_path, worker, senior, gate_retry)
    messages, responses = drive(
        model, World(success_at=99), 7, params=tool_defs(*AGENT_TOOLS)
    )
    return model, worker, senior, messages, responses


def _steps(tmp_path):
    return [r["spec"] for r in rows(tmp_path / "escalation.jsonl") if "cope_step" in r]


def test_every_decision_path_and_its_evidence(tmp_path):
    model, worker, senior, _, responses = _episode(tmp_path)
    steps = _steps(tmp_path)
    assert [s["path"] for s in steps] == [
        "gate_pick",
        "gate_zero",
        "gate_unparsable",
        "gate_error",
        "gate_pick",
        "gate_out_of_range",
        "no_candidates",
    ]
    assert [s["verdict"] for s in steps] == [
        "GATE",
        "SELECT",
        "SELECT",
        "FALLBACK",
        "GATE",
        "SELECT",
        "NO_DRAFTS",
    ]
    # What ran: the picked candidate's own sample, every call of it.
    ran = [
        [p.tool_name for p in r.parts if isinstance(p, ToolCallPart)] for r in responses
    ]
    assert ran == [
        ["read_text_file"],
        ["navigate_to"],
        ["move_to"],
        ["move_to"],
        ["move_to"],
        ["move_to"],
        ["rldx_skill"],
    ]
    assert steps[4]["gate"]["parse"] == "rescued" and steps[4]["taken"]["sample"] == 1
    assert steps[2]["choice_errors"] and steps[2]["code"] == "A"
    assert steps[6]["fallback"] == "worker_request"
    # GPT-6 only on the gate's other paths: 5 selection requests (one after a tool error).
    log = rows(tmp_path / "escalation.jsonl")
    seniors = [r for r in log if r.get("role") == "senior"]
    assert [(r["request"], r["reason"], r.get("attempt")) for r in seniors] == [
        (2, "select", None),
        (3, "select", None),
        (3, "select", 2),
        (4, "select", None),
        (6, "select", None),
    ]
    # Every model call has its own row in the escalation schema.
    samples = [r for r in log if r.get("reason") == "cope_sample"]
    gates = [r for r in log if r.get("role") == "gate"]
    assert len(samples) == 28 and all(r["role"] == "worker" for r in samples)
    assert [r["request"] for r in gates] == [1, 2, 3, 4, 5, 6]
    assert "error" in gates[3] and all(
        "input_tokens" in g for i, g in enumerate(gates) if i != 3
    )
    fallback = [r for r in log if r.get("reason") == "fallback"]
    assert [(r["request"], r["role"]) for r in fallback] == [(7, "worker")]
    assert all("request" not in r for r in log if "cope_step" in r)
    # The config row: qg4's spec, the gate template, the senior's effort and image cap.
    config = log[0]["config"]
    assert config["spec"]["mode"] == "qg4" and config["spec"]["gate_retry"] == "wrapper"
    assert config["gate_template_sha256"] == (
        "d0a5e4555a1caa4169c496f860646cad20c6888ba62ca86bc4ea30c213d125f5"
    )
    check = BE.check(tmp_path / "escalation.jsonl", _expected())
    assert check["ok"], check["problems"]
    summary = check["counts"]["baseline"]
    assert summary["by_path"] == {
        "gate_pick": 2,
        "gate_zero": 1,
        "gate_unparsable": 1,
        "gate_out_of_range": 1,
        "gate_error": 1,
        "no_candidates": 1,
    }
    assert check["counts"]["senior_calls"] == 5 and check["counts"]["gate_calls"] == 5
    assert check["counts"]["gate_errors"] == 1
    # Usage: the samples, the gates and the fallback are the worker's (Qwen's) calls.
    usage = C.usage_from_escalation(tmp_path / "escalation.jsonl")
    assert usage["senior_calls"] == 5
    assert usage["worker_calls"] == 24 + 5 + 1  # samples that returned, gates, fallback


def test_the_requests_each_model_sees(tmp_path):
    model, worker, senior, _, _ = _episode(tmp_path)
    # The gate: the samples' request plus the gate message, without tools or a tool choice.
    messages, info = worker.gate_requests[0]
    message = note_of(messages)
    assert message.startswith(spec_steps.GATE_HEADER)
    assert "Candidate 1: rationale for" in message and "Candidate 4:" in message
    assert info.function_tools == [] and "tool_choice" not in (
        info.model_settings or {}
    )
    assert info.model_settings["extra_body"] == {"enable_thinking": False}
    # GPT-6: choose_draft (A-D) only, required, the qg4 window header after the gate's pick.
    messages, info = senior.seen[0]
    assert [t.name for t in info.function_tools] == ["choose_draft"]
    enum = info.function_tools[0].parameters_json_schema["properties"]["code"]["enum"]
    assert enum == ["A", "B", "C", "D"]
    assert info.model_settings["tool_choice"] == "required"
    assert info.model_settings["openai_reasoning_effort"] == "high"
    assert "extra_body" not in info.model_settings
    note = note_of(messages)
    assert note.startswith(spec_steps.SELECT_ROLE)
    assert spec_steps.QG4_SELECT_HEADER in note and spec_steps.SELECT_FOOTER in note
    # The tool error after a code not offered, without "or act as usual".
    retry = senior.seen[2][0]
    error = retry[-1].parts[0].content
    assert error.startswith("Code 'Z' was not offered.") and "act as usual" not in error


def test_the_first_selection_of_an_episode_has_the_no_calls_line(tmp_path):
    worker = Worker([([LOOK, NAV, NAV, LOOK], '{"selection": 0}')])
    senior = Senior(["A"])
    drive(_model(tmp_path, worker, senior), World(), 1)
    assert spec_steps.SELECT_FIRST in note_of(senior.seen[0][0])


def test_tampered_logs_are_mismatches(tmp_path):
    _episode(tmp_path)
    genuine = rows(tmp_path / "escalation.jsonl")
    assert BE.check(tmp_path / "escalation.jsonl", _expected())["ok"]

    def problems(edited):
        path = tmp_path / "edited.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in edited))
        result = BE.check(path, _expected())
        assert not result["ok"]
        return " ".join(result["problems"])

    # a gate row removed
    first_gate = next(i for i, r in enumerate(genuine) if r.get("role") == "gate")
    assert "gate rows" in problems(genuine[:first_gate] + genuine[first_gate + 1 :])
    # GPT-6 asked on a gate pick
    extra = dict(next(r for r in genuine if r.get("role") == "senior"), request=1)
    assert "GPT-6 rows" in problems(genuine + [extra])
    # the gate's selection edited: the path no longer follows from it
    edited = [json.loads(json.dumps(r)) if "cope_step" in r else r for r in genuine]
    step1 = next(r for r in edited if r.get("cope_step") == 1)
    step1["spec"]["gate"]["selection"] = 0
    assert "path gate_pick" in problems(edited)
    # a sample row's tokens edited
    tokens = [
        dict(r, input_tokens=1)
        if r.get("reason") == "cope_sample" and r["request"] == 2 and r["sample"] == 0
        else r
        for r in genuine
    ]
    assert "tokens disagree" in problems(tokens)
    # another gate template, or another retry setting
    config = [
        {"config": {**r["config"], "gate_template_sha256": "0" * 64}}
        if "config" in r
        else r
        for r in genuine
    ]
    assert "gate_template_sha256" in problems(config)
    assert not BE.check(tmp_path / "escalation.jsonl", _expected("none"))["ok"]


def test_a_cancelled_step_replays(tmp_path):
    """The planner timeout during the gate: the gate's cancelled row, the step's ERROR row, the end."""

    def cancelled(*_):
        raise asyncio.CancelledError

    class Cancel(Exception):
        pass

    worker = Worker(
        [([READ, READ, READ, READ], '{"selection": 1}'), ([LOOK] * 4, None)]
    )
    original = worker._reply

    def reply(messages, info):
        if note_of(messages).startswith("[gate]") and worker.gate is None:
            raise asyncio.CancelledError
        return original(messages, info)

    worker.model = FunctionModel(reply, model_name="qwen3.6-27b")
    senior = Senior([])
    with pytest.raises(asyncio.CancelledError):
        drive(_model(tmp_path, worker, senior), World(), 3)
    log = rows(tmp_path / "escalation.jsonl")
    assert log[-2]["role"] == "gate" and log[-2]["cancelled"] is True
    assert log[-1]["spec"]["verdict"] == "ERROR"
    check = BE.check(tmp_path / "escalation.jsonl", _expected())
    assert check["ok"], check["problems"]


def test_the_senior_keeps_its_newest_images(tmp_path):
    worker = Worker([([LOOK, NAV, NAV, LOOK], '{"selection": 0}')])
    senior = Senior(["A"])
    model = _model(tmp_path, worker, senior, senior_max_images=2)
    png = BinaryContent(data=b"\x89PNG\r\n\x1a\nx", media_type="image/png")
    messages = [
        ModelRequest(parts=[UserPromptPart("task"), UserPromptPart([png, png, png])]),
    ]
    asyncio.run(model.request(messages, None, ModelRequestParameters()))
    sent = senior.seen[0][0]
    images = [
        x
        for m in sent
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, list)
        for x in p.content
        if isinstance(x, BinaryContent)
    ]
    assert len(images) == 2
    # The worker's samples and gate see every image.
    assert (
        len(
            [
                x
                for m in worker.gate_requests[0][0]
                if isinstance(m, ModelRequest)
                for p in m.parts
                if isinstance(p, UserPromptPart) and isinstance(p.content, list)
                for x in p.content
            ]
        )
        == 3
    )


def test_the_switch_needs_the_gate_retry(tmp_path, monkeypatch):
    worker, senior = Worker([]), Senior([])

    def build():
        return baseline_model(
            "cope",
            worker.model,
            senior.model,
            worker_settings={},
            senior_settings={"openai_reasoning_effort": "high"},
            log_path=tmp_path / "escalation.jsonl",
            task=TASK,
            senior_max_images=40,
        )

    monkeypatch.delenv("RPENT_COPE_GATE_RETRY", raising=False)
    with pytest.raises(ValueError, match="RPENT_COPE_GATE_RETRY"):
        build()
    monkeypatch.setenv("RPENT_COPE_GATE_RETRY", "sometimes")
    with pytest.raises(ValueError, match="RPENT_COPE_GATE_RETRY"):
        build()
    monkeypatch.setenv("RPENT_COPE_GATE_RETRY", "wrapper")
    model = build()
    assert isinstance(model, cope.CopeModel) and model.spec.gate_retry == "wrapper"


def test_the_evidence_mirrors_the_runtime_settings():
    assert CE.spec_config(CE.QG4, choice_enum="fixed", gate_retry="wrapper") == (
        cope.cope_spec("wrapper").as_row()
    )
    assert CE.gate_template_sha256() == spec_steps.gate_template_sha256()
    assert CE.GATE_REPLY_CHARS == spec_steps.GATE_REPLY_CHARS
    assert CE.SPEC_CHOICE_ERRORS == spec_verify.MAX_CHOICE_ERRORS
    assert CE.ACT_TOOLS == BE_ACT_TOOLS


BE_ACT_TOOLS = __import__("robots.robocasa.baselines", fromlist=["ACT_TOOLS"]).ACT_TOOLS
