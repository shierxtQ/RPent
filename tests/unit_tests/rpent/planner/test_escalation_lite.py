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

"""The lightweight BRACE / HSP-Plan triggers of the escalation wrapper (default off)."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel

from rpent.planner import escalation as E
from rpent.planner.escalation import EscalationModel, escalation_from_env


class Recorder:
    def __init__(self, tool):
        self.tool = tool
        self.notes: list[str] = []

    def __call__(self, messages, info: AgentInfo) -> ModelResponse:
        self.notes.append(
            " ".join(
                p.content
                for p in messages[-1].parts
                if isinstance(p, UserPromptPart) and isinstance(p.content, str)
            )
        )
        return ModelResponse(parts=[ToolCallPart(self.tool, {})])


def build(tmp_path=None, **kwargs):
    worker, senior = Recorder("move_to"), Recorder("segment")
    model = EscalationModel(
        FunctionModel(worker, model_name="worker"),
        FunctionModel(senior, model_name="senior"),
        log_path=tmp_path / "escalation.jsonl" if tmp_path else None,
        **kwargs,
    )
    return model, worker, senior


def ask(model, messages):
    return asyncio.run(model.request(messages, None, ModelRequestParameters()))


def ret(name, payload, index):
    return ModelRequest(
        parts=[ToolReturnPart(name, [json.dumps(payload)], tool_call_id=f"c{index}")]
    )


def act(name, pos, index):
    """An act's result: its state capture records the command (``log.command.action``)."""
    return ret(
        name,
        {"state": {"robot0_eef_pos": pos}, "log": {"command": {"action": name}}},
        index,
    )


def view(pos, index, after="rldx_skill"):
    """``view_env_state`` re-reporting an earlier act's step (its log names that act)."""
    return ret(
        "view_env_state",
        {"state": {"robot0_eef_pos": pos}, "log": {"command": {"action": after}}},
        index,
    )


START = [ModelRequest.user_text_prompt("start")]
READY = START + [
    ret("view_env_state", {"step": 0}, 1),
    ret("read_text_file", {"path": "memory/MEMORY.md"}, 2),
]


def frames(*xs, tool="rldx_skill", start=3):
    return [act(tool, [x, 0.0, 1.0], start + i) for i, x in enumerate(xs)]


def _planned(**kwargs):
    model, worker, senior = build(max_share=1.0, **kwargs)
    model.planned = True
    return model, worker, senior


def _rows(tmp_path):
    return [
        json.loads(line)
        for line in (tmp_path / "escalation.jsonl").read_text().splitlines()
    ]


def test_first_frame_stall_needs_four_act_frames_within_a_centimetre(tmp_path):
    model, worker, senior = _planned(stall="first_frame")
    # Three still frames are not a window; RoboCasa's VLA calls count (no motion-tool list).
    assert ask(model, READY + frames(0.5, 0.5, 0.5)).parts[0].tool_name == "move_to"
    model, worker, senior = _planned(stall="first_frame", tmp_path=tmp_path)
    stalled = READY + frames(0.5, 0.501, 0.502, 0.503)
    assert ask(model, stalled).parts[0].tool_name == "segment"
    assert "barely moved" in senior.notes[0]
    senior_row = next(r for r in _rows(tmp_path) if r.get("role") == "senior")
    assert senior_row["reason"] == "stall"
    assert senior_row["seen"] == {"frames": 4, "max_disp_m": 0.003}
    # Reviewed results do not trigger again.
    assert ask(model, stalled).parts[0].tool_name == "move_to"


def test_first_frame_window_is_measured_from_its_first_frame():
    # 4 mm steps: 12 mm from the first frame (no stall), within 6 mm of the centre
    # (the default centre rule, on its motion tools, would call it a stall).
    drift = frames(0.5, 0.504, 0.508, 0.512, tool="move_to")
    model, _, _ = _planned(stall="first_frame")
    assert ask(model, READY + drift).parts[0].tool_name == "move_to"
    model, _, _ = _planned()
    assert ask(model, READY + drift).parts[0].tool_name == "segment"


def test_view_env_state_re_reports_are_not_stall_frames():
    model, _, _ = _planned(stall="first_frame")
    looked = (
        READY + frames(0.5, 0.5) + [view([0.5, 0.0, 1.0], 9), view([0.5, 0.0, 1.0], 10)]
    )
    assert ask(model, looked).parts[0].tool_name == "move_to"


def test_stall_off_never_fires_and_the_default_keeps_the_centre_rule():
    still = READY + frames(0.5, 0.5, 0.5, 0.5, tool="move_to")
    model, _, _ = _planned(stall="off")
    assert ask(model, still).parts[0].tool_name == "move_to"
    model, _, _ = _planned()
    assert ask(model, still).parts[0].tool_name == "segment"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


def test_time_replan_fires_at_the_next_request_after_the_interval(
    tmp_path, monkeypatch
):
    clock = Clock()
    monkeypatch.setattr(E, "time", clock)
    model, worker, senior = build(
        tmp_path,
        time_replan_s=900.0,
        checkin=10**9,
        errors=10**9,
        max_vetoes=0,
        max_share=1.0,
        stall="off",
    )
    assert ask(model, START).parts[0].tool_name == "move_to"
    assert ask(model, READY).parts[0].tool_name == "segment"  # the plan turn
    clock.now = 1899.0
    assert ask(model, READY).parts[0].tool_name == "move_to"
    clock.now = 1950.5  # due at 1900: checked at this request
    assert ask(model, READY).parts[0].tool_name == "segment"
    assert "scheduled replanning time" in senior.notes[-1]
    clock.now = 2849.0  # next = 1950.5 + 900 = 2850.5
    assert ask(model, READY).parts[0].tool_name == "move_to"
    clock.now = 2851.0
    assert ask(model, READY).parts[0].tool_name == "segment"
    rows = [r for r in _rows(tmp_path) if r.get("role") == "senior"]
    assert [r["reason"] for r in rows] == ["plan", "time_replan", "time_replan"]
    assert rows[1]["seen"] == {"elapsed_s": 950.5, "due_s": 900.0, "interval_s": 900.0}
    assert rows[2]["seen"] == {
        "elapsed_s": 1851.0,
        "due_s": 1850.5,
        "interval_s": 900.0,
    }
    assert model.time_replans == 2
    config = _rows(tmp_path)[0]["config"]
    assert (config["time_replan_s"], config["stall"], config["max_vetoes"]) == (
        900.0,
        "off",
        0,
    )


def test_time_replan_waits_for_the_plan_turn(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(E, "time", clock)
    model, _, senior = build(time_replan_s=10.0, max_share=1.0)
    clock.now = 2000.0  # due long ago, but the plan turn comes first
    assert ask(model, READY).parts[0].tool_name == "segment"
    assert "overall strategy" in senior.notes[-1]
    assert ask(model, READY).parts[0].tool_name == "segment"
    assert "scheduled replanning time" in senior.notes[-1]


def test_no_veto_with_max_vetoes_zero():
    model, worker, senior = build(max_vetoes=0, max_share=1.0)
    model.planned = True
    model.wrapped = FunctionModel(
        lambda m, i: ModelResponse(
            parts=[ToolCallPart("finish", {"status": "failure", "summary": "x"})]
        ),
        model_name="worker",
    )
    assert ask(model, READY).parts[0].tool_name == "finish"
    assert model.vetoes == 0


def test_default_rows_do_not_name_the_lite_settings(tmp_path):
    build(tmp_path)
    config = _rows(tmp_path)[0]["config"]
    assert not {"stall", "time_replan_s"} & set(config)


@pytest.mark.parametrize(
    "kwargs",
    [{"stall": "centre"}, {"time_replan_s": 0}, {"time_replan_s": float("inf")}],
)
def test_invalid_lite_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        build(**kwargs)


def _env(monkeypatch, **extra):
    for name, value in {
        "RPENT_ESCALATION": "1",
        "RPENT_ESCALATION_MODEL": "openai:gpt-6-astra",
        "RPENT_ESCALATION_BASE_URL": "http://127.0.0.1:9/v1",
        "RPENT_ESCALATION_KEY_ENV": "FAKE_SENIOR_KEY",
        "FAKE_SENIOR_KEY": "fake",
        **extra,
    }.items():
        monkeypatch.setenv(name, value)
    for name in (
        "RPENT_BASELINE",
        "RPENT_ESCALATION_STALL",
        "RPENT_ESCALATION_TIME_REPLAN_S",
        "RPENT_ESCALATION_MAX_VETOES",
        "RPENT_ESCALATION_PLAN_FILES",
        "RPENT_CLOUD_CORRECTIONS",
    ):
        if name not in extra:
            monkeypatch.delenv(name, raising=False)


def _worker():
    return FunctionModel(
        lambda m, i: ModelResponse(parts=[ToolCallPart("view_env_state", {})]),
        model_name="qwen3.8-27b",
    )


def test_environment_switches_reach_the_wrapper(tmp_path, monkeypatch):
    _env(
        monkeypatch,
        RPENT_ESCALATION_STALL="first_frame",
        RPENT_ESCALATION_TIME_REPLAN_S="1800.0",
        RPENT_ESCALATION_MAX_VETOES="1",
        RPENT_ESCALATION_MAX_SHARE="1.0",
    )
    model = escalation_from_env(_worker(), output_dir=tmp_path, reasoning_effort="none")
    assert (model.stall, model.time_replan_s, model.max_vetoes, model.max_share) == (
        "first_frame",
        1800.0,
        1,
        1.0,
    )
    assert model.worker_settings == {"extra_body": {"enable_thinking": False}}


@pytest.mark.parametrize(
    "name,value",
    [
        ("RPENT_ESCALATION_STALL", "sometimes"),
        ("RPENT_ESCALATION_TIME_REPLAN_S", "soon"),
        ("RPENT_ESCALATION_MAX_VETOES", "-1"),
    ],
)
def test_bad_environment_switches_are_refused(tmp_path, monkeypatch, name, value):
    _env(monkeypatch, **{name: value})
    with pytest.raises(ValueError):
        escalation_from_env(_worker(), output_dir=tmp_path, reasoning_effort="none")


@pytest.mark.parametrize(
    "name,value",
    [
        ("RPENT_ESCALATION_STALL", "first_frame"),
        ("RPENT_ESCALATION_TIME_REPLAN_S", "900"),
        ("RPENT_ESCALATION_MAX_VETOES", "0"),
    ],
)
def test_a_baseline_refuses_the_lite_switches(tmp_path, monkeypatch, name, value):
    _env(monkeypatch, RPENT_BASELINE="hsp_plan", **{name: value})
    with pytest.raises(ValueError, match="RPENT_BASELINE replaces"):
        escalation_from_env(_worker(), output_dir=tmp_path, reasoning_effort="none")


def test_worker_settings_switch_off_qwen_thinking_only_at_effort_none():
    assert E.worker_settings_for(_worker(), "none") == {
        "extra_body": {"enable_thinking": False}
    }
    assert E.worker_settings_for(_worker(), "low") == {}
    other = FunctionModel(lambda m, i: ModelResponse(parts=[]), model_name="glm-5.2")
    assert E.worker_settings_for(other, "none") == {}
