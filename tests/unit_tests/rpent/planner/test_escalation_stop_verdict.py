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

"""The stop verdict: from the N-th check-in on, the senior is asked whether the episode is still worth continuing.

Covers both direct finish(status='failure') and the real RPent two-step protocol
(write_text_file failure audit -> dedicated senior stop_finish turn -> finish),
including saturated max_share bypass, text-only fallback, chained second audit
writes capped at 2, failed write results, mind changes, takeover interaction,
structured classifier precision on real payloads, and env-var parsing.
"""

import json

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from rpent.planner.escalation import (
    MAX_STOP_FINISH_TURNS,
    TAKE_CONTROL,
    EscalationModel,
    _is_failure_audit_write,
    escalation_from_env,
)
from tests.unit_tests.rpent.planner.test_escalation import (
    READY,
    ask,
    build,
    call,
    result,
)

MARK = "judge whether the task can still be completed"
FINISH_MARK = "completing your stop verdict"


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _failure_audit(
    text="There has been no task progress; I am ending this attempt as a failure.",
    payload=None,
):
    data = payload or {
        "task": "OpenDrawer",
        "seed": 1,
        "status": "failure",
        "success": False,
    }
    return ModelResponse(
        parts=[
            TextPart(text),
            ToolCallPart(
                "write_text_file",
                {"path": "memory/audit.json", "content": json.dumps(data)},
            ),
        ]
    )


def _success_audit():
    payload = json.dumps(
        {"task": "OpenDrawer", "seed": 1, "status": "success", "success": True}
    )
    return ModelResponse(
        parts=[
            TextPart("The task is already complete; saving success audit."),
            ToolCallPart(
                "write_text_file", {"path": "memory/audit.json", "content": payload}
            ),
        ]
    )


def test_off_by_default_the_checkin_note_is_unchanged():
    model, _, senior = build(
        lambda m: call("move_to"), lambda m: call("segment"), plan=False, checkin=1
    )
    for _ in range(6):
        ask(model, READY)
    assert senior.notes and all(MARK not in note for note in senior.notes)


def test_verdict_is_asked_from_the_nth_checkin_on_and_numbers_the_review():
    model, _, senior = build(
        lambda m: call("move_to"),
        lambda m: call("segment"),
        plan=False,
        checkin=1,
        max_share=1.0,
        stop_verdict=2,
    )
    for _ in range(6):
        ask(model, READY)
    assert len(senior.notes) == 3
    assert MARK not in senior.notes[0]
    assert MARK in senior.notes[1] and "review number 2" in senior.notes[1]
    assert MARK in senior.notes[2] and "review number 3" in senior.notes[2]


def test_audit_write_before_nth_checkin_or_on_non_checkin_turns_gets_no_followup():
    """When stop_verdict=2, an audit write at check-in 1 (or on plan/giveup) must not schedule stop_finish."""
    turns = iter([_failure_audit(), _failure_audit()])
    model, worker, senior = build(
        lambda m: call("move_to"),
        lambda m: next(turns),
        plan=True,
        checkin=1,
        max_share=1.0,
        stop_verdict=2,
    )
    ask(model, READY)  # req 1: plan -> failure audit (not a checkin)
    assert model.stop_finish_left == 0
    ask(model, READY)  # req 2: worker
    ask(model, READY)  # req 3: checkin 1 (< stop_verdict=2) -> failure audit
    assert model.stop_finish_left == 0
    assert len(worker.notes) == 1
    ask(model, READY)  # req 4: must go to worker, not stop_finish
    assert len(worker.notes) == 2 and len(senior.notes) == 2


def test_other_senior_turns_never_carry_the_verdict():
    model, _, senior = build(
        lambda m: call("finish", status="failure", summary="stuck"),
        lambda m: call("segment"),
        plan=True,
        checkin=50,
        stop_verdict=1,
    )
    ask(model, READY)  # plan
    ask(model, READY)  # worker proposes to give up -> give-up review
    assert len(senior.notes) == 2 and all(MARK not in note for note in senior.notes)


def test_a_senior_finish_at_the_verdict_ends_the_episode_and_is_logged(tmp_path):
    log = tmp_path / "escalation.jsonl"
    model, worker, _ = build(
        lambda m: call("move_to"),
        lambda m: call("finish", status="failure", summary="object lost"),
        plan=False,
        checkin=1,
        max_share=1.0,
        stop_verdict=1,
        log_path=log,
    )
    ask(model, READY)
    reply = ask(model, READY)
    assert reply.parts[0].tool_name == "finish" and len(worker.notes) == 1
    rows = _rows(log)
    assert rows[1] == {"stop_verdict_from_checkin": 1}
    assert {
        "request": 2,
        "stop_verdict": 1,
        "stopped": True,
        "stopped_by": "senior",
        "audit_written": False,
    } in rows


def test_a_continuing_verdict_is_logged_as_not_stopped(tmp_path):
    log = tmp_path / "escalation.jsonl"
    model, _, _ = build(
        lambda m: call("move_to"),
        lambda m: call("segment"),
        plan=False,
        checkin=1,
        max_share=1.0,
        stop_verdict=1,
        log_path=log,
    )
    ask(model, READY)
    ask(model, READY)
    assert {
        "request": 2,
        "stop_verdict": 1,
        "stopped": False,
        "stopped_by": None,
        "audit_written": False,
    } in _rows(log)


def test_two_step_failure_audit_grants_senior_finish_turn(tmp_path):
    log = tmp_path / "escalation.jsonl"
    turns = iter(
        [_failure_audit(), call("finish", status="failure", summary="unrecoverable")]
    )
    model, _, senior = build(
        lambda m: call("move_to"),
        lambda m: next(turns),
        plan=False,
        checkin=2,
        max_share=0.5,
        stop_verdict=1,
        log_path=log,
    )
    ask(model, READY)
    ask(model, READY)
    r3 = ask(model, READY)
    assert any(
        isinstance(p, ToolCallPart) and p.tool_name == "write_text_file"
        for p in r3.parts
    )
    r4 = ask(model, READY + [result("write_text_file", {"ok": True}, 3)])
    assert r4.parts[0].tool_name == "finish"
    assert FINISH_MARK in senior.notes[-1]
    assert "audit write completed" in senior.notes[-1]
    assert "control turn" not in senior.notes[-1]
    assert (
        model.takeovers == 0 and model.control_left == 0 and model.stop_finish_left == 0
    )
    rows = _rows(log)
    assert {
        "request": 3,
        "stop_verdict": 1,
        "stopped": False,
        "stopped_by": None,
        "audit_written": True,
    } in rows
    assert {
        "request": 4,
        "stop_finish": 1,
        "stopped": True,
        "stopped_by": "senior",
        "audit_written": False,
    } in rows


def test_failed_write_result_is_reported_in_stop_finish_note():
    turns = iter(
        [_failure_audit(), call("finish", status="failure", summary="disk full")]
    )
    model, _, senior = build(
        lambda m: call("move_to"),
        lambda m: next(turns),
        plan=False,
        checkin=1,
        max_share=1.0,
        stop_verdict=1,
    )
    ask(model, READY)
    ask(model, READY)
    ask(model, READY + [result("write_text_file", {"error": "permission denied"}, 3)])
    assert "write_text_file call returned an error" in senior.notes[-1]
    assert "audit write completed" not in senior.notes[-1]


def test_stop_finish_bypasses_saturated_max_share_and_handles_mind_change(tmp_path):
    log = tmp_path / "escalation.jsonl"
    turns = iter([call("segment"), _failure_audit(), call("move_to")])
    model, worker, senior = build(
        lambda m: call("move_to"),
        lambda m: next(turns),
        plan=True,
        checkin=3,
        max_share=0.25,
        stop_verdict=1,
        log_path=log,
    )
    assert ask(model, READY).parts[0].tool_name == "segment"
    for _ in range(3):
        assert ask(model, READY).parts[0].tool_name == "move_to"
    ask(model, READY)  # req 5 checkin -> failure audit
    assert model.senior_requests >= model.max_share * (model.requests + 1)
    r6 = ask(model, READY)  # req 6 stop_finish -> senior changes mind
    assert r6.parts[0].tool_name == "move_to"
    assert len(senior.notes) == 3 and FINISH_MARK in senior.notes[2]
    assert model.stop_finish_left == 0
    ask(model, READY)  # req 7 -> worker (no infinite loop)
    assert len(worker.notes) == 4 and len(senior.notes) == 3
    rows = _rows(log)
    assert {
        "request": 6,
        "stop_finish": 1,
        "stopped": False,
        "stopped_by": None,
        "audit_written": False,
    } in rows


def test_text_only_stop_finish_instructs_worker_and_logs_worker_stop(tmp_path):
    log = tmp_path / "escalation.jsonl"
    worker_turns = iter(
        [call("move_to"), call("finish", status="failure", summary="senior ended")]
    )
    senior_turns = iter(
        [
            _failure_audit(),
            ModelResponse(parts=[TextPart("Audit saved; stopping now.")]),
        ]
    )
    model, worker, _ = build(
        lambda m: next(worker_turns),
        lambda m: next(senior_turns),
        plan=False,
        checkin=1,
        max_share=1.0,
        stop_verdict=1,
        log_path=log,
    )
    ask(model, READY)  # req 1 worker
    ask(model, READY)  # req 2 senior audit
    r3 = ask(model, READY)  # req 3 stop_finish text-only -> worker fallback
    assert any(
        isinstance(p, ToolCallPart) and p.tool_name == "finish" for p in r3.parts
    )
    assert "Call finish(status='failure') now" in worker.notes[-1]
    assert {
        "request": 3,
        "stop_finish": 1,
        "stopped": True,
        "stopped_by": "worker",
        "audit_written": False,
    } in _rows(log)


def test_second_audit_write_on_stop_finish_gets_one_more_turn_then_caps_at_two(
    tmp_path,
):
    log = tmp_path / "escalation.jsonl"
    assert MAX_STOP_FINISH_TURNS == 2
    senior_turns = iter([_failure_audit(), _failure_audit(), _failure_audit()])
    model, worker, senior = build(
        lambda m: call("move_to"),
        lambda m: next(senior_turns),
        plan=False,
        checkin=1,
        max_share=1.0,
        stop_verdict=1,
        log_path=log,
    )
    ask(model, READY)  # req 1 worker
    ask(model, READY)  # req 2 checkin -> audit #1 (stop_finish_left=2)
    assert model.stop_finish_left == 2
    ask(model, READY)  # req 3 stop_finish #1 -> audit #2 (stop_finish_left=1)
    assert model.stop_finish_left == 1
    ask(model, READY)  # req 4 stop_finish #2 -> audit #3 (capped -> stop_finish_left=0)
    assert model.stop_finish_left == 0
    ask(model, READY)  # req 5 must return to worker
    assert len(worker.notes) == 2 and len(senior.notes) == 3
    rows = _rows(log)
    assert {
        "request": 3,
        "stop_finish": 1,
        "stopped": False,
        "stopped_by": None,
        "audit_written": True,
    } in rows
    assert {
        "request": 4,
        "stop_finish": 1,
        "stopped": False,
        "stopped_by": None,
        "audit_written": False,
    } in rows


def test_api_error_on_stop_finish_raises_and_preserves_pending_flag():
    def senior_reply(messages):
        if len(messages) == len(READY):
            return _failure_audit()
        raise RuntimeError("transient gateway error")

    model, _, _ = build(
        lambda m: call("move_to"),
        senior_reply,
        plan=False,
        checkin=1,
        max_share=1.0,
        stop_verdict=1,
    )
    ask(model, READY)
    ask(model, READY)
    assert model.stop_finish_left == 2
    with pytest.raises(RuntimeError, match="transient gateway error"):
        ask(model, READY + [result("write_text_file", {"ok": True}, 3)])
    assert model.stop_finish_left == 2


def test_takeover_marker_does_not_fire_alongside_stop_verdict_audit():
    turns = iter(
        [
            _failure_audit(text=f"{TAKE_CONTROL} Stopping after failure audit."),
            call("finish", status="failure", summary="done"),
        ]
    )
    model, _, _ = build(
        lambda m: call("move_to"),
        lambda m: next(turns),
        plan=False,
        checkin=1,
        max_share=1.0,
        takeover=3,
        stop_verdict=1,
    )
    ask(model, READY)
    ask(model, READY)
    assert (
        model.takeovers == 0 and model.control_left == 0 and model.stop_finish_left == 2
    )


def test_classifier_precision_on_real_style_payloads():
    # Negated prose with a non-failure progress JSON must NOT trigger
    negated = ModelResponse(
        parts=[
            TextPart("Do not end the episode yet; this is not a failure."),
            ToolCallPart(
                "write_text_file",
                {
                    "path": "memory/note.json",
                    "content": json.dumps(
                        {
                            "robocasa_terminated": False,
                            "terminated": False,
                            "task_progress": {"placed": False},
                        }
                    ),
                },
            ),
        ]
    )
    assert not _is_failure_audit_write(negated)
    # Success audit must NOT trigger
    assert not _is_failure_audit_write(_success_audit())
    # Mixed tools (audit + motion) must NOT trigger
    mixed = ModelResponse(
        parts=[
            ToolCallPart(
                "write_text_file",
                {"path": "a.json", "content": json.dumps({"status": "failure"})},
            ),
            ToolCallPart("move_to", {"x": 0.1}),
        ]
    )
    assert not _is_failure_audit_write(mixed)
    # Two writes where second is failure audit MUST trigger
    two_writes = ModelResponse(
        parts=[
            ToolCallPart(
                "write_text_file", {"path": "notes.md", "content": "plain text note"}
            ),
            ToolCallPart(
                "write_text_file",
                {"path": "audit.json", "content": json.dumps({"outcome": "failure"})},
            ),
        ]
    )
    assert _is_failure_audit_write(two_writes)
    # Explicit success: false MUST trigger
    assert _is_failure_audit_write(
        _failure_audit(payload={"task": "KettleBoiling", "success": False})
    )


def test_escalation_from_env_parses_stop_verdict_including_empty(monkeypatch, tmp_path):
    monkeypatch.setenv("RPENT_ESCALATION", "1")
    monkeypatch.setenv("RPENT_ESCALATION_MODEL", "openai:gpt-6-astra")
    monkeypatch.setenv("RPENT_ESCALATION_KEY_ENV", "TEST_SENIOR_KEY")
    monkeypatch.setenv("TEST_SENIOR_KEY", "dummy-key")
    worker = FunctionModel(lambda m, i: call("move_to"), model_name="worker")

    monkeypatch.setenv("RPENT_ESCALATION_STOP_VERDICT", "")
    m0 = escalation_from_env(
        worker, output_dir=tmp_path / "r0", reasoning_effort="none"
    )
    assert isinstance(m0, EscalationModel) and m0.stop_verdict == 0

    monkeypatch.setenv("RPENT_ESCALATION_STOP_VERDICT", "2")
    m2 = escalation_from_env(
        worker, output_dir=tmp_path / "r2", reasoning_effort="none"
    )
    assert isinstance(m2, EscalationModel) and m2.stop_verdict == 2


def test_negative_start_is_rejected():
    with pytest.raises(ValueError):
        build(lambda m: call("move_to"), lambda m: call("segment"), stop_verdict=-1)


def test_config_row_is_unchanged_when_off(tmp_path):
    log = tmp_path / "escalation.jsonl"
    build(lambda m: call("move_to"), lambda m: call("segment"), log_path=log)
    rows = _rows(log)
    assert len(rows) == 1 and "stop_verdict" not in json.dumps(rows[0])
