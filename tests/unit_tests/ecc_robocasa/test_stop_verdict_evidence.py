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

"""Evidence-replay contract tests for RPENT_ESCALATION_STOP_VERDICT in hybrid_episode.check_escalation."""

import json

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

from scripts.ecc_robocasa import hybrid_episode as HE
from tests.unit_tests.rpent.planner.test_escalation import READY, ask, build, call


def _failure_audit():
    payload = json.dumps(
        {"task": "OpenDrawer", "seed": 1, "status": "failure", "success": False}
    )
    return ModelResponse(
        parts=[
            TextPart("No progress; writing failure audit."),
            ToolCallPart(
                "write_text_file", {"path": "memory/audit.json", "content": payload}
            ),
        ]
    )


def _expected(plan=False, checkin=2, max_share=0.5, stop_verdict=0):
    out = {
        "plan": plan,
        "checkin": checkin,
        "errors": 2,
        "max_share": max_share,
        "corrections_chars": 0,
        "corrections_sha256": None,
        "worker": "worker",
        "senior": "senior",
    }
    if stop_verdict:
        out["stop_verdict"] = stop_verdict
    return out


def test_two_step_stop_verdict_and_mind_change_pass_evidence_and_count_stop_finish(
    tmp_path,
):
    log = tmp_path / "escalation.jsonl"
    turns = iter([call("segment"), _failure_audit(), call("move_to")])
    model, _, _ = build(
        lambda m: call("move_to"),
        lambda m: next(turns),
        plan=True,
        checkin=3,
        max_share=0.25,
        stop_verdict=1,
        log_path=log,
    )
    ask(model, READY)  # req 1 plan
    for _ in range(3):
        ask(model, READY)  # req 2-4 worker
    ask(model, READY)  # req 5 checkin -> failure audit
    ask(model, READY)  # req 6 stop_finish -> senior changes mind
    ask(model, READY)  # req 7 worker

    chk = HE.check_escalation(
        log, _expected(plan=True, checkin=3, max_share=0.25, stop_verdict=1)
    )
    assert chk["ok"] and chk["problems"] == [], chk
    assert chk["counts"]["senior_by_reason"]["stop_finish"] == 1
    assert set(HE.SENIOR_REASONS) == {"plan", "stall", "errors", "checkin", "giveup"}


def test_chained_two_audit_writes_pass_evidence(tmp_path):
    log = tmp_path / "escalation.jsonl"
    turns = iter(
        [
            _failure_audit(),
            _failure_audit(),
            call("finish", status="failure", summary="done"),
        ]
    )
    model, _, _ = build(
        lambda m: call("move_to"),
        lambda m: next(turns),
        plan=False,
        checkin=1,
        max_share=1.0,
        stop_verdict=1,
        log_path=log,
    )
    ask(model, READY)  # req 1 worker
    ask(model, READY)  # req 2 checkin -> audit #1
    ask(model, READY)  # req 3 stop_finish #1 -> audit #2
    ask(model, READY)  # req 4 stop_finish #2 -> finish
    chk = HE.check_escalation(
        log, _expected(plan=False, checkin=1, max_share=1.0, stop_verdict=1)
    )
    assert chk["ok"] and chk["problems"] == [], chk
    assert chk["counts"]["senior_by_reason"]["stop_finish"] == 2


def test_stop_verdict_mismatch_between_expected_and_log_is_flagged(tmp_path):
    log = tmp_path / "escalation.jsonl"
    model, _, _ = build(
        lambda m: call("move_to"),
        lambda m: call("segment"),
        plan=False,
        checkin=1,
        max_share=1.0,
        stop_verdict=2,
        log_path=log,
    )
    ask(model, READY)
    ask(model, READY)

    # Control arm expected off, but log has stop_verdict=2
    chk_ctrl = HE.check_escalation(
        log, _expected(plan=False, checkin=1, max_share=1.0, stop_verdict=0)
    )
    assert not chk_ctrl["ok"] and any(
        "stop_verdict is on" in p for p in chk_ctrl["problems"]
    )

    # Treatment arm expected N=3, but log has N=2
    chk_wrong_n = HE.check_escalation(
        log, _expected(plan=False, checkin=1, max_share=1.0, stop_verdict=3)
    )
    assert not chk_wrong_n["ok"] and any(
        "stop_verdict_from_checkin" in p for p in chk_wrong_n["problems"]
    )


def test_worker_turn_after_audit_written_is_flagged(tmp_path):
    """Converse check: if request R wrote a stop-verdict audit, request R+1 must not be a worker turn."""
    log = tmp_path / "escalation.jsonl"
    rows = [
        {
            "config": {
                "worker": "worker",
                "senior": "senior",
                "plan": False,
                "checkin": 2,
                "errors": 2,
                "max_share": 0.5,
                "max_vetoes": 3,
                "corrections_chars": 0,
                "corrections_sha256": None,
                "senior_max_images": None,
                "plan_memory_chars": 0,
                "takeover": 0,
                "max_takeovers": 4,
            }
        },
        {"stop_verdict_from_checkin": 1},
        {"request": 1, "role": "worker", "reason": None, "model": "worker"},
        {"request": 2, "role": "worker", "reason": None, "model": "worker"},
        {"request": 3, "role": "senior", "reason": "checkin", "model": "senior"},
        {"request": 3, "stop_verdict": 1, "stopped": False, "audit_written": True},
        {"request": 4, "role": "worker", "reason": None, "model": "worker"},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    chk = HE.check_escalation(
        log, _expected(plan=False, checkin=2, max_share=0.5, stop_verdict=1)
    )
    assert not chk["ok"] and any(
        "worker turn at request 4" in p for p in chk["problems"]
    )


def test_spurious_stop_finish_without_preceding_audit_is_rejected(tmp_path):
    log = tmp_path / "escalation.jsonl"
    rows = [
        {
            "config": {
                "worker": "worker",
                "senior": "senior",
                "plan": False,
                "checkin": 2,
                "errors": 2,
                "max_share": 0.5,
                "max_vetoes": 3,
                "corrections_chars": 0,
                "corrections_sha256": None,
                "senior_max_images": None,
                "plan_memory_chars": 0,
                "takeover": 0,
                "max_takeovers": 4,
            }
        },
        {"request": 1, "role": "senior", "reason": "stop_finish", "model": "senior"},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    chk = HE.check_escalation(
        log, _expected(plan=False, checkin=2, max_share=0.5, stop_verdict=0)
    )
    assert not chk["ok"] and any("stop_finish" in p for p in chk["problems"])


def test_final_test_arm_stop_verdict_validation_and_plumbing(tmp_path):
    """Per-arm stop_verdict validates strictly and flows to env + expected_routing only when > 0."""
    import pytest

    from scripts.ecc_robocasa import common as C
    from scripts.ecc_robocasa import final_test as FT

    base_arm = {
        "planner": "hybrid",
        "memory": "s1",
        "rule": "fixed",
        "plan": True,
        "checkin": 12,
        "errors": 2,
    }
    FT.validate_arm("ctrl", base_arm)
    FT.validate_arm("treat", {**base_arm, "stop_verdict": 2})
    FT.validate_arm("ctrl0", {**base_arm, "stop_verdict": 0})
    with pytest.raises(ValueError, match="nonnegative integer"):
        FT.validate_arm("bad_neg", {**base_arm, "stop_verdict": -1})
    with pytest.raises(ValueError, match="nonnegative integer"):
        FT.validate_arm("bad_bool", {**base_arm, "stop_verdict": True})
    with pytest.raises(ValueError, match="hybrid arm only"):
        FT.validate_arm(
            "bad_alone", {"planner": "gpt6", "memory": "cloud", "stop_verdict": 2}
        )

    cfg = {
        "paths": {
            "llvmpipe_index_script": "/bin/echo",
            "mesa_egl_vendor_json": "/tmp/mesa.json",
            "cuda_lib": "/usr/local/cuda/lib64",
        },
        "gpus": {"allowed": [0, 1, 2]},
        "credentials": {
            "file": "/tmp/cred",
            "worker_key_var": "WK",
            "senior_base_url_var": "SU",
            "senior_key_var": "SK",
        },
        "worker": {
            "model": "openai-chat:qwen3.6-35b-a3b-nvfp4",
            "base_url": "http://127.0.0.1:18890/v1",
            "reasoning_effort": "none",
        },
        "senior": {
            "model": "openai:gpt-6-astra",
            "reasoning_effort": "high",
            "max_share": 0.34,
            "checkin": 12,
        },
        "episode": {
            "max_turns": 100,
            "lp_threads": 8,
            "torch_cuda_arch_list": "9.0",
            "env": {"ECC_RC_RLDX_LAZY_RENDER": "1", "ECC_RC_HISTORY_IMAGE_BLOCK": "20"},
        },
        "final_test": {
            "arms": {"ctrl": base_arm, "treat": {**base_arm, "stop_verdict": 2}}
        },
    }
    inputs = {"memory": {"s1": {"snapshot": str(tmp_path)}}}
    ep = C.Endpoint(gpu=0, port=29971, slots=6, name="gpu0_29971")
    for arm_name, want_sv in (("ctrl", 0), ("treat", 2)):
        job = C.Job(
            job_id=f"{arm_name}__OpenDrawer_s1_r1",
            task="OpenDrawer",
            split="atomic",
            seed=1,
            order=0,
            meta={"arm": arm_name},
        )
        knobs = FT.resolve_knobs(
            cfg,
            inputs,
            job,
            {"atomic": 1800, "composite_seen": 3600, "composite_unseen": 3600},
        )
        env = FT.cell_env(cfg, job, 1, ep, knobs, parent={})
        exp = HE.expected_routing(
            cfg, FT.knobs_rule(knobs), stop_verdict=int(knobs.get("stop_verdict") or 0)
        )
        assert env["ECC_RC_RLDX_LAZY_RENDER"] == "1"
        assert env["ECC_RC_HISTORY_IMAGE_BLOCK"] == "20"
        if want_sv == 0:
            assert "stop_verdict" not in knobs
            assert "ECC_RC_STOP_VERDICT" not in env
            assert "stop_verdict" not in exp
        else:
            assert knobs["stop_verdict"] == 2
            assert env["ECC_RC_STOP_VERDICT"] == "2"
            assert exp["stop_verdict"] == 2
