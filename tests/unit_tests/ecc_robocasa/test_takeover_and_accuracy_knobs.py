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

"""Unit tests for per-arm takeover (K:M), worker-side s3 corrections, and adaptive Qwen thinking."""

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
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.usage import RequestUsage

from rpent.planner.escalation import EscalationModel
from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import final_test as FT
from scripts.ecc_robocasa import hybrid_episode as HE


class _FakeModel(Model):
    def __init__(self, name: str, replies: list[ModelResponse]) -> None:
        self._name = name
        self._replies = list(replies)
        self.seen_messages: list[list] = []
        self.seen_settings: list[dict] = []

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def system(self) -> str:
        return "fake"

    async def request(self, messages, model_settings, model_request_parameters):
        self.seen_messages.append(messages)
        self.seen_settings.append(dict(model_settings or {}))
        return self._replies.pop(0)


def _resp(name: str, tool: str = "view_env_state", text: str = "ok") -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(text), ToolCallPart(tool_name=tool, args="{}")],
        model_name=name,
        usage=RequestUsage(input_tokens=100, output_tokens=20),
    )


def test_worker_corrections_injected_statically_on_first_request(tmp_path):
    worker = _FakeModel(
        "qwen3.6-35b-a3b-nvfp4",
        [_resp("qwen3.6-35b-a3b-nvfp4"), _resp("qwen3.6-35b-a3b-nvfp4")],
    )
    senior = _FakeModel("gpt-6-astra", [])
    log = tmp_path / "escalation.jsonl"
    esc = EscalationModel(
        worker,
        senior,
        plan=False,
        checkin=12,
        corrections="- verify gripper closed before lifting",
        worker_corrections=True,
        log_path=log,
    )
    req1 = [ModelRequest(parts=[UserPromptPart("Solve OpenDrawer")])]
    asyncio.run(esc.request(req1, None, ModelRequestParameters()))
    req2 = [
        ModelRequest(parts=[UserPromptPart("Solve OpenDrawer")]),
        _resp("qwen3.6-35b-a3b-nvfp4"),
        ModelRequest(
            parts=[ToolReturnPart(tool_name="view_env_state", content='{"ok": true}')]
        ),
    ]
    asyncio.run(esc.request(req2, None, ModelRequestParameters()))

    # Both turns receive the exact same static prefix note on messages[0]
    for seen in worker.seen_messages:
        texts = [p.content for p in seen[0].parts if isinstance(p, UserPromptPart)]
        assert any("verify gripper closed before lifting" in t for t in texts)
    # Config row records worker_corrections=True
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert rows[0]["config"]["worker_corrections"] is True


def test_worker_adaptive_think_triggers_selectively_and_preserves_cache(tmp_path):
    worker = _FakeModel(
        "qwen3.6-35b-a3b-nvfp4",
        [_resp("qwen3.6-35b-a3b-nvfp4") for _ in range(4)],
    )
    senior = _FakeModel("gpt-6-astra", [_resp("gpt-6-astra", text="plan step 1")])
    log = tmp_path / "escalation.jsonl"
    esc = EscalationModel(
        worker,
        senior,
        plan=True,
        checkin=12,
        worker_adaptive_think=True,
        log_path=log,
    )
    base_settings = {"max_tokens": 8192, "extra_body": {"enable_thinking": False}}

    # Turn 1: worker normal initial turn -> thinking OFF, preserve_thinking ON
    m1 = [ModelRequest(parts=[UserPromptPart("Start")])]
    asyncio.run(esc.request(m1, base_settings, ModelRequestParameters()))
    assert worker.seen_settings[0]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True}
    }

    # Turn 2: senior plan turn (triggered by read_text_file + view_env_state)
    m2 = [
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name="read_text_file", content="{}"),
                ToolReturnPart(tool_name="view_env_state", content="{}"),
            ]
        )
    ]
    asyncio.run(esc.request(m2, base_settings, ModelRequestParameters()))

    # Turn 3: worker right after senior plan (post_senior) -> thinking ON!
    m3 = [
        ModelRequest(
            parts=[ToolReturnPart(tool_name="view_env_state", content='{"ok": true}')]
        )
    ]
    asyncio.run(esc.request(m3, base_settings, ModelRequestParameters()))
    assert worker.seen_settings[1]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True}
    }

    # Turn 4: worker after normal success -> thinking OFF
    m4 = [
        ModelRequest(
            parts=[ToolReturnPart(tool_name="navigate_to", content='{"ok": true}')]
        )
    ]
    asyncio.run(esc.request(m4, base_settings, ModelRequestParameters()))
    assert (
        worker.seen_settings[2]["extra_body"]["chat_template_kwargs"]["enable_thinking"]
        is False
    )

    # Turn 5: worker after capped rldx_skill without grasp -> thinking ON!
    m5 = [
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="rldx_skill",
                    content='{"ok": true, "status": "cap", "grasped_now": false}',
                )
            ]
        )
    ]
    asyncio.run(esc.request(m5, base_settings, ModelRequestParameters()))
    assert (
        worker.seen_settings[3]["extra_body"]["chat_template_kwargs"]["enable_thinking"]
        is True
    )

    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert rows[0]["config"]["worker_adaptive_think"] is True
    think_reasons = [
        r.get("worker_thinking") for r in rows if r.get("role") == "worker"
    ]
    assert think_reasons == [None, "post_senior", None, "rldx_cap"]


def test_check_escalation_accepts_expected_takeover_and_handback(tmp_path):
    log = tmp_path / "escalation.jsonl"
    cfg = {
        "worker": {"model": "openai-chat:qwen3.6-35b-a3b-nvfp4"},
        "senior": {"model": "openai:gpt-6-astra", "max_share": 0.34},
    }
    exp = HE.expected_routing(
        cfg,
        HE.Rule(plan=False, checkin=2, errors=2),
        takeover=4,
        max_takeovers=2,
        worker_corrections=True,
        adaptive_think=True,
    )
    rows = [
        {
            "config": {
                "worker": "qwen3.6-35b-a3b-nvfp4",
                "senior": "gpt-6-astra",
                "plan": False,
                "checkin": 2,
                "errors": 2,
                "max_share": 0.34,
                "max_vetoes": 3,
                "corrections_chars": 0,
                "corrections_sha256": None,
                "senior_max_images": None,
                "plan_memory_chars": 0,
                "takeover": 4,
                "max_takeovers": 2,
                "worker_corrections": True,
                "worker_adaptive_think": True,
            }
        },
        {
            "request": 1,
            "role": "worker",
            "reason": None,
            "model": "qwen3.6-35b-a3b-nvfp4",
        },
        {
            "request": 2,
            "role": "worker",
            "reason": None,
            "model": "qwen3.6-35b-a3b-nvfp4",
        },
        {"request": 3, "role": "senior", "reason": "checkin", "model": "gpt-6-astra"},
        {"request": 3, "takeover": 1, "after": "checkin"},
        {"request": 4, "role": "senior", "reason": "control", "model": "gpt-6-astra"},
        {"request": 5, "role": "senior", "reason": "control", "model": "gpt-6-astra"},
        {"request": 5, "hand_back": 1},
        {
            "request": 6,
            "role": "worker",
            "reason": None,
            "model": "qwen3.6-35b-a3b-nvfp4",
        },
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    chk = HE.check_escalation(log, exp)
    assert chk["ok"], chk["problems"]
    assert chk["counts"]["senior_by_reason"]["control"] == 2

    # Same log MUST fail when takeover is expected off
    exp_off = HE.expected_routing(cfg, HE.Rule(plan=False, checkin=2, errors=2))
    chk_off = HE.check_escalation(log, exp_off)
    assert not chk_off["ok"]


def test_final_test_validation_and_env_plumbing_for_new_knobs(tmp_path):
    base = {
        "planner": "hybrid",
        "memory": "s1",
        "rule": "fixed",
        "plan": True,
        "checkin": 12,
        "errors": 2,
    }
    FT.validate_arm("tk", {**base, "takeover": 8, "max_takeovers": 2})
    FT.validate_arm("wc", {**base, "corrections": "s3", "worker_corrections": True})
    FT.validate_arm("at", {**base, "adaptive_think": True})
    with pytest.raises(ValueError, match="requires corrections='s3'"):
        FT.validate_arm("bad_wc", {**base, "worker_corrections": True})
    with pytest.raises(ValueError, match="positive integer"):
        FT.validate_arm("bad_mt", {**base, "takeover": 8, "max_takeovers": 0})
    with pytest.raises(ValueError, match="requires takeover > 0"):
        FT.validate_arm("bad_mt2", {**base, "max_takeovers": 2})

    s3_file = tmp_path / "OpenDrawer.md"
    s3_file.write_text("- keep gripper level\n")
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
            "env": {
                "ECC_RC_RLDX_LAZY_RENDER": "1",
                "ECC_RC_EPISODE_VIDEO": "0",
                "ECC_RC_HISTORY_IMAGE_BLOCK": "20",
            },
        },
        "final_test": {
            "arms": {
                "combo": {
                    **base,
                    "takeover": 8,
                    "max_takeovers": 2,
                    "corrections": "s3",
                    "worker_corrections": True,
                    "adaptive_think": True,
                }
            }
        },
    }
    inputs = {
        "memory": {"s1": {"snapshot": str(tmp_path)}},
        "corrections": {
            "OpenDrawer": {
                "sha256": "abc",
                "bytes": 21,
                "chars": 20,
                "text_sha256": "def",
                "snapshot": str(s3_file),
            }
        },
    }
    ep = C.Endpoint(gpu=0, port=29961, slots=8, name="gpu0_29961")
    job = C.Job(
        job_id="combo__OpenDrawer_s1_r1",
        task="OpenDrawer",
        split="atomic",
        seed=1,
        order=0,
        meta={"arm": "combo"},
    )
    knobs = FT.resolve_knobs(
        cfg,
        inputs,
        job,
        {"atomic": 1800, "composite_seen": 3600, "composite_unseen": 3600},
    )
    env = FT.cell_env(cfg, job, 1, ep, knobs, parent={})
    assert env["ECC_RC_TAKEOVER"] == "8"
    assert env["ECC_RC_MAX_TAKEOVERS"] == "2"
    assert env["ECC_RC_WORKER_CORRECTIONS"] == "1"
    assert env["ECC_RC_ADAPTIVE_THINK"] == "1"


def test_real_wrapper_takeover_log_passes_check_escalation(tmp_path):
    """End-to-end: feed a real EscalationModel takeover+hand_back log into HE.check_escalation."""
    worker = _FakeModel(
        "qwen3.6-35b-a3b-nvfp4",
        [_resp("qwen3.6-35b-a3b-nvfp4") for _ in range(4)],
    )
    senior = _FakeModel(
        "gpt-6-astra",
        [
            _resp("gpt-6-astra", text="[TAKE CONTROL] taking over to rescue grasp"),
            _resp("gpt-6-astra", text="control step 1"),
            _resp("gpt-6-astra", text="[HAND BACK] grasped cleanly, worker resume"),
        ],
    )
    log = tmp_path / "escalation.jsonl"
    esc = EscalationModel(
        worker,
        senior,
        plan=False,
        checkin=2,
        errors=2,
        max_share=0.5,
        takeover=4,
        max_takeovers=2,
        log_path=log,
    )
    msg = [ModelRequest(parts=[UserPromptPart("go")])]
    for _ in range(6):
        asyncio.run(esc.request(msg, None, ModelRequestParameters()))

    cfg = {
        "worker": {"model": "openai-chat:qwen3.6-35b-a3b-nvfp4"},
        "senior": {"model": "openai:gpt-6-astra", "max_share": 0.5},
    }
    exp = HE.expected_routing(
        cfg, HE.Rule(plan=False, checkin=2, errors=2), takeover=4, max_takeovers=2
    )
    chk = HE.check_escalation(log, exp)
    assert chk["ok"], chk["problems"]
    assert chk["counts"]["senior_by_reason"]["control"] == 2
    assert chk["counts"]["senior_by_reason"]["checkin"] == 1


def test_take_control_negation_on_later_line_does_not_trigger(tmp_path):
    worker = _FakeModel(
        "qwen3.6-35b-a3b-nvfp4", [_resp("qwen3.6-35b-a3b-nvfp4") for _ in range(3)]
    )
    senior = _FakeModel(
        "gpt-6-astra",
        [_resp("gpt-6-astra", text="Worker is on track.\nNo need to [TAKE CONTROL].")],
    )
    esc = EscalationModel(
        worker,
        senior,
        plan=False,
        checkin=1,
        max_share=1.0,
        takeover=3,
        log_path=tmp_path / "e.jsonl",
    )
    msg = [ModelRequest(parts=[UserPromptPart("go")])]
    asyncio.run(esc.request(msg, None, ModelRequestParameters()))
    asyncio.run(esc.request(msg, None, ModelRequestParameters()))
    assert esc.takeovers == 0 and esc.control_left == 0
