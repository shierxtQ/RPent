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

"""``RPENT_BASELINE``: off, the escalation wrapper is built as before; on, the named method."""

from __future__ import annotations

import pytest

from rpent.planner.brace import BraceModel
from rpent.planner.cope import CopeModel
from rpent.planner.escalation import EscalationModel, escalation_from_env
from rpent.planner.hsp_plan import HspPlanModel
from rpent.planner.routellm import RouterSpecRequired
from scripts.ecc_robocasa import baseline_evidence as BE
from tests.unit_tests.rpent.planner.baselines.world import Scripted, rows

TASK = "PickPlaceCounterToCabinet"
#: The baseline variables a cell launcher may export (hybrid_cell.sh).
BASELINE_VARS = (
    "RPENT_BASELINE",
    "RPENT_BASELINE_TASK",
    "RPENT_BRACE_SLO_MS",
    "RPENT_COPE_GATE_RETRY",
    "RPENT_ROUTER_SPEC",
)


@pytest.fixture
def senior_env(monkeypatch):
    for name, value in {
        "RPENT_ESCALATION": "1",
        "RPENT_ESCALATION_MODEL": "openai:gpt-6-astra",
        "RPENT_ESCALATION_BASE_URL": "http://127.0.0.1:9/v1",
        "RPENT_ESCALATION_KEY_ENV": "FAKE_SENIOR_KEY",
        "FAKE_SENIOR_KEY": "fake",
        "RPENT_ESCALATION_REASONING_EFFORT": "high",
        "RPENT_ESCALATION_CHECKIN": "6",
        "RPENT_ESCALATION_MAX_SHARE": "0.34",
        "RPENT_ESCALATION_ERRORS": "3",
        "RPENT_ESCALATION_SENIOR_MAX_IMAGES": "40",
    }.items():
        monkeypatch.setenv(name, value)
    for name in (
        *BASELINE_VARS,
        "RPENT_CLOUD_CORRECTIONS",
        "RPENT_ESCALATION_VLA_TAKEOVER",
        "RPENT_ESCALATION_TAKEOVER",
        "RPENT_ESCALATION_PLAN_FILES",
        "RPENT_ESCALATION_PLAN",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _worker():
    return Scripted([], name="qwen3.6-27b").model


def test_off_builds_the_escalation_wrapper_unchanged(tmp_path, senior_env):
    model = escalation_from_env(_worker(), output_dir=tmp_path, reasoning_effort="none")
    assert type(model) is EscalationModel
    assert (model.checkin, model.max_share, model.errors, model.planned) == (
        6,
        0.34,
        3,
        False,
    )
    assert model.senior_max_images == 40 and model.vla_takeover is None
    assert model.worker_settings == {"extra_body": {"enable_thinking": False}}
    assert model.senior_settings == {
        "openai_reasoning_effort": "high",
        "openai_send_reasoning_ids": False,
    }
    # be214fb's config row, key for key.
    config = rows(tmp_path / "escalation.jsonl")[0]["config"]
    assert config == {
        "worker": "qwen3.6-27b",
        "senior": "gpt-6-astra",
        "plan": True,
        "checkin": 6,
        "errors": 3,
        "max_share": 0.34,
        "max_vetoes": 3,
        "corrections_chars": 0,
        "corrections_sha256": None,
        "senior_max_images": 40,
        "plan_memory_chars": 0,
        "takeover": 0,
        "max_takeovers": 4,
    }


@pytest.mark.parametrize(
    ("name", "cls", "extra"),
    [
        ("hsp_plan", HspPlanModel, {}),
        ("brace", BraceModel, {"RPENT_BRACE_SLO_MS": "33542"}),
        ("cope", CopeModel, {"RPENT_COPE_GATE_RETRY": "wrapper"}),
    ],
)
def test_on_builds_the_named_method(tmp_path, senior_env, name, cls, extra):
    senior_env.setenv("RPENT_BASELINE", name)
    senior_env.setenv("RPENT_BASELINE_TASK", TASK)
    for key, value in extra.items():
        senior_env.setenv(key, value)
    model = escalation_from_env(_worker(), output_dir=tmp_path, reasoning_effort="none")
    assert type(model) is cls
    assert model.worker_settings == {"extra_body": {"enable_thinking": False}}
    assert model.senior_settings == {
        "openai_reasoning_effort": "high",
        "openai_send_reasoning_ids": False,
    }
    assert model.senior_max_images == 40
    config = rows(tmp_path / "escalation.jsonl")[0]["config"]
    method = {
        "brace": {"slo_ms": 33542},
        "cope": {"gate_retry": "wrapper"},
    }.get(name, {})
    want = BE.expected_for(
        name,
        worker="openai-chat:qwen3.6-27b",
        senior="openai:gpt-6-astra",
        task=TASK,
        senior_effort="high",
        senior_max_images=40,
        **method,
    )
    assert BE.config_problems(config, want) == []
    assert set(config) == set(want)


def test_routellm_refuses_without_a_router_spec(tmp_path, senior_env):
    senior_env.setenv("RPENT_BASELINE", "routellm")
    senior_env.setenv("RPENT_BASELINE_TASK", TASK)
    with pytest.raises(RouterSpecRequired, match="RPENT_ROUTER_SPEC"):
        escalation_from_env(_worker(), output_dir=tmp_path, reasoning_effort="none")
    assert not (tmp_path / "escalation.jsonl").exists()


def test_refusals(tmp_path, senior_env):
    senior_env.setenv("RPENT_BASELINE", "hsp_plan")
    with pytest.raises(ValueError, match="RPENT_BASELINE_TASK"):
        escalation_from_env(
            _worker(), output_dir=tmp_path / "a", reasoning_effort="none"
        )
    senior_env.setenv("RPENT_BASELINE_TASK", TASK)
    for clash in (
        "RPENT_CLOUD_CORRECTIONS",
        "RPENT_ESCALATION_VLA_TAKEOVER",
        "RPENT_ESCALATION_TAKEOVER",
        "RPENT_ESCALATION_PLAN_FILES",
    ):
        senior_env.setenv(clash, "1")
        with pytest.raises(ValueError, match=clash):
            escalation_from_env(
                _worker(), output_dir=tmp_path / "b", reasoning_effort="none"
            )
        senior_env.delenv(clash)
    senior_env.setenv("RPENT_BASELINE", "nope")
    with pytest.raises(ValueError, match="RPENT_BASELINE must be one of"):
        escalation_from_env(
            _worker(), output_dir=tmp_path / "c", reasoning_effort="none"
        )


def test_without_the_senior_nothing_changes(tmp_path, monkeypatch):
    """Qwen-alone and GPT-6-alone launches unset RPENT_ESCALATION: the switch is never read."""
    monkeypatch.setenv("RPENT_ESCALATION", "0")
    for name in BASELINE_VARS:
        monkeypatch.setenv(name, "cope")
    worker = _worker()
    assert (
        escalation_from_env(worker, output_dir=tmp_path, reasoning_effort="none")
        is worker
    )
