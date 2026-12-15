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

"""Regression tests for audited HSP-Plan / BRACE bugfixes and hsp_plan_sens wiring."""

from __future__ import annotations

import json

from pydantic_ai.messages import ModelRequest, ToolReturnPart
from pydantic_ai.models import Model

from rpent.planner.baselines import Observation, result_error
from rpent.planner.brace import BraceModel, StructuredOutput
from rpent.planner.hsp_plan import HspPlanModel
from scripts.ecc_robocasa import baseline_evidence as BE


class _DummyModel(Model):
    @property
    def model_name(self) -> str:
        return "dummy"

    @property
    def system(self) -> str:
        return "dummy"

    async def request(self, *args, **kwargs):
        raise NotImplementedError


def _wrapped_error_msg(
    tool_name: str = "move_to", err: str = "IK failed"
) -> list[ModelRequest]:
    payload = {
        "step": 2,
        "state": {
            "robot0_eef_pos": [0.1, 0.2, 0.3],
            "robot0_base_pos": [0.0, 0.0, 0.0],
        },
        "task_progress": {},
        "success": False,
        "log": {
            "command": {"action": tool_name},
            "result": {"error": err},
        },
    }
    return [
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name=tool_name, content=json.dumps(payload), tool_call_id="c1"
                )
            ]
        )
    ]


def _dummy_observe(res: dict) -> Observation | None:
    if "step" not in res:
        return None
    return Observation(
        step=res["step"],
        state=res.get("state") or {},
        progress=res.get("task_progress"),
        success=bool(res.get("success")),
        language="open the drawer",
    )


def test_result_error_extracts_nested_toolkit_errors():
    assert result_error({"error": "top"}) == "top"
    assert result_error({"error": None}) is None
    assert result_error({"log": {"result": {"error": "IK failed"}}}) == "IK failed"
    assert result_error({"log": {"error": "timeout"}}) == "timeout"
    assert result_error({"log": {"result": {"ok": True}}}) is None


def test_hsp_plan_detects_nested_toolkit_error():
    from robots.robocasa import baselines as rc

    m = HspPlanModel(
        _DummyModel(),
        _DummyModel(),
        task="OpenDrawer",
        domain=rc.hsp_domain(),
        templates=rc.HSP_TEMPLATES,
        observe=_dummy_observe,
        act_tools=rc.ACT_TOOLS,
    )
    m._pending = True
    m._scan(_wrapped_error_msg("move_to", "collision"))
    assert m.invalid is not None
    assert "collision" in m.invalid


def test_brace_detects_nested_toolkit_error_and_multiline_patches():
    from robots.robocasa import baselines as rc

    m = BraceModel(
        _DummyModel(),
        _DummyModel(),
        task="OpenDrawer",
        templates=rc.BRACE_TEMPLATES,
        observe=_dummy_observe,
        act_tools=rc.ACT_TOOLS,
        scorer=lambda _o: 0.0,
    )
    m._pending = True
    m._scan(_wrapped_error_msg("move_to", "collision"))
    assert m.errors_in_row == 1

    raw = (
        "Observations:\n"
        "- arm stopped before handle\n"
        "Conflicts:\n"
        "- collision on left edge\n"
        "Plan patches:\n"
        "- back up 10 cm\n"
        "- re-approach handle from center\n"
    )
    parsed = StructuredOutput.parse(raw)
    assert len(parsed.plan_patches) == 2
    assert "back up 10 cm" in parsed.plan_patches[0]
    assert "re-approach handle from center" in parsed.plan_patches[1]


def test_hsp_plan_sens_supported_in_baseline_evidence():
    assert "hsp_plan_sens" in BE.BASELINE_PLANNERS
    cfg = BE.method_config("hsp_plan_sens")
    assert cfg["params"]["finish_as_report"] is True
    assert cfg["params"]["keep_corpus_reads"] is True
