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

"""A run stopped at the Qwen API-wait rule's wall-clock cap is its own valid failure class, ``wall_cap``."""

from __future__ import annotations

from rpent.planner.timing import WALL_CAP_MARKER
from tests.unit_tests.robots.robocasa.test_target50_protocol_contracts import (
    _cell_result,
)


def test_wall_cap_is_a_valid_failure_and_not_a_timeout():
    error = f"API planner stopped at the {WALL_CAP_MARKER}: 5400s of wall time = 3 x the 1800s active budget"
    capped = _cell_result(agent_error=error)
    assert capped["termination_reason"] == "wall_cap"
    assert capped["valid"] is True and capped["success"] is False
    assert (
        _cell_result(agent_error=error, success=True)["termination_reason"]
        == "completed"
    )
    assert (
        _cell_result(agent_error="API planner timed out after 1800s")[
            "termination_reason"
        ]
        == "planner_timeout"
    )
    assert (
        _cell_result(agent_error=error, environment_result_available=False)["valid"]
        is False
    )
