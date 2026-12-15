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

"""A scripted RoboCasa-like world and scripted models for the baseline wrappers' tests.

Act tools record a new step (the end effector moves, the task progress and
``success`` follow the script) and return what RoboCasa's toolkit returns: the
recorded step with its ``state``, ``task_progress``, ``success``,
``task_language`` and the command's ``log``; ``view_env_state`` shows the latest
step. Recorded steps carry a camera image. ``read_text_file`` and ``list_dir``
answer from a fake memory corpus (a path containing ``missing`` is an error);
``back_project_batch`` finds the object unless asked about ``missing``. No
model, simulator or network.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition

ACT = frozenset(
    {
        "move_to",
        "move_delta",
        "navigate_to",
        "move_base",
        "rldx_skill",
        "rldx_arm",
        "set_gripper",
        "release",
        "scripted_grasp",
        "rotate_pitch",
    }
)
PNG = b"\x89PNG\r\n\x1a\nfake"
MEMORY_TEXT = "MEMORY: grasp the cucumber from above; the cabinet door opens left"
TASK = "PickPlaceCounterToCabinet"
TASK_LANGUAGE = "Pick the cucumber from the counter and place it in the cabinet."
VALID_PROBLEM = """```pddl
(define (problem p) (:domain robocasa-kitchen)
  (:objects cucumber - item counter cabinet - place)
  (:init (robot-at counter) (hand-empty) (at cucumber counter) (openable cabinet))
  (:goal (and (at cucumber cabinet))))
```"""
INVALID_PROBLEM = (
    "```pddl\n(define (problem p) (:domain robocasa-kitchen) (:objects cucumber - item) "
    "(:init (on cucumber table)) (:goal (at cucumber cabinet)))\n```"
)
PLAN_JSON = json.dumps(
    {
        "observations": ["the cucumber lies on the counter"],
        "conflicts": [],
        "plan_patches": [
            "navigate to the counter",
            "rldx_skill the whole task",
        ],
    }
)


class World:
    """Recorded steps: an act call records the next one; ``view_env_state`` shows the latest.

    ``success_at`` is the act number (1 = the first act call) from which the task
    is done (``success_until``: the last act number it stays done, else for
    good); ``progress_at`` maps an act number to task-progress flags raised from
    then on; ``error_at`` act numbers return a top-level error; ``still_from``
    act numbers on do not move the arm; ``missed_grasps`` are RLDX call numbers
    whose grasp fails.
    """

    def __init__(
        self,
        *,
        success_at: int | None = None,
        success_until: int | None = None,
        progress_at: dict[int, dict[str, Any]] | None = None,
        error_at: tuple[int, ...] = (),
        still_from: int | None = None,
        missed_grasps: tuple[int, ...] = (),
    ) -> None:
        self.success_at = success_at
        self.success_until = success_until
        self.progress_at = progress_at or {}
        self.error_at = set(error_at)
        self.still_from = still_from
        self.missed_grasps = set(missed_grasps)
        self.acts = 0
        self.grasps = 0
        self.steps = [self._state(0, {"obj_inside_cab": False}, False)]

    def _state(self, k: int, progress: dict, success: bool) -> dict:
        moving = self.still_from is None or k < self.still_from
        x = 0.05 * (k if moving else self.still_from)
        return {
            "task_progress": dict(progress),
            "success": success,
            "state": {
                "robot0_eef_pos": [0.5 + x, -0.9, 1.0],
                "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
                "robot0_gripper_qpos": [0.02, -0.02],
                "robot0_base_pos": [0.85, -0.93, 0.7],
                "robot0_base_quat": [0.0, 0.0, 0.0, 1.0],
            },
        }

    def result(self, tool: str, args: dict) -> tuple[dict, bool]:
        """(the tool result, whether it carries an image)."""
        if tool in ACT:
            self.acts += 1
            k = self.acts
            if k in self.error_at:
                return {"error": f"{tool} failed (scripted)"}, False
            progress = dict(self.steps[-1]["task_progress"])
            for at, flags in self.progress_at.items():
                if k >= at:
                    progress.update(flags)
            success = (
                self.success_at is not None
                and k >= self.success_at
                and (self.success_until is None or k <= self.success_until)
            )
            self.steps.append(self._state(k, progress, success))
            step = len(self.steps) - 1
            outcome: dict[str, Any] = {"ok": True}
            if tool in ("rldx_skill", "rldx_arm"):
                self.grasps += 1
                grasped = self.grasps not in self.missed_grasps
                outcome.update(grasped=grasped, grasp_obj="obj" if grasped else None)
            log = {
                "command": {"action": tool, **args},
                "result": outcome,
                "elapsed_s": 1.0,
            }
        elif tool == "view_env_state":
            step = len(self.steps) - 1
            log = {"command": None, "result": None, "elapsed_s": None}
        elif tool == "read_text_file":
            path = str(args.get("path", ""))
            if "missing" in path:
                return {"error": f"no such file: {path}"}, False
            return {"path": path, "content": f"{MEMORY_TEXT} ({path})"}, False
        elif tool == "list_dir":
            return {
                "path": args.get("path", ""),
                "entries": ["global/", "task-specific/"],
            }, False
        elif tool == "back_project_batch":
            if "missing" in json.dumps(args):
                return {"error": "no valid world point at the pixels"}, False
            return {"summary": {"median_xyz": [0.6, -0.9, 0.95]}}, False
        else:
            return {"ok": True}, False
        record = self.steps[step]
        return (
            {
                "step": step,
                "task_progress": record["task_progress"],
                "task_language": TASK_LANGUAGE,
                "state": record["state"],
                "robocasa_terminated": record["success"],
                "vla_desync": False,
                "success": record["success"],
                "log": log,
                "images": [{"role": "calibration_frame", "camera": "agentview"}],
            },
            True,
        )


def note_of(messages: list) -> str:
    """The text the newest request adds (the wrapper's note)."""
    for message in reversed(messages):
        if isinstance(message, ModelRequest):
            texts = [
                p.content
                for p in message.parts
                if isinstance(p, UserPromptPart) and isinstance(p.content, str)
            ]
            return texts[-1] if texts else ""
    return ""


class Scripted:
    """A scripted model: each call answers with the next item of its list.

    An item is a tool name, ``(name, args)``, a list of those (parallel calls), a
    text reply (``"text:..."``) or a callable ``(messages) -> item`` (which may
    raise); when the list runs out the model answers ``default``. Every request
    is recorded in ``seen``, its tool definitions' names in ``tools``.
    """

    def __init__(
        self, items: list[Any], *, name: str, default: Any = "view_env_state"
    ) -> None:
        self.items = list(items)
        self.default = default
        self.seen: list[list] = []
        self.tools: list[list[str]] = []
        self.settings: list[dict] = []
        self.model = FunctionModel(self._reply, model_name=name)

    def _reply(self, messages: list, info: AgentInfo) -> ModelResponse:
        self.seen.append(list(messages))
        self.tools.append([t.name for t in info.function_tools])
        item = self.items.pop(0) if self.items else self.default
        while callable(item):
            item = item(messages)
        if isinstance(item, ModelResponse):
            return item
        if isinstance(item, str) and item.startswith("text:"):
            return ModelResponse(parts=[TextPart(item[5:])])
        calls = item if isinstance(item, list) else [item]
        parts = []
        for call in calls:
            name, args = (call, {}) if isinstance(call, str) else call
            parts.append(ToolCallPart(name, dict(args)))
        return ModelResponse(parts=parts)


def drive(
    model: Any,
    world: World,
    requests: int,
    *,
    on_response: Callable[[ModelResponse], None] | None = None,
    params: ModelRequestParameters | None = None,
) -> tuple[list, list[ModelResponse]]:
    """Run up to ``requests`` agent requests (or until ``finish`` or a reply without a tool call).

    Tool call ids are kept as the agent keeps them, so a tool return answers its call.
    """
    messages: list = [
        ModelRequest(parts=[UserPromptPart(f"Task: {TASK}, split target, seed 11")])
    ]
    responses = []
    for i in range(requests):
        response = asyncio.run(
            model.request(messages, None, params or ModelRequestParameters())
        )
        responses.append(response)
        if on_response is not None:
            on_response(response)
        calls = [p for p in response.parts if isinstance(p, ToolCallPart)]
        if not calls:
            break  # the api loop ends a run at a reply without a tool call
        ids = [
            ToolCallPart(
                c.tool_name, c.args, tool_call_id=c.tool_call_id or f"c{i}_{j}"
            )
            for j, c in enumerate(calls)
        ]
        messages.append(
            ModelResponse(
                parts=[*[p for p in response.parts if isinstance(p, TextPart)], *ids],
                model_name=response.model_name,
            )
        )
        if any(c.tool_name == "finish" for c in calls):
            break
        parts: list = []
        images: list = []
        for call in ids:
            result, image = world.result(call.tool_name, call.args_as_dict())
            parts.append(
                ToolReturnPart(
                    call.tool_name, [json.dumps(result)], tool_call_id=call.tool_call_id
                )
            )
            if image:
                images.append(BinaryContent(data=PNG, media_type="image/png"))
        if images:
            parts.append(UserPromptPart(images))
        messages.append(ModelRequest(parts=parts))
    return messages, responses


def tool_defs(*names: str) -> ModelRequestParameters:
    """Agent request parameters offering ``names`` (empty object schemas)."""
    return ModelRequestParameters(
        function_tools=[
            ToolDefinition(
                name=n, parameters_json_schema={"type": "object", "properties": {}}
            )
            for n in names
        ]
    )


AGENT_TOOLS = (
    "read_text_file",
    "list_dir",
    "view_env_state",
    "navigate_to",
    "move_to",
    "rldx_skill",
    "finish",
)
START = [
    ("read_text_file", {"path": "task-specific/PickPlaceCounterToCabinet.md"}),
    ("view_env_state", {"step": 0}),
]


def rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
