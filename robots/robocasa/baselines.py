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

"""RoboCasa prompts, PDDL domain and observation reader of the published baselines (``RPENT_BASELINE``).

:data:`HSP_TEMPLATES` and :data:`BRACE_TEMPLATES` are the frozen prompt texts of
:mod:`rpent.planner.hsp_plan` and :mod:`rpent.planner.brace`; the episode's
config row records their sha256. The planner prompts are added to the newest
request of the shared conversation (the robot's instructions, the memory files
read and the tool results, as the escalation senior sees them). The HSP-Plan
domain is ``hsp_plan/robocasa_kitchen.pddl`` next to this module. :func:`observe`
reads a RoboCasa tool result: every act tool and ``view_env_state`` return the
recorded step (``step``, ``state``, ``success``, ``task_progress``,
``task_language`` and the command's ``log``); ``success`` is the task's own
``_check_success()`` (``state.success`` in the robot's prompt), the predicate
the episode is scored by. :func:`progress_scorer` is BRACE's progress quantity:
the task's required predicates satisfied (:func:`robots.robocasa.progress.score`),
plus 1 at success.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from rpent.planner.baselines import Observation

DOMAIN_PATH = Path(__file__).resolve().parent / "hsp_plan" / "robocasa_kitchen.pddl"
#: The tools that act on the robot or the scene (``robots/robocasa/tools.py``, the
#: primitive tools; ``reset`` exists in exploration only). Only their failures are
#: invalid actions (HSP-Plan) or action failures (BRACE); perception
#: (``view_env_state``, ``back_project_batch``, ``query_world_map``) and the file
#: tools only query.
ACT_TOOLS = frozenset(
    {
        "move_to",
        "move_delta",
        "rotate_pitch",
        "set_gripper",
        "release",
        "scripted_grasp",
        "rldx_skill",
        "rldx_arm",
        "navigate_to",
        "move_base",
        "reset",
    }
)

ROBOT = (
    "a mobile kitchen robot in RoboCasa365 (a mobile base with one arm; cameras: agentview, "
    "navview and wrist; tools: base navigation, scripted arm motion, grasping and gripper "
    "commands, an RLDX VLA skill that attempts the whole instruction, depth back-projection)"
)

#: The planner's file-read budget lines (both methods).
READS = (
    "Before you reply you may read files of the memory corpus with read_text_file or "
    "list_dir: {reads_left} more round(s) of reads. Call no other tool."
)
NO_READS = "No file reads remain: reply now, without a tool call."
#: Where the planner prompts find the camera images.
IMAGES = (
    "the newest camera images in the conversation above (agentview, navview, wrist)"
)

#: A memory-corpus path (``global/...``, ``task-specific/...``, or under a ``memory`` folder).
_CORPUS_PATH = re.compile(r"(^|/)(memory|global|task-specific)(/|$)")


def corpus_path(path: str) -> bool:
    """Whether a file-tool path is in the memory corpus."""
    return bool(_CORPUS_PATH.search(str(path)))


HSP_TEMPLATES: dict[str, Any] = {
    "plan": (
        "[harness] You are now the high-level planner (the LLM) of HSP-Plan for "
        + ROBOT
        + ". The conversation above is this episode so far (the executor's instructions, the memory "
        "files read, the tool results). Translate the instruction into a PDDL problem for the fixed "
        "domain below. A symbolic planner checks the problem against the domain and searches a plan; "
        "each action of that plan becomes a verified sub-goal that a smaller executor model carries "
        "out with the robot's tools.\n\n"
        "Task: {task}\n"
        'Instruction: "{instruction}"\n'
        "Newest observation (" + IMAGES + "): {observation}\n"
        "Scene-graph memory (relation   @step (source)):\n{graph}\n\n"
        "Domain (predefined; use only its types, predicates and actions):\n{domain}\n\n"
        "Write the problem (:domain robocasa-kitchen). Declare the objects the instruction involves: "
        "items (movable objects and containers), places (fixtures or regions the base drives to, such as "
        "a counter, sink, stove, cabinet, drawer, fridge or microwave) and skills (manipulation processes "
        "such as wash or stir), with short lowercase names. The :init lists every fact that holds now "
        "(closed world): (robot-at P) for the place the robot is in front of, (hand-empty) or "
        "(holding I), (at I P) and (in I C) for every item, (openable P) and (closed P) for doors, lids, "
        "racks and drawers, (switchable P) and (switched-on P) for switches. The :goal holds exactly "
        "when the instruction is accomplished. Reply with the problem in one ```pddl code block and "
        "nothing else."
    ),
    "replan": (
        "[harness] You are now the high-level planner (the LLM) of HSP-Plan for "
        + ROBOT
        + ". The conversation above is this episode so far. The executor reported a failure and "
        "control returns to you for replanning (attempt {replan} of {max_replans}). Write an updated "
        "PDDL problem for the fixed domain below; the symbolic planner verifies it and its plan "
        "replaces the remaining sub-goals.\n\n"
        "Task: {task}\n"
        'Instruction: "{instruction}"\n'
        "Failed sub-goal: {failed}\n"
        "Failure: {why} ({detail})\n"
        "The verified plan so far:\n{plan}\n"
        "Sub-goal outcomes:\n{outcomes}\n"
        "Believed symbolic state: {believed}\n"
        "Newest observation (" + IMAGES + "): {observation}\n"
        "Full scene-graph memory (relation   @step (source); the newest observation overrides older "
        "entries):\n{graph}\n\n"
        "Domain (predefined; use only its types, predicates and actions):\n{domain}\n\n"
        "Write the problem (:domain robocasa-kitchen) whose :init is the current state as the memory and "
        "the images show it (closed world) and whose :goal holds exactly when the instruction is "
        "accomplished. Reply with the problem in one ```pddl code block and nothing else."
    ),
    "revise": (
        "Your previous problem:\n```pddl\n{previous}\n```\n"
        "The symbolic planner returned: {feedback}\n"
        "Revise the problem so that it uses only the domain's types, predicates and actions and has a "
        "plan. Reply with the corrected problem in one ```pddl code block and nothing else."
    ),
    "subgoal": (
        "[harness] HSP-Plan executor. The high-level planner decomposed the task into sub-goals that a "
        "symbolic planner verified; work on the current one only.\n"
        "Current verified sub-goal {index} of {total}: {action} = {gloss}.\n"
        "It is achieved when: {effects}.\n"
        "Your symbolic state: {state}\n"
        "Local scene graph (relations of the sub-goal's objects, you and your place, updated in the last "
        "{tau} steps):\n{slice}\n"
        "Steps used on this sub-goal: {steps} of {limit}.\n"
        "Use the robot's tools to achieve this sub-goal (the memory files stay available). When the "
        "latest results and images show that it is achieved, reply with {done} and the evidence in one "
        "sentence (no tool call is needed). If it cannot be achieved, reply with {failed} and the reason. "
        "Otherwise make the next tool call. If state.success is true, call finish(status='success', ...)."
    ),
    "complete": (
        "[harness] HSP-Plan executor: state.success is true. Call finish(status='success', ...) with a "
        "short summary."
    ),
    "gloss": {
        "navigate": "drive the base to {1} (from {0})",
        "pick": "pick up {0} from {1}",
        "place": "place the held {0} at {1}",
        "pick-from": "take {0} out of {1} at {2}",
        "place-in": "put the held {0} into {1} at {2}",
        "open": "open {0}",
        "close": "close {0}",
        "turn-on": "switch on {0}",
        "turn-off": "switch off {0}",
        "apply-skill": "{0} {1} at {2}",
        "apply-skill-with": "{0} {2} with the held {1} at {3}",
        "apply-skill-held": "{0} the held {1} at {2}",
        "complete-task": (
            "complete the task as instructed (the planner's problem did not verify, so this sub-goal "
            "is not verified)"
        ),
    },
    "reads": READS,
    "no_reads": NO_READS,
}

BRACE_TEMPLATES: dict[str, Any] = {
    "preamble": (
        "[harness] The conversation above is this episode so far (the executor's instructions, the "
        "memory files read, the tool results). You are now its replanning planner; the executor "
        "follows your plan."
    ),
    # BRACE's single-agent planner: the first step of define_embodied_replanning_steps().
    "role": "Task Planner",
    "goal": (
        "Complete the task step: Analyze the current task and break it down into sub-goals and action "
        "sequences."
    ),
    "backstory": "You are a Task Planner responsible for this planning step.",
    "task_step": "Analyze the current task and break it down into sub-goals and action sequences.",
    "modes": {
        "full_replan": "full replan: re-derive the whole plan from the current state.",
        "partial_replan": (
            "partial replan: keep the steps of the current plan that still hold and patch the rest."
        ),
    },
    "context": (
        "Task Description:\n"
        "[A] TASK\n{instruction}\n"
        "(RoboCasa365 task {task}. "
        + ROBOT[0].upper()
        + ROBOT[1:]
        + " executes the plan.)\n"
        "[B] STATE\nstep={step}\nsuccess={success}\ntask_progress={task_progress}\n"
        "robot0_base_pos={base}\nrobot0_eef_pos={eef}\ngripper_width_m={gripper}\n"
        "camera images of this step: " + IMAGES + "\n"
        "[C] SAFETY\nunsafe=false\n"
        "[D] COORDINATION\nagents=1\nlocks=none\nwaiting=false\n"
        "[E] HISTORY\n{history}\n\n"
        "[REPLAN_HISTORY]\n{replans}\n\n"
        "Replanning mode: {mode}\n"
    ),
    "plan_note": (
        "[BRACE plan update {plan} (mode {mode}, trigger {trigger})] The replanning planner's plan "
        "patches:\n{patches}\nDetected conflicts/failures:\n{conflicts}\n"
        "Follow this plan with your tools: make the next tool call now. The plan stays in force until "
        "the next update."
    ),
    "reads": READS,
    "no_reads": NO_READS,
}


def hsp_domain() -> str:
    """The HSP-Plan RoboCasa domain (predefined, as the paper's domain.pddl)."""
    return DOMAIN_PATH.read_text(encoding="utf-8")


def _grasp(outcome: Mapping[str, Any]) -> str | None:
    """What the step's own result says the gripper holds after an RLDX call; None without a report."""
    if "grasped" not in outcome:
        return None
    if not outcome.get("grasped"):
        return "nothing"
    held = outcome.get("grasp_obj")
    return str(held) if held else "an unnamed object"


def observe(result: Mapping[str, Any]) -> Observation | None:
    """The recorded step a RoboCasa tool result shows; ``None`` for any other result."""
    step = result.get("step")
    state = result.get("state")
    progress = result.get("task_progress")
    if (
        not isinstance(step, int)
        or isinstance(step, bool)
        or not isinstance(state, Mapping)
        or not isinstance(progress, Mapping)
    ):
        return None
    log = result.get("log") if isinstance(result.get("log"), Mapping) else {}
    outcome = log.get("result") if isinstance(log.get("result"), Mapping) else {}
    extra: dict[str, Any] = {}
    held = _grasp(outcome)
    if held is not None:
        extra["grasp"] = held
    return Observation(
        step=step,
        success=bool(result.get("success")),
        state=dict(state),
        language=str(result.get("task_language") or ""),
        progress=dict(progress),
        extra=extra,
    )


def progress_scorer(task: str) -> Callable[[Observation], float]:
    """BRACE's progress quantity for ``task``: required predicates satisfied, plus 1 at success."""
    from robots.robocasa import progress

    def score(obs: Observation) -> float:
        return float(progress.score(task, obs.progress) + (1 if obs.success else 0))

    return score


def progress_score(obs: Observation) -> float:
    """The task-independent fallback (success alone); RoboCasa uses :func:`progress_scorer`."""
    return 1.0 if obs.success else 0.0
