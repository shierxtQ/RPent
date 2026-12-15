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
#
# Portions (BraceHyperparams, BraceState, BraceDecision, BraceController, the
# trigger helpers, the typed context blocks and the structured planner prompt
# and output parser) are adapted from BRACE, https://github.com/NEBULIS-Lab/BRACE
# at commit 92e91e6e69aa2f5d16cec9ff24ec1b02827a862e (brace/controller.py,
# experiments/common/replan_schedule.py, experiments/robofactory/run_tasks.py
# and serialize.py, e-recap/src/multi_agent/structured_output.py), under the
# MIT License:
#
#   Copyright (c) 2026 Anonymous authors and contributors
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.

"""BRACE (Liu et al., ICML 2026) without E-RECAP on the worker/senior pair (``RPENT_BASELINE=brace``).

The worker executes with the robot's tools and its full history, as an
executor stack does; the senior is BRACE's replanning planner. One controller
step is one worker request, counted from the escalation's plan rule (memory and
the initial scene read, or request ``plan_fallback_request``; Algorithm 1,
"Sense"). At each step the runner of BRACE's RoboFactory experiments evaluates
the triggers (periodic every ``replan_interval_steps``, failure, deadlock),
admits them through the trigger cooldown, and asks the controller
(:class:`BraceController`, the repository's ``brace/controller.py`` logic
unchanged) for the mode and budgets with the telemetry the runner computes:
progress since the last planner call, churn (the last replanning call exceeded
the SLO) and the last call's latency. ``full_replan`` and ``partial_replan``
call the senior with the typed context blocks A-E of the RoboFactory
serializer (task, state, safety, coordination, the last ``max_history``
executor steps) and the replanning history, in the structured prompt of BRACE's
planner (``observations``, ``conflicts``, ``plan_patches``), on the shared
conversation with the memory corpus as the escalation senior has it
(:meth:`~rpent.planner.baselines.BaselineModel.planner_turn`; up to
``planner_read_rounds`` rounds of file reads per call, and the call's latency is
the sum of its requests'); the plan update is handed to the worker and stays in
its history. ``reuse_subplan`` and ``defer_replan`` call no planner. The token
budget is the controller's output, logged as in BRACE's ``brace_none``
variant (no compression module enforces it).

The port's own mappings (the controller step, the failure trigger: repeated
action failures, i.e. consecutive errors or rejected arguments of the tools that
act on the robot, or a ``finish`` without success; progress: the robot's progress
score; the SLO in API terms) are listed in the baselines' port specification.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.settings import ModelSettings

from rpent.planner.baselines import (
    READ_TEMPLATE_KEYS,
    BaselineModel,
    Observation,
    PlannerCall,
    events,
    finish_args,
    labeled,
    plan_due,
    result_error,
    sha256_text,
    with_note,
)

Mode = Literal["full_replan", "partial_replan", "reuse_subplan", "defer_replan"]
#: Modes that call the planner, and the reason of their senior rows.
PLANNER_MODES = {"full_replan": "brace_full", "partial_replan": "brace_partial"}
MOVE_M = 0.01
FINGERS_M = 0.003
#: Replanning calls one request may make for give-ups (a bound on a worker that keeps giving up).
MAX_GIVEUP_REPLANS = 2
TEMPLATE_KEYS = (
    "preamble",
    "role",
    "goal",
    "backstory",
    "task_step",
    "modes",
    "context",
    "plan_note",
    *READ_TEMPLATE_KEYS,
)


# ---------------------------------------------------------------------------
# The controller (brace/controller.py, unchanged logic)
# ---------------------------------------------------------------------------


@dataclass
class BraceHyperparams:
    slo_ms: int
    recovery_horizon: int = 5
    progress_epsilon: float = 0.02
    deadlock_window: int = 50
    cooldown_steps: int = 0
    min_commit_window: int = 0
    churn_threshold: float = 0.35
    churn_ema_alpha: float = 0.2
    slo_guard_ratio: float = 0.95
    partial_budget_ratio: float = 1.0
    max_consecutive_defers: int = 0


@dataclass
class BraceState:
    cooldown_timer: int = 0
    commit_timer: int = 0
    consecutive_defers: int = 0
    no_progress_steps: int = 0
    churn_ema: float = 0.0
    last_mode: Optional[Mode] = None
    last_plan_hash: Optional[str] = None
    commitments: Optional[dict[str, Any]] = None
    locks: Optional[dict[str, Any]] = None


@dataclass
class BraceDecision:
    mode: Mode
    token_budget: Optional[int]
    time_budget_ms: Optional[int]
    clarification_budget_turns: int
    protected_blocks: tuple[str, ...]
    reason: str = ""
    hazard_slo: bool = False
    hazard_churn: bool = False
    hazard_deadlock: bool = False
    hazard_unsafe: bool = False
    cooldown_active: bool = False
    rollback_flag: bool = False
    min_commit_window: int = 0


class BraceController:
    """BRACE's controller (brace/controller.py): hazards, mode, budgets, state update."""

    def __init__(self, hparams: BraceHyperparams):
        self.hparams = hparams

    def step(
        self,
        *,
        state: BraceState,
        trigger: dict[str, Any],
        telemetry: dict[str, Any],
        remaining_budget: Optional[int] = None,
        num_agents: int = 1,
    ) -> tuple[BraceDecision, BraceState]:
        del num_agents  # placeholder for future multi-agent policies

        hazard_unsafe = bool(trigger.get("unsafe", False))
        hazard_deadlock = bool(trigger.get("deadlock", False))

        progress = telemetry.get("progress")
        no_progress_steps = int(state.no_progress_steps)
        if isinstance(progress, (int, float)):
            if float(progress) < float(self.hparams.progress_epsilon):
                no_progress_steps += 1
            else:
                no_progress_steps = 0
        hazard_deadlock = hazard_deadlock or (
            self.hparams.deadlock_window > 0
            and no_progress_steps >= self.hparams.deadlock_window
        )

        lat_ms = telemetry.get("lat_total_ms")
        hazard_slo = False
        if isinstance(lat_ms, (int, float)) and self.hparams.slo_ms > 0:
            hazard_slo = float(lat_ms) > float(self.hparams.slo_ms) * float(
                self.hparams.slo_guard_ratio
            )

        cooldown_active = state.cooldown_timer > 0

        hazard_churn = bool(telemetry.get("churn", False)) or (
            float(state.churn_ema) > float(self.hparams.churn_threshold)
        )

        reason = "default"
        if hazard_unsafe or hazard_deadlock:
            mode: Mode = "full_replan"
            reason = "unsafe" if hazard_unsafe else "deadlock"
        elif cooldown_active:
            mode = "defer_replan"
            reason = "cooldown"
        elif hazard_churn:
            mode = "defer_replan"
            reason = "churn"
        elif state.commit_timer > 0:
            mode = "reuse_subplan"
            reason = "commit_window"
        elif hazard_slo:
            mode = "partial_replan"
            reason = "slo"
        else:
            mode = "partial_replan"

        if (
            mode == "defer_replan"
            and self.hparams.max_consecutive_defers > 0
            and state.consecutive_defers >= self.hparams.max_consecutive_defers
            and not hazard_slo
        ):
            mode = "partial_replan"
            reason = f"{reason}+defer_guard"

        protected_blocks = ("A", "B", "C", "D")

        time_budget_ms: Optional[int] = None
        if self.hparams.slo_ms > 0:
            guard_ratio = float(self.hparams.slo_guard_ratio)
            guard_ratio = max(0.0, min(1.0, guard_ratio))
            time_budget_ms = max(
                0, int(round(float(self.hparams.slo_ms) * guard_ratio))
            )
            if mode in ("reuse_subplan", "defer_replan"):
                time_budget_ms = 0

        token_budget: Optional[int]
        if remaining_budget is None:
            token_budget = None
        else:
            remaining_budget = max(0, int(remaining_budget))
            if mode == "full_replan":
                token_budget = remaining_budget
            elif mode == "partial_replan":
                token_budget = max(
                    1,
                    int(
                        round(
                            remaining_budget * float(self.hparams.partial_budget_ratio)
                        )
                    ),
                )
            else:
                token_budget = 0

        clarification_budget_turns = int(telemetry.get("clarification_budget_turns", 0))
        if mode in ("reuse_subplan", "defer_replan") or hazard_slo:
            clarification_budget_turns = 0

        rollback_flag = bool(hazard_churn or hazard_slo)

        decision = BraceDecision(
            mode=mode,
            token_budget=token_budget,
            time_budget_ms=time_budget_ms,
            clarification_budget_turns=clarification_budget_turns,
            protected_blocks=protected_blocks,
            reason=str(reason),
            hazard_slo=hazard_slo,
            hazard_churn=hazard_churn,
            hazard_deadlock=hazard_deadlock,
            hazard_unsafe=hazard_unsafe,
            cooldown_active=cooldown_active,
            rollback_flag=rollback_flag,
            min_commit_window=int(self.hparams.min_commit_window),
        )

        new_cooldown = max(0, int(state.cooldown_timer) - 1)
        new_commit = max(0, int(state.commit_timer) - 1)
        new_consecutive_defers = int(state.consecutive_defers)

        churn_event = 1.0 if bool(telemetry.get("churn", False)) else 0.0
        alpha = float(self.hparams.churn_ema_alpha)
        alpha = min(1.0, max(0.0, alpha))
        new_churn_ema = (1.0 - alpha) * float(state.churn_ema) + alpha * churn_event

        if hazard_churn and self.hparams.cooldown_steps > 0:
            new_cooldown = int(self.hparams.cooldown_steps)

        if (
            mode in ("full_replan", "partial_replan")
            and self.hparams.min_commit_window > 0
        ):
            new_commit = int(self.hparams.min_commit_window)
            new_consecutive_defers = 0
        elif mode == "defer_replan":
            new_consecutive_defers += 1
        else:
            new_consecutive_defers = 0

        new_state = BraceState(
            cooldown_timer=new_cooldown,
            commit_timer=new_commit,
            consecutive_defers=new_consecutive_defers,
            no_progress_steps=no_progress_steps,
            churn_ema=new_churn_ema,
            last_mode=mode,
            last_plan_hash=state.last_plan_hash,
            commitments=state.commitments,
            locks=state.locks,
        )

        return decision, new_state


# ---------------------------------------------------------------------------
# Triggers (experiments/common/replan_schedule.py)
# ---------------------------------------------------------------------------


def periodic_trigger(*, t: int, interval_steps: int, last_replan_step: int) -> bool:
    if interval_steps <= 0:
        return False
    return (t % interval_steps == 0) and (t != last_replan_step)


def allow_trigger(
    *, t: int, last_replan_step: int, trigger_cooldown_steps: int
) -> bool:
    if last_replan_step < 0:
        return True
    if trigger_cooldown_steps <= 0:
        return True
    return (t - last_replan_step) >= trigger_cooldown_steps


def trigger_type_primary(*, periodic: bool, failure: bool, deadlock: bool) -> str:
    if deadlock:
        return "deadlock"
    if failure:
        return "failure"
    if periodic:
        return "periodic"
    return "unknown"


def build_trigger_dict(
    *, periodic: bool, failure: bool, deadlock: bool, unsafe: bool = False
) -> dict[str, Any]:
    types = [
        x
        for x in [("failure" if failure else None), ("deadlock" if deadlock else None)]
        if x
    ]
    return {
        "unsafe": bool(unsafe),
        "deadlock": bool(deadlock),
        "periodic": bool(periodic),
        "types": types,
    }


# ---------------------------------------------------------------------------
# The planner's structured output (structured_output.py)
# ---------------------------------------------------------------------------


@dataclass
class StructuredOutput:
    observations: list[str] = dataclasses.field(default_factory=list)
    conflicts: list[str] = dataclasses.field(default_factory=list)
    plan_patches: list[str] = dataclasses.field(default_factory=list)

    @classmethod
    def parse(cls, text: str) -> StructuredOutput:
        """``StructuredAgentOutput.from_llm_output``: the JSON object, else keyword sections, else one observation."""
        out = cls()
        pattern = (
            r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*"observations"[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        )
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0).replace("\n", " ").replace("\r", " "))
                out.observations = [str(x) for x in data.get("observations", []) or []]
                out.conflicts = [str(x) for x in data.get("conflicts", []) or []]
                out.plan_patches = [str(x) for x in data.get("plan_patches", []) or []]
                if out.observations or out.conflicts or out.plan_patches:
                    return out
            except (json.JSONDecodeError, ValueError, AttributeError):
                pass
        sections = (
            (
                "observations",
                r"(?:observations?|new observations?):\s*(.*?)(?=\n(?:conflicts?|plan|$))",
            ),
            (
                "conflicts",
                r"(?:conflicts?|failures?|errors?):\s*(.*?)(?=\n(?:plan|patches?|$))",
            ),
            ("plan_patches", r"(?:plan patches?|patches?|updates?):\s*(.*?)$"),
        )
        for field, regex in sections:
            found = re.search(regex, text, re.IGNORECASE | re.DOTALL)
            if found:
                setattr(
                    out,
                    field,
                    [
                        ln.strip()
                        for ln in found.group(1).strip().split("\n")
                        if ln.strip()
                    ],
                )
        if (
            not out.observations
            and not out.conflicts
            and not out.plan_patches
            and text.strip()
        ):
            out.observations = [text.strip()]
        return out


def structured_prompt(
    role: str, goal: str, backstory: str, context: str, task_step: str | None
) -> str:
    """``build_structured_prompt`` (structured_output.py)."""
    parts = [
        f"You are a {role}.",
        f"Your goal: {goal}",
        f"Background: {backstory}",
        "",
        "Based on the following context, provide your output in JSON format:",
        "{",
        '    "observations": ["observation1", "observation2", ...],',
        '    "conflicts": ["conflict1", "conflict2", ...],',
        '    "plan_patches": ["patch1", "patch2", ...]',
        "}",
        "",
        "Guidelines:",
        "- observations: New information or insights you've discovered (be specific and reference previous steps when relevant)",
        "- conflicts: Any conflicts, failures, or issues you've detected (provide detailed analysis)",
        "- plan_patches: Specific updates or modifications to the plan (with clear rationale)",
        "",
        "Important: When referencing previous decisions or observations, be specific about which step or agent you're referring to.",
        "",
        "Context from previous planning steps:",
        "---",
        context,
        "---",
    ]
    if task_step:
        parts.append("")
        parts.append(f"Current task step: {task_step}")
    parts.append("")
    parts.append("Your response (JSON format only):")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class BraceParams:
    """The runner and controller values of BRACE's RoboFactory Pass-Shoe ``brace_none`` variant."""

    replan_interval_steps: int = 10
    trigger_cooldown_steps: int = 0
    deadlock_window_steps: int = 80
    max_history: int = 20
    token_budget: int = 450
    slo_ms: int = 250
    failure_errors: int = 2
    #: Fallback request index for the opening plan turn (``PLAN_FALLBACK_REQUEST``).
    plan_fallback_request: int = 6
    #: Rounds of corpus file reads one replanning call may hand to the agent.
    planner_read_rounds: int = 3
    hparams: tuple[tuple[str, Any], ...] = (
        ("cooldown_steps", 0),
        ("min_commit_window", 0),
        ("partial_budget_ratio", 1.0),
        ("progress_epsilon", 0.02),
        ("deadlock_window", 10),
        ("slo_guard_ratio", 0.95),
        ("max_consecutive_defers", 0),
    )

    def controller(self) -> BraceController:
        return BraceController(
            BraceHyperparams(slo_ms=self.slo_ms, **dict(self.hparams))
        )

    def config(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["hparams"] = dataclasses.asdict(
            BraceHyperparams(slo_ms=self.slo_ms, **dict(self.hparams))
        )
        return out


def templates_sha256(templates: Mapping[str, Any]) -> str:
    return sha256_text(json.dumps(templates, sort_keys=True, ensure_ascii=False))


def _width(state: Mapping[str, Any]) -> float | None:
    q = state.get("robot0_gripper_qpos")
    if (
        isinstance(q, list)
        and len(q) == 2
        and all(isinstance(x, (int, float)) for x in q)
    ):
        return abs(float(q[0])) + abs(float(q[1]))
    return None


def _brief(value: Any, limit: int = 160) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit] + "..."


class BraceModel(BaselineModel):
    """BRACE's trigger, gate, mode and budget loop around the worker (see the module docstring)."""

    name = "brace"

    def __init__(
        self,
        worker: Model,
        senior: Model,
        *,
        templates: Mapping[str, Any],
        scorer: Callable[[Observation], float],
        params: BraceParams | None = None,
        **kwargs: Any,
    ) -> None:
        missing = [k for k in TEMPLATE_KEYS if k not in templates]
        if missing:
            raise ValueError(f"BRACE templates lack {missing}")
        self.t = templates
        self.p = params or BraceParams()
        self.scorer = scorer
        super().__init__(
            worker,
            senior,
            config={
                "params": self.p.config(),
                "prompts_sha256": templates_sha256(templates),
            },
            **kwargs,
        )
        self.controller = self.p.controller()
        self.state = BraceState()
        self.clock: int | None = (
            None  # the request count when the controller clock started
        )
        self.last_replan_step = -1
        self.replan_cycles = 0
        self.suppressed = 0
        self.last_plan_latency_ms: float | None = None
        self.score_at_last_replan = 0.0
        self.stall_steps = 0
        self.errors_in_row = 0
        self.history: list[str] = []
        self.replans: list[str] = []
        self.plans = 0
        self.last_obs: Observation | None = None
        self.success = False
        self.task_language = ""
        self._scanned = 0
        self._pending = False
        self._signature: tuple | None = None
        self._steps_seen: set[int] = set()
        #: The controller step in progress: its t, the plan note and the give-up replans.
        self.turn: dict[str, Any] | None = None
        #: The replanning call waiting for the agent to execute its file reads.
        self.pending: PlannerCall | None = None

    # -- observations ----------------------------------------------------------

    def _scan(self, messages: list[ModelMessage]) -> None:
        found = events(messages)
        fresh = [e for e in found[self._scanned :] if e.call_id not in self.planner_ids]
        self._scanned = len(found)
        changed = False
        for event in fresh:
            result = event.result
            if event.tool in self.act_tools:
                failed = event.kind == "retry" or result_error(result) is not None
                self.errors_in_row = self.errors_in_row + 1 if failed else 0
            obs = self.observe(result)
            if obs is not None:
                self.last_obs = obs
                self.success = obs.success
                if obs.language:
                    self.task_language = obs.language
                if obs.step not in self._steps_seen:
                    self._steps_seen.add(obs.step)
                    signature = self._sig(obs)
                    changed = changed or self._moved(self._signature, signature)
                    self._signature = signature
            if self._pending:
                self.history.append(self._history_line(event, obs))
        if self._pending:
            self.stall_steps = 0 if changed else self.stall_steps + 1
            self._pending = False
        keep = 2 * self.p.max_history
        if len(self.history) > keep:
            self.history = self.history[-keep:]

    @staticmethod
    def _sig(obs: Observation) -> tuple:
        state = obs.state
        return (
            tuple(state.get("robot0_eef_pos") or ()),
            tuple(state.get("robot0_base_pos") or ()),
            _width(state),
            json.dumps(obs.progress, sort_keys=True, default=str),
            obs.success,
        )

    @staticmethod
    def _moved(before: tuple | None, after: tuple) -> bool:
        if before is None or before[3:] != after[3:]:
            return True
        for a, b in ((before[0], after[0]), (before[1], after[1])):
            if len(a) == len(b) and a and math.dist(a, b) >= MOVE_M:
                return True
        return (
            before[2] is not None
            and after[2] is not None
            and abs(before[2] - after[2]) >= FINGERS_M
        )

    def _history_line(self, event: Any, obs: Observation | None) -> str:
        t = self.worker_steps - 1 - (self.clock or 0)
        result = event.result
        if event.kind == "retry":
            outcome = "error: the arguments were rejected"
        elif "error" in result:
            outcome = f"error: {str(result['error'])[:120]}"
        else:
            outcome = "ok"
        line = f"t={t} action={event.tool} result={outcome}"
        if obs is not None:
            line += f" step={obs.step} succ={obs.success}"
            if obs.progress is not None:
                line += f" task_progress={_brief(obs.progress, 200)}"
            if obs.extra.get("grasp") is not None:
                line += f" grasp={obs.extra['grasp']}"
        return line

    def _score(self) -> float:
        return 0.0 if self.last_obs is None else float(self.scorer(self.last_obs))

    # -- the context and the planner call ----------------------------------------

    def _context(self, mode: str) -> str:
        obs = self.last_obs
        state = obs.state if obs is not None else {}
        recent = self.history[-self.p.max_history :] if self.p.max_history > 0 else []
        return self.t["context"].format(
            task=self.task,
            instruction=self.task_language or "(not yet observed)",
            step=None if obs is None else obs.step,
            success=bool(obs is not None and obs.success),
            task_progress=_brief(None if obs is None else obs.progress, 4000),
            objects=_brief(
                list((obs.extra if obs is not None else {}).get("objects") or []), 1000
            ),
            base=_brief([round(v, 3) for v in state.get("robot0_base_pos") or []]),
            eef=_brief([round(v, 3) for v in state.get("robot0_eef_pos") or []]),
            gripper=None if _width(state) is None else round(_width(state), 4),
            history="\n".join(recent) or "none",
            replans="\n".join(self.replans) or "(none)",
            mode=self.t["modes"][mode],
        )

    def _call_for(
        self, decision: BraceDecision, t: int, trigger_type: str
    ) -> PlannerCall:
        context = self._context(decision.mode)
        prompt = structured_prompt(
            self.t["role"],
            self.t["goal"],
            self.t["backstory"],
            context,
            self.t["task_step"],
        )
        words = max(1, len(prompt.split()))
        call = PlannerCall(
            f"{self.t['preamble']}\n\n{prompt}",
            PLANNER_MODES[decision.mode],
            reads_left=self.p.planner_read_rounds,
            extra={
                "brace_t": t,
                "mode": decision.mode,
                "trigger_type": trigger_type,
                "prompt_words": words,
                "token_budget": decision.token_budget,
            },
        )
        return call

    def _planned(self, call: PlannerCall, text: str, t: int) -> str:
        """Record a finished replanning call; the plan note for the worker."""
        mode, trigger_type = call.extra["mode"], call.extra["trigger_type"]
        latency_ms = call.latency_s * 1000.0
        self.last_plan_latency_ms = latency_ms
        self.score_at_last_replan = self._score()
        output = StructuredOutput.parse(text)
        self.plans += 1
        patches = "; ".join(
            p.strip().replace("\n", " ")[:80] for p in output.plan_patches[:2]
        )
        self.replans.append(
            f"- replan={self.plans} t={t} trigger={trigger_type} mode={mode} lat_ms={latency_ms:.1f} patches={patches}"
        )
        self.mark(
            "plan",
            t=t,
            plan=self.plans,
            mode=mode,
            latency_ms=round(latency_ms, 1),
            slo_violation=latency_ms > self.p.slo_ms,
            requests=call.round,
            prompt_words=call.extra["prompt_words"],
            token_budget=call.extra["token_budget"],
            patches=len(output.plan_patches),
            conflicts=len(output.conflicts),
            observations=len(output.observations),
        )
        return self.t["plan_note"].format(
            plan=self.plans,
            mode=mode,
            trigger=trigger_type,
            patches="\n".join(
                f"{i + 1}. {p}" for i, p in enumerate(output.plan_patches)
            )
            or "(none)",
            conflicts="\n".join(f"- {c}" for c in output.conflicts) or "(none)",
            observations="\n".join(f"- {o}" for o in output.observations) or "(none)",
        )

    def _step(self, t: int, *, giveup: bool) -> PlannerCall | None:
        """One controller step at ``t``; the replanning call when the mode calls the planner."""
        if giveup:
            periodic, failure = False, True
        else:
            periodic = periodic_trigger(
                t=t,
                interval_steps=self.p.replan_interval_steps,
                last_replan_step=self.last_replan_step,
            )
            failure = self.errors_in_row >= self.p.failure_errors
        deadlock = (
            self.p.deadlock_window_steps > 0
            and self.stall_steps >= self.p.deadlock_window_steps
        )
        allow = allow_trigger(
            t=t,
            last_replan_step=self.last_replan_step,
            trigger_cooldown_steps=self.p.trigger_cooldown_steps,
        )
        if not (periodic or failure or deadlock):
            return None
        trigger = build_trigger_dict(
            periodic=periodic, failure=failure, deadlock=deadlock
        )
        if not allow:
            self.suppressed += 1
            self.mark("suppressed", t=t, trigger=trigger)
            return None
        self.last_replan_step = t
        self.replan_cycles += 1
        if failure and not giveup:
            self.errors_in_row = 0  # these results triggered once
        trigger_type = trigger_type_primary(
            periodic=periodic, failure=failure, deadlock=deadlock
        )
        progress = self._score() - self.score_at_last_replan
        telemetry = {
            "clarification_budget_turns": 0,
            "churn": bool(
                self.last_plan_latency_ms is not None
                and float(self.last_plan_latency_ms) > float(self.p.slo_ms)
            ),
            "progress": float(progress),
            "lat_total_ms": self.last_plan_latency_ms,
        }
        before = dataclasses.asdict(self.state)
        decision, self.state = self.controller.step(
            state=self.state,
            trigger=trigger,
            telemetry=telemetry,
            remaining_budget=self.p.token_budget,
            num_agents=1,
        )
        called = decision.mode in PLANNER_MODES
        self.mark(
            "decision",
            t=t,
            cycle=self.replan_cycles,
            trigger=trigger,
            trigger_type=trigger_type,
            giveup=giveup,
            telemetry=telemetry,
            state_before=before,
            decision=dataclasses.asdict(decision),
            state_after=dataclasses.asdict(self.state),
            planner_called=called,
        )
        if not called:
            # The RoboFactory runner: a deferred or reused trigger's latency is the
            # (zero-cost) decision itself.
            self.last_plan_latency_ms = 0.0
            return None
        return self._call_for(decision, t, trigger_type)

    # -- routing -------------------------------------------------------------------

    async def route(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse:
        self._scan(messages)
        if self.clock is None:
            if not plan_due(messages, self.requests, self.p.plan_fallback_request):
                return await self.call_worker(
                    messages, model_settings, params, reason="brace_observe"
                )
            self.clock = self.worker_steps
            self.mark("clock", observed=self.last_obs is not None)
        if self.turn is None:
            t = self.worker_steps - self.clock
            self.turn = {"t": t, "note": None, "giveups": 0}
            self.pending = self._step(t, giveup=False)
        turn = self.turn
        while True:
            if self.pending is not None:
                reply = await self.planner_turn(
                    self.pending, messages, model_settings, params
                )
                if isinstance(reply, ModelResponse):
                    return reply  # the planner's file reads; the call continues next request
                turn["note"] = self._planned(self.pending, reply, turn["t"])
                self.pending = None
            note = turn["note"]
            sent = with_note(messages, note) if note else messages
            response = await self.call_worker(
                sent, model_settings, params, classify=self._classify
            )
            finish = finish_args(response)
            if (
                finish is None
                or str(finish.get("status", "")).lower() == "success"
                or self.success
            ):
                break
            again = None
            if turn["giveups"] < MAX_GIVEUP_REPLANS:
                turn["giveups"] += 1
                again = self._step(turn["t"], giveup=True)
            if again is None:
                self.mark("giveup_passed", t=turn["t"], status=finish.get("status"))
                break
            self.pending = again
        self.turn = None
        self._pending = True
        return labeled(response, note) if note else response

    def _classify(self, response: ModelResponse) -> str | None:
        finish = finish_args(response)
        if (
            finish is not None
            and str(finish.get("status", "")).lower() != "success"
            and not self.success
        ):
            return "brace_giveup"
        return None


def prompt_words(text: str) -> int:
    """BRACE's token proxy (``approx_tokens``: whitespace words)."""
    return max(1, len(str(text).split()))
