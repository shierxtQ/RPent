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

"""HSP-Plan (You, Wei and Lee, IEEE ARSO 2026) on the worker/senior pair (``RPENT_BASELINE=hsp_plan``).

The paper's three layers, as this wrapper runs them:

- **High-level planning** (paper Sec. II-A, Fig. 1-2): the senior (the LLM) writes
  a PDDL problem for a predefined domain from the task instruction, the newest
  observation and the scene-graph memory. It plans on the shared conversation
  with the memory corpus, as the escalation senior does
  (:meth:`~rpent.planner.baselines.BaselineModel.planner_turn`): first when the
  escalation's plan rule holds (memory and the initial scene read, or request
  ``plan_fallback_request``), with up to ``planner_read_rounds`` rounds of file
  reads per planning round. :mod:`rpent.planner.pddl` checks it
  against the domain and searches a plan (the paper uses Fast Downward); an
  invalid problem or one without a plan goes back to the senior with the
  planner's message, at most ``verify_attempts`` times per round. The plan's
  actions are the verified sub-goals.
- **Mid-level execution** (Sec. II-B, Fig. 3): the worker (the MLM) executes one
  sub-goal at a time. Each request it sees the robot's instructions, the task
  message, its own turns since the sub-goal began (earlier sub-goals' turns are
  left out: the bounded context) and a note with (i) the sub-goal, (ii) its
  symbolic state and (iii) the local scene-graph slice. It reports
  ``[SUBGOAL DONE]`` or ``[SUBGOAL FAILED]``; that reply is not executed. A
  sub-goal fails after ``subgoal_steps`` executor steps, after
  ``stagnation_steps`` consecutive steps without a state change, at an invalid
  action (an error or rejected arguments of a tool that acts on the robot, not of
  a perception or file tool), at a failure report, at a
  ``finish`` without success, or when the plan ends without success. Each
  failure returns control to the senior for replanning from the full scene
  graph, at most ``max_replans`` times per episode (Sec. III); the next failure
  ends the episode (``finish`` with status ``stuck``).
- **Scene-graph memory** (Sec. II-C): predicate-style relations from the plan's
  symbolic state (its :init, updated by the effects of achieved sub-goals) and
  from execution outcomes (every recorded step's robot state, task progress
  when the robot reports it, success, grasp outcome, scene objects and last
  action); the newest observation overrides a relation. The worker's slice keeps
  the relations of the sub-goal's objects, the agent and its place (``hops`` =
  1) updated in the last ``tau`` = 5 steps.

The pre-registered sensitivity variant (``RPENT_BASELINE=hsp_plan_sens``,
:class:`HspPlanSensModel`, :meth:`HspParams.sensitivity`) changes three
things and nothing else: the step limits fit the full replanning budget into
the protocol's turn cap (25 and 15); the executor's corpus reads stay in the
bounded context across sub-goal changes (``keep_corpus_reads``); an executor
``finish(success)`` while the plan runs and the task is not done is a
``[SUBGOAL DONE]`` report (``finish_as_report``).

Where the paper leaves a value or a mechanism open (the sub-goal step limit,
the verification attempts, what "state unchanged" and "invalid action" mean for
the robot's tools, how sub-goal completion is detected), the choice is listed
in the baselines' port specification.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.settings import ModelSettings

from rpent.planner import pddl
from rpent.planner.baselines import (
    PLANNER_LABEL,
    READ_TEMPLATE_KEYS,
    READ_TOOLS,
    BaselineModel,
    Observation,
    PlannerCall,
    events,
    finish_args,
    labeled,
    plan_due,
    reply_text,
    result_error,
    sha256_text,
    with_note,
)

SUBGOAL_DONE = "[SUBGOAL DONE]"
SUBGOAL_FAILED = "[SUBGOAL FAILED]"
#: How a sub-goal ends (``subgoal_end.why``); every reason but ``achieved`` is a failure.
ENDINGS = (
    "achieved",
    "step_limit",
    "stagnation",
    "invalid_action",
    "reported",
    "giveup",
    "plan_exhausted",
)
#: A recorded step changed the state: the end effector (or a mobile base) moved at
#: least this far (the escalation wrapper's stall span), or the fingers this much.
MOVE_M = 0.01
FINGERS_M = 0.003
#: The sensitivity variant's switches (HspParams fields that are off for hsp_plan).
SENSITIVITY_SWITCHES = ("keep_corpus_reads", "finish_as_report")
#: The text that marks the executor's earlier corpus reads kept across sub-goal changes (the variant).
EARLIER_READS_LABEL = "[harness] Memory and guide files you read earlier in this episode, kept across sub-goal changes:"
#: The template keys a prompt set must define.
TEMPLATE_KEYS = (
    "plan",
    "replan",
    "revise",
    "subgoal",
    "complete",
    "gloss",
    *READ_TEMPLATE_KEYS,
)


@dataclasses.dataclass(frozen=True)
class HspParams:
    """The thresholds of the port (paper values where it states them)."""

    subgoal_steps: int = 50
    stagnation_steps: int = 30
    max_replans: int = 3
    verify_attempts: int = 3
    tau: int = 5
    hops: int = 1
    #: Fallback request index for the opening plan turn (``PLAN_FALLBACK_REQUEST``).
    plan_fallback_request: int = 6
    #: Rounds of corpus file reads one planning round may hand to the agent.
    planner_read_rounds: int = 3
    #: Sensitivity variant: the executor's corpus reads stay in the bounded context across sub-goal changes.
    keep_corpus_reads: bool = False
    #: Sensitivity variant: an executor finish(success) while the plan runs (task not done) is a [SUBGOAL DONE].
    finish_as_report: bool = False

    def config(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        # The variant's switches appear only when on, so hsp_plan's config row is unchanged.
        for key in SENSITIVITY_SWITCHES:
            if not out[key]:
                del out[key]
        return out

    @classmethod
    def sensitivity(cls, turn_cap: int = 100) -> HspParams:
        """The pre-registered sensitivity variant's values (the rules are in the port specification).

        The full replanning budget fits the protocol's turn cap: ``subgoal_steps =
        floor(turn_cap / (max_replans + 1))``; ``stagnation_steps`` keeps the paper's
        30-of-50 ratio: ``round(30 * subgoal_steps / 50)``.
        """
        base = cls()
        steps = turn_cap // (base.max_replans + 1)
        return dataclasses.replace(
            base,
            subgoal_steps=steps,
            stagnation_steps=round(30 * steps / 50),
            keep_corpus_reads=True,
            finish_as_report=True,
        )


@dataclasses.dataclass
class _Round:
    """A planning round in progress: the plan or a replan, with its revisions."""

    why: tuple[str, str] | None
    reads_left: int
    attempt: int = 1
    previous: str | None = None
    feedback: str | None = None
    call: PlannerCall | None = None


def templates_sha256(templates: Mapping[str, Any]) -> str:
    return sha256_text(json.dumps(templates, sort_keys=True, ensure_ascii=False))


@dataclasses.dataclass
class Subgoal:
    action: pddl.GroundAction | None
    text: str
    gloss: str
    effects: str


@dataclasses.dataclass
class Relation:
    text: str
    nodes: tuple[str, ...]
    step: int
    source: str


class SceneGraph:
    """Predicate-style relations with the step they were last updated at."""

    def __init__(self) -> None:
        self.relations: dict[str, Relation] = {}

    def put(
        self, key: str, text: str, nodes: tuple[str, ...], step: int, source: str
    ) -> None:
        self.relations[key] = Relation(text, nodes, step, source)

    def sync_believed(
        self, atoms: frozenset[pddl.Atom], step: int, source: str
    ) -> None:
        """Make the symbolic relations those of ``atoms``; changed ones get ``step``."""
        keep = {f"sym:{pddl._atom_text(a)}": a for a in atoms}
        for key in [
            k for k in self.relations if k.startswith("sym:") and k not in keep
        ]:
            del self.relations[key]
        for key, atom in keep.items():
            if key not in self.relations:
                self.put(
                    key,
                    pddl._atom_text(atom),
                    tuple(atom[1:]) or ("agent",),
                    step,
                    source,
                )

    def observe(
        self, tool: str, result: Mapping[str, Any], obs: Observation, step: int
    ) -> None:
        """Relations from one recorded-step tool result (an execution outcome)."""
        state = obs.state
        base = state.get("robot0_base_pos")
        if isinstance(base, list) and len(base) >= 2:
            self.put(
                "obs:base",
                f"base_at(agent) = [{base[0]:.2f}, {base[1]:.2f}]",
                ("agent",),
                step,
                "observed",
            )
        eef = state.get("robot0_eef_pos")
        if isinstance(eef, list) and len(eef) == 3:
            self.put(
                "obs:eef",
                f"eef_at(agent) = [{eef[0]:.2f}, {eef[1]:.2f}, {eef[2]:.2f}]",
                ("agent",),
                step,
                "observed",
            )
        width = _width(state)
        if width is not None:
            shape = "shut" if width < FINGERS_M else "apart"
            self.put(
                "obs:gripper",
                f"gripper(agent) = {shape} {width:.3f} m",
                ("agent",),
                step,
                "observed",
            )
        for name in obs.extra.get("objects") or ():
            self.put(
                f"obs:object:{name}",
                f"in_scene({name})",
                (str(name),),
                step,
                "observed",
            )
        log = result.get("log") if isinstance(result.get("log"), Mapping) else {}
        command = (
            log.get("command") if isinstance(log.get("command"), Mapping) else None
        )
        outcome = log.get("result") if isinstance(log.get("result"), Mapping) else {}
        if tool != "view_env_state" and command is not None:
            status = "error" if outcome.get("error") or result.get("error") else "ok"
            self.put(
                "obs:last_action",
                f"last_action(agent) = {tool} -> {status}",
                ("agent",),
                step,
                "observed",
            )
            held = obs.extra.get("grasp")
            if held is not None:
                self.put(
                    "obs:holding",
                    f"grasp_after({tool}) = {held}",
                    ("agent",),
                    step,
                    "observed",
                )
        for key, value in (obs.progress or {}).items():
            if isinstance(value, (bool, int, float)):
                shown = json.dumps(
                    round(value, 3) if isinstance(value, float) else value
                )
                self.put(
                    f"obs:progress:{key}",
                    f"progress({key}) = {shown}",
                    ("task",),
                    step,
                    "observed",
                )
        self.put(
            "obs:success",
            f"success(task) = {json.dumps(obs.success)}",
            ("task",),
            step,
            "observed",
        )

    def slice(self, nodes: set[str], *, now: int, tau: int) -> list[str]:
        """Relations touching ``nodes`` (one hop) updated in the last ``tau`` steps."""
        return [
            r.text
            for r in self.relations.values()
            if r.step > now - tau and nodes & set(r.nodes)
        ]

    def full(self) -> list[str]:
        return [
            f"{r.text}   @step {r.step} ({r.source})" for r in self.relations.values()
        ]


def _width(state: Mapping[str, Any]) -> float | None:
    q = state.get("robot0_gripper_qpos")
    if (
        isinstance(q, list)
        and len(q) == 2
        and all(isinstance(x, (int, float)) for x in q)
    ):
        return abs(float(q[0])) + abs(float(q[1]))
    return None


def _signature(obs: Observation) -> tuple:
    state = obs.state
    return (
        tuple(state.get("robot0_eef_pos") or ()),
        tuple(state.get("robot0_base_pos") or ()),
        _width(state),
        json.dumps(obs.progress, sort_keys=True, default=str),
        obs.success,
    )


def _changed(before: tuple | None, after: tuple) -> bool:
    if before is None:
        return True
    if before[3:] != after[3:]:
        return True
    for a, b in ((before[0], after[0]), (before[1], after[1])):
        if len(a) == len(b) and a and math.dist(a, b) >= MOVE_M:
            return True
    if (
        before[2] is not None
        and after[2] is not None
        and abs(before[2] - after[2]) >= FINGERS_M
    ):
        return True
    return False


def effects_text(action: pddl.GroundAction) -> str:
    parts = [pddl._atom_text(a) for a in sorted(action.add)]
    parts += [f"not {pddl._atom_text(a)}" for a in sorted(action.delete)]
    return ", ".join(parts) or "(no change)"


class HspPlanModel(BaselineModel):
    """HSP-Plan's planner-verifier-executor loop around the worker (see the module docstring)."""

    name = "hsp_plan"

    def __init__(
        self,
        worker: Model,
        senior: Model,
        *,
        templates: Mapping[str, Any],
        domain: str,
        params: HspParams | None = None,
        **kwargs: Any,
    ) -> None:
        missing = [k for k in TEMPLATE_KEYS if k not in templates]
        if missing:
            raise ValueError(f"HSP-Plan templates lack {missing}")
        self.t = templates
        self.p = params or HspParams()
        self.domain_text = domain
        self.domain = pddl.parse_domain(domain)
        super().__init__(
            worker,
            senior,
            config={
                "params": self.p.config(),
                "domain_sha256": sha256_text(domain),
                "prompts_sha256": templates_sha256(templates),
            },
            **kwargs,
        )
        self.phase = "observe"  # observe -> execute -> ended
        self.planning: _Round | None = None
        self.graph = SceneGraph()
        self.believed: frozenset[pddl.Atom] = frozenset()
        self.subgoals: list[Subgoal] = []
        self.current = 0
        self.ctx_start = 1
        self.steps_used = 0
        self.unchanged = 0
        self.invalid: str | None = None
        self.replans = 0
        self.outcomes: list[str] = []
        self.started_label = False
        self._scanned = 0
        self._pending = False
        self._signature: tuple | None = None
        self._steps_seen: set[int] = set()
        self.last_obs: Observation | None = None
        self.success = False
        self.task_language = ""

    # -- observations ----------------------------------------------------------

    def _scan(self, messages: list[ModelMessage]) -> None:
        found = events(messages)
        fresh = [e for e in found[self._scanned :] if e.call_id not in self.planner_ids]
        self._scanned = len(found)
        changed = False
        invalid = None
        for event in fresh:
            result = event.result
            acted = event.tool in self.act_tools
            if event.kind == "retry":
                if acted:
                    invalid = f"{event.tool}: the arguments were rejected"
                continue
            err = result_error(result) if acted else None
            if err is not None:
                invalid = f"{event.tool}: {err[:300]}"
            obs = self.observe(result)
            if obs is None:
                continue
            self.last_obs = obs
            self.success = obs.success
            if obs.language:
                self.task_language = obs.language
            self.graph.observe(event.tool, result, obs, step=self.worker_steps)
            if obs.step not in self._steps_seen:
                self._steps_seen.add(obs.step)
                signature = _signature(obs)
                changed = changed or _changed(self._signature, signature)
                self._signature = signature
        if self._pending:
            self.unchanged = 0 if changed else self.unchanged + 1
            if invalid:
                self.invalid = invalid
            self._pending = False

    def _observation_text(self) -> str:
        obs = self.last_obs
        if obs is None:
            return json.dumps({"step": None})
        state = obs.state
        shown: dict[str, Any] = {
            "step": obs.step,
            "task_language": obs.language or self.task_language,
        }
        shown["success"] = obs.success
        if obs.progress is not None:
            shown["task_progress"] = obs.progress
        for key in ("robot0_base_pos", "robot0_eef_pos"):
            if state.get(key) is not None:
                shown[key] = _rounded(state.get(key))
        shown["gripper_width_m"] = _rounded(_width(state))
        if obs.extra.get("objects"):
            shown["scene_objects"] = list(obs.extra["objects"])
        return json.dumps(shown, ensure_ascii=False)

    # -- the senior: plan, verify, revise ----------------------------------------

    def _verify(
        self, text: str | None
    ) -> tuple[bool, str, list[pddl.GroundAction], pddl.Problem | None]:
        if not text:
            return (
                False,
                "the reply contains no PDDL problem (define (problem ...) ...)",
                [],
                None,
            )
        try:
            problem = pddl.parse_problem(text, self.domain)
        except pddl.PddlError as exc:
            return (
                False,
                f"the problem does not fit the domain: {exc.feedback}",
                [],
                None,
            )
        result = pddl.search(self.domain, problem)
        if result.plan is None:
            return (
                False,
                f"the symbolic planner found no plan: {result.feedback}",
                [],
                problem,
            )
        if not result.plan:
            return (
                False,
                "the goal already holds in :init, but the task is not done (success is false): "
                "correct the :init or the :goal",
                [],
                problem,
            )
        return True, f"plan found ({len(result.plan)} actions)", result.plan, problem

    def _planner_prompt(
        self, why: tuple[str, str] | None, previous: str | None, feedback: str | None
    ) -> str:
        fields = {
            "task": self.task,
            "instruction": self.task_language or "(not yet observed)",
            "observation": self._observation_text(),
            "domain": self.domain_text.strip(),
            "graph": "\n".join(self.graph.full()) or "(empty)",
        }
        if why is None:
            text = self.t["plan"].format(**fields)
        else:
            done = [
                f"{i + 1}. {s.text}: {o}"
                for i, (s, o) in enumerate(zip(self.subgoals, self.outcomes))
            ]
            text = self.t["replan"].format(
                **fields,
                failed=self.subgoals[min(self.current, len(self.subgoals) - 1)].text
                if self.subgoals
                else "(none)",
                why=why[0],
                detail=why[1][:800] or "-",
                plan="\n".join(
                    f"{i + 1}. {s.text}" for i, s in enumerate(self.subgoals)
                )
                or "(none)",
                outcomes="\n".join(done) or "(none)",
                believed=" ".join(pddl._atom_text(a) for a in sorted(self.believed))
                or "(empty)",
                replan=self.replans,
                max_replans=self.p.max_replans,
            )
        if previous is not None:
            text += "\n\n" + self.t["revise"].format(
                previous=previous, feedback=feedback
            )
        return text

    def _begin(self, why: tuple[str, str] | None) -> None:
        self.planning = _Round(why=why, reads_left=self.p.planner_read_rounds)

    async def _plan(
        self,
        messages: list[ModelMessage],
        settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse | None:
        """Advance the planning round: the planner's file reads for the agent, or None when it is settled."""
        r = self.planning
        assert r is not None
        stage = "plan" if r.why is None else "replan"
        while True:
            if r.call is None:
                if r.attempt > 1:
                    reason = "hsp_revise"
                else:
                    reason = "hsp_plan" if r.why is None else "hsp_replan"
                r.call = PlannerCall(
                    self._planner_prompt(r.why, r.previous, r.feedback),
                    reason,
                    reads_left=r.reads_left,
                )
            reply = await self.planner_turn(r.call, messages, settings, params)
            r.reads_left = r.call.reads_left
            if isinstance(reply, ModelResponse):
                return reply
            r.call = None
            problem_text = pddl.extract_pddl(reply, "problem")
            ok, feedback, plan, problem = self._verify(problem_text)
            self.mark(
                "verify",
                round=stage,
                replan=self.replans,
                attempt=r.attempt,
                ok=ok,
                feedback=feedback[:1500],
                plan=[a.text() for a in plan] if ok else None,
                problem_sha256=sha256_text(problem_text) if problem_text else None,
                problem=problem_text[:6000] if problem_text else None,
            )
            if ok or r.attempt >= self.p.verify_attempts:
                self.planning = None
                self._settle(
                    r.why, plan if ok else [], problem if ok else None, messages
                )
                return None
            r.previous = (problem_text or reply or "(empty reply)")[:6000]
            r.feedback = feedback
            r.attempt += 1

    def _settle(
        self,
        why: tuple[str, str] | None,
        plan: list[pddl.GroundAction],
        problem: pddl.Problem | None,
        messages: list[ModelMessage],
    ) -> None:
        stage = "plan" if why is None else "replan"
        verified = bool(plan)
        if verified and problem is not None:
            self.believed = problem.init
            self.graph.sync_believed(
                problem.init, step=self.worker_steps, source="planner"
            )
            self.subgoals = [
                Subgoal(a, a.text(), self._gloss(a), effects_text(a)) for a in plan
            ]
        else:
            self.subgoals = [
                Subgoal(
                    None,
                    "(complete-task)",
                    self.t["gloss"]["complete-task"],
                    "state.success is true",
                )
            ]
        self.outcomes = []
        self.mark(
            "subgoals",
            round=stage,
            replan=self.replans,
            verified=verified,
            subgoals=[s.text for s in self.subgoals],
        )
        self._start(0, messages, keep_all=why is None)
        self.phase = "execute"

    def _gloss(self, action: pddl.GroundAction) -> str:
        template = self.t["gloss"].get(action.name)
        if template is None:
            return action.text()
        return template.format(*action.args)

    # -- sub-goals -----------------------------------------------------------------

    def _start(
        self, index: int, messages: list[ModelMessage], *, keep_all: bool = False
    ) -> None:
        self.current = index
        self.steps_used = 0
        self.unchanged = 0
        self.invalid = None
        self._pending = False
        self.started_label = False
        if keep_all:
            self.ctx_start = 1
        else:
            # From the worker's last action on (its result and any planner file reads after it).
            last = next(
                (
                    i
                    for i in range(len(messages) - 1, 0, -1)
                    if isinstance(messages[i], ModelResponse)
                    and not _planner_read(messages[i])
                ),
                None,
            )
            self.ctx_start = last if last is not None else max(1, self.ctx_start)
        if index < len(self.subgoals):
            sub = self.subgoals[index]
            self.mark(
                "subgoal_start", index=index + 1, of=len(self.subgoals), action=sub.text
            )

    def _bounded(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        if self.ctx_start <= 1 or self.ctx_start >= len(messages):
            return messages
        kept = (
            self._earlier_reads(messages[1 : self.ctx_start])
            if self.p.keep_corpus_reads
            else []
        )
        return [messages[0], *kept, *messages[self.ctx_start :]]

    def _earlier_reads(self, dropped: list[ModelMessage]) -> list[ModelMessage]:
        """The executor's corpus reads among ``dropped`` turns, as one labeled exchange (the variant).

        A read is a ``READ_TOOLS`` call of a worker turn whose ``path`` the robot
        marks as the corpus or the guides (``corpus_path``), with its tool return.
        The latest read of each (tool, path) is kept, in the order of the reads.
        """
        if self.corpus_path is None:
            return []
        returns = {
            part.tool_call_id: part
            for message in dropped
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        }
        latest: dict[tuple[str, str], ToolCallPart] = {}
        for message in dropped:
            if not isinstance(message, ModelResponse) or _planner_read(message):
                continue
            for part in message.parts:
                if (
                    not isinstance(part, ToolCallPart)
                    or part.tool_name not in READ_TOOLS
                ):
                    continue
                try:
                    path = str(part.args_as_dict().get("path") or "")
                except ValueError:
                    continue
                if self.corpus_path(path) and part.tool_call_id in returns:
                    latest.pop((part.tool_name, path), None)
                    latest[(part.tool_name, path)] = part
        if not latest:
            return []
        calls = list(latest.values())
        return [
            ModelResponse(parts=[TextPart(EARLIER_READS_LABEL), *calls]),
            ModelRequest(parts=[returns[c.tool_call_id] for c in calls]),
        ]

    def _agent_state(self) -> str:
        own = [
            pddl._atom_text(a)
            for a in sorted(self.believed)
            if a[0] in ("robot-at", "holding", "hand-empty")
        ]
        seen = [
            r.text
            for k, r in self.graph.relations.items()
            if k in ("obs:base", "obs:gripper", "obs:holding")
        ]
        return (
            "believed: "
            + (" ".join(own) or "(none)")
            + "; observed: "
            + ("; ".join(seen) or "(none)")
        )

    def _note(self) -> str:
        if self.success or self.current >= len(self.subgoals):
            return self.t["complete"]
        sub = self.subgoals[self.current]
        nodes = {"agent"}
        if sub.action is not None:
            nodes |= set(sub.action.args)
        nodes |= {a[1] for a in self.believed if a[0] == "robot-at" and len(a) > 1}
        local = self.graph.slice(nodes, now=self.worker_steps, tau=self.p.tau)
        return self.t["subgoal"].format(
            index=self.current + 1,
            total=len(self.subgoals),
            action=sub.text,
            gloss=sub.gloss,
            effects=sub.effects,
            state=self._agent_state(),
            slice="\n".join(local) or "(no relation updated in the last steps)",
            tau=self.p.tau,
            steps=self.steps_used,
            limit=self.p.subgoal_steps,
            done=SUBGOAL_DONE,
            failed=SUBGOAL_FAILED,
        )

    def _finish_report(self, finish: Mapping[str, Any]) -> bool:
        """Whether a ``finish`` is the variant's [SUBGOAL DONE] report (success claimed while the plan runs)."""
        return (
            self.p.finish_as_report
            and str(finish.get("status", "")).lower() == "success"
            and not self.success
            and self.current < len(self.subgoals)
        )

    def _classify(self, response: ModelResponse) -> str | None:
        finish = finish_args(response)
        if finish is not None:
            if self._finish_report(finish):
                return "hsp_report"
            if str(finish.get("status", "")).lower() == "success" or self.success:
                return None
            return "hsp_giveup"
        text = reply_text(response)
        reporting = not self.success and self.current < len(self.subgoals)
        if reporting and (SUBGOAL_DONE in text or SUBGOAL_FAILED in text):
            return "hsp_report"
        if reporting and not any(isinstance(p, ToolCallPart) for p in response.parts):
            return "hsp_noaction"
        return None

    def _fail(self, why: str, detail: str) -> bool:
        """Report a failed sub-goal; open a replanning round when the budget lasts (True), else end (False)."""
        if why != "plan_exhausted":
            self.outcomes.append(f"failed ({why})")
            self.mark(
                "subgoal_end",
                index=self.current + 1,
                of=len(self.subgoals),
                why=why,
                steps=self.steps_used,
                unchanged=self.unchanged,
                detail=detail[:600],
            )
        if self.replans >= self.p.max_replans:
            self.mark("end", why="replan_budget", failure=why)
            self.phase = "ended"
            return False
        self.replans += 1
        self.mark("replan_start", replan=self.replans, why=why)
        self._begin((why, detail))
        return True

    def _achieved(
        self, messages: list[ModelMessage], detail: str, *, via: str | None = None
    ) -> None:
        sub = self.subgoals[self.current]
        if sub.action is not None:
            self.believed = pddl.apply(self.believed, sub.action)
            self.graph.sync_believed(
                self.believed, step=self.worker_steps, source="effect"
            )
        self.outcomes.append("achieved")
        self.mark(
            "subgoal_end",
            index=self.current + 1,
            of=len(self.subgoals),
            why="achieved",
            steps=self.steps_used,
            unchanged=self.unchanged,
            detail=detail[:600],
            **({"via": via} if via else {}),
        )
        self._start(self.current + 1, messages)

    def _ended(self) -> ModelResponse:
        return ModelResponse(
            parts=[
                TextPart(
                    f"[harness] HSP-Plan: a sub-goal failed after {self.p.max_replans} replanning "
                    "attempts; the episode ends."
                ),
                ToolCallPart(
                    "finish",
                    {
                        "status": "stuck",
                        "summary": f"HSP-Plan stopped: {self.p.max_replans} replanning attempts "
                        "used and the plan failed again.",
                    },
                ),
            ],
            model_name="hsp-plan-harness",
        )

    def _executed(self, response: ModelResponse) -> ModelResponse:
        """A worker action the agent executes: one step of the current sub-goal."""
        if self.current < len(self.subgoals):
            self.steps_used += 1
            self._pending = True
            if not self.started_label:
                self.started_label = True
                sub = self.subgoals[self.current]
                return labeled(
                    response,
                    f"[HSP-Plan sub-goal {self.current + 1}/{len(self.subgoals)}] {sub.text}: {sub.gloss}",
                )
        return response

    # -- routing -------------------------------------------------------------------

    async def route(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse:
        self._scan(messages)
        if self.phase == "ended":
            return self._ended()
        if self.phase == "observe" and self.planning is None:
            if not plan_due(messages, self.requests, self.p.plan_fallback_request):
                return await self.call_worker(
                    messages, model_settings, params, reason="hsp_observe"
                )
            self._begin(None)
        # Bounded: every round of the loop either returns or ends a sub-goal, and
        # replans are bounded, so at most (sub-goals + 1) x (replans + 1) rounds.
        for _ in range(10_000):
            if self.planning is not None:
                handoff = await self._plan(messages, model_settings, params)
                if handoff is not None:
                    return handoff
            if self.phase == "ended":
                return self._ended()
            failure = None
            if not self.success and self.current < len(self.subgoals):
                if self.invalid:
                    failure = ("invalid_action", self.invalid)
                elif self.unchanged >= self.p.stagnation_steps:
                    failure = (
                        "stagnation",
                        f"no state change in {self.unchanged} consecutive steps",
                    )
                elif self.steps_used >= self.p.subgoal_steps:
                    failure = (
                        "step_limit",
                        f"{self.steps_used} steps without achieving the sub-goal",
                    )
            elif not self.success:
                failure = (
                    "plan_exhausted",
                    "every sub-goal was reported achieved, but state.success is false",
                )
                self.mark("plan_exhausted", subgoals=len(self.subgoals))
            if failure is not None:
                if not self._fail(*failure):
                    return self._ended()
                continue
            response = await self.call_worker(
                with_note(self._bounded(messages), self._note()),
                model_settings,
                params,
                classify=self._classify,
            )
            finish = finish_args(response)
            if finish is not None:
                if self._finish_report(finish):
                    # The variant: a success claim while the plan runs is a [SUBGOAL DONE] (not executed).
                    summary = str(finish.get("summary", ""))[:400]
                    self._achieved(
                        messages, f"finish(success): {summary}", via="finish"
                    )
                    continue
                if str(finish.get("status", "")).lower() == "success" or self.success:
                    return self._executed(response)
                if not self._fail("giveup", str(finish.get("summary", ""))):
                    self.mark("giveup_passed", status=finish.get("status"))
                    return response
                continue
            text = reply_text(response)
            if self.current < len(self.subgoals) and not self.success:
                if SUBGOAL_FAILED in text:
                    if not self._fail("reported", text):
                        return self._ended()
                    continue
                if SUBGOAL_DONE in text:
                    self._achieved(messages, text)
                    continue
                if not any(isinstance(p, ToolCallPart) for p in response.parts):
                    # Neither an action nor a report: an invalid action (Sec. II-B).
                    detail = (
                        "the executor replied without an action or a report: "
                        + text[:300]
                    )
                    if not self._fail("invalid_action", detail):
                        return self._ended()
                    continue
            return self._executed(response)
        raise RuntimeError("HSP-Plan routing did not settle")


class HspPlanSensModel(HspPlanModel):
    """The pre-registered sensitivity variant of HSP-Plan (``RPENT_BASELINE=hsp_plan_sens``).

    The same method, prompts, domain, planner and event schema (its events are
    ``hsp_plan`` rows) with :meth:`HspParams.sensitivity`.
    """

    name = "hsp_plan_sens"
    mark_key = "hsp_plan"

    def __init__(
        self, *args: Any, params: HspParams | None = None, **kwargs: Any
    ) -> None:
        super().__init__(*args, params=params or HspParams.sensitivity(), **kwargs)


def _planner_read(response: ModelResponse) -> bool:
    first = response.parts[0] if response.parts else None
    return isinstance(first, TextPart) and first.content == PLANNER_LABEL


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, list):
        return [round(v, 3) if isinstance(v, float) else v for v in value]
    return value
