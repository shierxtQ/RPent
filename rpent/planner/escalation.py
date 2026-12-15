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

"""Worker-led API planning with event-triggered senior turns (opt-in).

Enabled by ``RPENT_ESCALATION=1`` for ``--planner api``. The model built from
``--model``/``--base-url`` is the worker and runs most requests. The senior
shares the same conversation and takes the next request only when:

- ``plan``: memory and the initial state have been read (or at request 6);
- ``stall``: the last four motion results moved the end effector < 1 cm;
- ``errors``: the last ``errors`` tool results (default 2) reported an error;
- ``checkin``: the worker has made ``checkin`` requests since the senior;
- ``giveup``: the worker proposed ``finish`` without success. Its reply is
  dropped and the senior decides that turn (at most ``max_vetoes`` times).

``stall``, ``errors`` and ``checkin`` are skipped while the senior already has
``max_share`` of all requests. Senior environment variables:
``RPENT_ESCALATION_MODEL``, ``RPENT_ESCALATION_BASE_URL``,
``RPENT_ESCALATION_KEY_ENV``, ``RPENT_ESCALATION_REASONING_EFFORT`` (default
``low``), ``RPENT_ESCALATION_CHECKIN`` (default 12) and
``RPENT_ESCALATION_MAX_SHARE`` (default 0.2); ``RPENT_ESCALATION_ERRORS``
(default 2) sets how many consecutive tool errors trigger the senior;
``RPENT_CLOUD_CORRECTIONS`` names a file (the task's cloud correction memory)
appended to every senior note, control turns included, and never shown to the
worker. Every request is logged to ``escalation.jsonl`` in the run output
directory; its first row (``config``) records the routing settings in use.

``RPENT_ESCALATION_SENIOR_MAX_IMAGES`` (optional) keeps only that many of the
newest images in senior requests. The shared history is bounded by image
bytes, which lets long runs with small frames carry about 100 images; the
senior gateway rejects requests above 64-80 images (HTTP 400
``image_compression_failed``). Worker requests are unchanged.

Optional mechanisms (off by default; each can be switched on alone):

- ``RPENT_ESCALATION_PLAN=0`` skips the ``plan`` turn.
- ``RPENT_ESCALATION_STOP_VERDICT=N``: from its N-th check-in on, the senior is
  also asked whether the task can still be completed and to end the episode when
  it cannot. If the senior writes a failure audit via ``write_text_file`` first
  (per the two-step episode-end protocol), it immediately receives a follow-up
  turn (reason ``stop_finish``, exempt from ``max_share``, capped at 2 turns if
  it writes a second audit file) to call ``finish(status='failure')`` itself.
- ``RPENT_ESCALATION_PLAN_FILES`` (paths joined by ``os.pathsep``): the
  ``plan`` turn receives these files in full, so the senior's strategy is built
  from the task memory instead of whatever the worker happened to read.
- ``RPENT_ESCALATION_TAKEOVER=K``: at a check-in, error, stall or give-up turn
  the senior may start its reply with ``[TAKE CONTROL]``; it then answers the
  next K requests (reason ``control``) unless it starts a reply with
  ``[HAND BACK]``. ``RPENT_ESCALATION_MAX_TAKEOVERS`` (default 4) bounds the
  takeovers per run. Control turns are not counted against ``max_share``.
- ``RPENT_ESCALATION_VLA_TAKEOVER=1`` (RoboCasa; not with ``TAKEOVER``): once
  planned, a VLA skill call (``rldx_skill``/``rldx_arm``) whose result shows
  neither success nor task progress hands the senior the following requests
  (reason ``vla_takeover``): it makes every tool call itself, with the shared
  history, until a tool result shows task progress, for at most
  ``RPENT_ESCALATION_VLA_TAKEOVER_TMAX`` requests (default 8). Then the usual
  routing resumes, the check-in count starting from the takeover's last
  request. ``RPENT_ESCALATION_VLA_TAKEOVER_MAX`` (default 4) bounds the
  takeovers per run; ``RPENT_ESCALATION_VLA_TAKEOVER_TASK`` names the task
  whose progress table (:mod:`robots.robocasa.progress`) judges the progress
  between consecutive recorded steps: success, task progress, or a new grasp
  of a task object (read from the step's own tool result). Takeover requests
  are not counted against ``max_share``, and the senior's ``finish`` during
  one is not reviewed; the log records each takeover's start, end and any
  such finish. ``RPENT_ESCALATION_VLA_TAKEOVER_TRIGGER=random`` (default
  ``vla_fail``) is its timing control: instead of after a VLA call without
  progress, a takeover (reason ``random_takeover``) starts at each request
  after the plan turn and outside a takeover with probability
  ``RPENT_ESCALATION_VLA_TAKEOVER_P``, drawn from the sha256 of
  ``RPENT_ESCALATION_VLA_TAKEOVER_KEY`` and the request number
  (:func:`takeover_draw`), so the log can be checked draw by draw; everything
  else is the same.
- Lightweight trigger settings (RoboCasa final-test ``brace_lite`` and
  ``hsp_lite`` arms; each unset by default, and then nothing changes):
  ``RPENT_ESCALATION_MAX_VETOES`` (default 3) bounds the give-up vetoes;
  ``RPENT_ESCALATION_STALL=off`` turns the ``stall`` trigger off, and
  ``first_frame`` replaces it: the last ``STALL_WINDOW`` (4) fresh results of
  state-changing calls that carry the end-effector position, each within
  ``STALL_SPAN_M`` (1 cm) of the window's first; ``RPENT_ESCALATION_TIME_REPLAN_S``
  (seconds) gives the senior the first request at least that long after the
  wrapper was built, and then again that long after each such turn (reason
  ``time_replan``, after the plan turn). With the Qwen API-wait rule on
  (``RPENT_QWEN_WAIT=1``) that time is the running budget's new-rule active time
  (:mod:`rpent.planner.timing`), counted from the budget's start: the config row
  names the clock (``time_replan_clock``), and each such senior row logs the
  active time it fired at, its due time and its wall time (``wall_s``).
- ``RPENT_BASELINE=hsp_plan``, ``brace``, ``cope`` or ``routellm`` (RoboCasa;
  not with the takeovers, cloud corrections or plan files): a published method
  (:mod:`rpent.planner.baselines`) replaces this routing; the worker and the
  senior are built as above, ``RPENT_BASELINE_TASK`` names the task, and
  ``RPENT_ESCALATION_SENIOR_MAX_IMAGES`` caps the senior's images as here.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import os
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseStreamEvent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from rpent.planner import timing as timing_

MOTION_TOOLS = frozenset(
    {
        "move_to",
        "move_pose",
        "move_to_pair",
        "action_pair",
        "pi0_pick",
        "pi0_doubled",
        "pick",
        "rotate_pitch",
        "rotate_wrist",
    }
)
STALL_WINDOW = 4
STALL_SPAN_M = 0.01
#: ``RPENT_ESCALATION_STALL`` values: no stall trigger, or the first-frame window of act results.
STALL_MODES = ("off", "first_frame")
#: The senior's reason of a timed replanning turn (``RPENT_ESCALATION_TIME_REPLAN_S``).
TIME_REPLAN = "time_replan"
#: The timed replan's clock with the Qwen API-wait rule on: the budget's new-rule active time.
TIME_REPLAN_CLOCK = "active_new"
PLAN_FALLBACK_REQUEST = 6
SENIOR_LABEL = "[senior planner guidance]"
TAKE_CONTROL = "[TAKE CONTROL]"
HAND_BACK = "[HAND BACK]"
#: Senior turns that may hand control to the senior (not ``plan`` or ``control``).
TAKEOVER_REASONS = frozenset({"stall", "errors", "checkin", "giveup"})
#: Routing reason of the requests the senior answers after an unproductive VLA call.
VLA_TAKEOVER = "vla_takeover"
#: Routing reason of the requests the senior answers in a takeover at a random request.
RANDOM_TAKEOVER = "random_takeover"
#: How a takeover is started: after a VLA call without progress, or at random requests.
TAKEOVER_TRIGGERS = {"vla_fail": VLA_TAKEOVER, "random": RANDOM_TAKEOVER}
#: VLA skill tools whose unproductive calls start a VLA takeover (RoboCasa RLDX).
VLA_TOOLS = frozenset({"rldx_skill", "rldx_arm"})

#: ``(task_progress before, task_progress after, success before, success after)``
#: -> the progress event between two recorded steps, or ``None``.
ProgressEvent = Callable[[Any, Any, bool, bool], "str | None"]
#: ``(previous step's (task_progress, success) or None, the step's tool result, held
#: object before)`` -> (whether the step newly holds a task object, held object after).
GraspEvent = Callable[[Any, Mapping[str, Any], Any], "tuple[bool, Any]"]


def takeover_draw(key: str, request: int) -> float:
    """The uniform number in [0, 1) of ``request`` of the run named ``key``.

    The first 8 bytes of ``sha256("<key>|<request>")`` as a big-endian integer,
    divided by 2**64: the same on every machine and in every process.
    """
    digest = hashlib.sha256(f"{key}|{request}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


@dataclasses.dataclass(frozen=True)
class VlaTakeover:
    """Settings of the VLA takeover (``RPENT_ESCALATION_VLA_TAKEOVER=1``).

    Attributes:
        progress_event: Judges the progress between two recorded steps.
        tmax: Senior requests per takeover at most.
        max_takeovers: Takeovers per run at most.
        task: The task whose progress table ``progress_event`` applies.
        predicates: Required predicates of that table (0: flags and counters).
        tools: Tools whose unproductive calls start a takeover.
        grasp_event: Judges whether a step newly holds a task object, which also
            counts as progress; ``None`` counts task progress only.
        trigger: ``vla_fail`` (after a VLA call without progress) or ``random``.
        p: The probability of a random takeover at each eligible request.
        key: Names the run in the random draws (:func:`takeover_draw`).
    """

    progress_event: ProgressEvent
    tmax: int = 8
    max_takeovers: int = 4
    task: str = ""
    predicates: int = 0
    tools: frozenset[str] = VLA_TOOLS
    grasp_event: GraspEvent | None = None
    trigger: str = "vla_fail"
    p: float = 0.0
    key: str = ""

    def __post_init__(self) -> None:
        if self.tmax < 1 or self.max_takeovers < 1:
            raise ValueError("invalid VLA takeover budget")
        if self.trigger not in TAKEOVER_TRIGGERS:
            raise ValueError(f"unknown takeover trigger {self.trigger!r}")
        if self.trigger == "random" and (not 0 < self.p <= 1 or not self.key):
            raise ValueError("a random takeover needs 0 < p <= 1 and a key")
        if self.trigger != "random" and (self.p or self.key):
            raise ValueError("p and key apply to the random trigger only")

    @property
    def reason(self) -> str:
        """The routing reason of the takeover requests."""
        return TAKEOVER_TRIGGERS[self.trigger]

    def config(self) -> dict[str, Any]:
        """The settings as the config row logs them."""
        out = {
            "tmax": self.tmax,
            "max": self.max_takeovers,
            "task": self.task,
            "predicates": self.predicates,
            "tools": sorted(self.tools),
            "trigger": self.trigger,
            "grasp": self.grasp_event is not None,
        }
        if self.trigger == "random":
            out.update(p=self.p, key=self.key)
        return out


def _results(messages: list[ModelMessage]) -> Iterator[tuple[str, dict]]:
    """Yield (tool name, parsed JSON result) for tool returns, oldest first."""
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if not isinstance(part, ToolReturnPart):
                continue
            content = part.content if isinstance(part.content, list) else [part.content]
            parsed: dict = {}
            for item in content:
                if isinstance(item, dict):
                    parsed = item
                    break
                if isinstance(item, str):
                    try:
                        value = json.loads(item)
                    except ValueError:
                        continue
                    if isinstance(value, dict):
                        parsed = value
                        break
            yield part.tool_name, parsed


def _eef(result: dict) -> list[float] | None:
    state = result.get("state")
    pos = state.get("robot0_eef_pos") if isinstance(state, dict) else None
    if isinstance(pos, list) and len(pos) == 3:
        return [float(v) for v in pos]
    return None


def _acted(tool: str, result: dict) -> bool:
    """Whether a tool result is a state-changing call's: its ``log.command.action`` is the tool itself.

    The toolkit's state capture after every non-readonly tool records the command,
    so an act's result names its own tool; ``view_env_state`` shows a recorded
    step whose command is an earlier act's.
    """
    log = result.get("log")
    command = log.get("command") if isinstance(log, dict) else None
    return isinstance(command, dict) and command.get("action") == tool


def _recorded_step(result: dict) -> tuple[int, dict, bool] | None:
    """(step, task_progress, success) of a tool result that shows a recorded step."""
    step, progress = result.get("step"), result.get("task_progress")
    if (
        isinstance(step, int)
        and not isinstance(step, bool)
        and isinstance(progress, dict)
    ):
        return step, progress, bool(result.get("success"))
    return None


def _finish_args(response: ModelResponse) -> dict | None:
    for part in response.parts:
        if isinstance(part, ToolCallPart) and part.tool_name == "finish":
            try:
                return part.args_as_dict()
            except ValueError:
                return {}
    return None


def _giveup(response: ModelResponse) -> dict | None:
    for part in response.parts:
        if isinstance(part, ToolCallPart) and part.tool_name == "finish":
            try:
                args = part.args_as_dict()
            except ValueError:
                args = {}
            if str(args.get("status", "")).lower() != "success":
                return args
    return None


#: Maximum consecutive ``stop_finish`` follow-up turns after a stop-verdict audit write.
MAX_STOP_FINISH_TURNS = 2


def _is_failure_audit_write(response: ModelResponse) -> bool:
    """True when the senior only called ``write_text_file`` with a structured failure audit.

    Live tool arguments are untruncated, so we require explicit top-level JSON
    fields (``status``/``outcome`` == ``"failure"`` or ``success`` is ``False``)
    and avoid text-regex heuristics that could match negations or progress notes.
    """
    tool_parts = [p for p in response.parts if isinstance(p, ToolCallPart)]
    if not tool_parts or not all(p.tool_name == "write_text_file" for p in tool_parts):
        return False
    for part in tool_parts:
        try:
            args = part.args_as_dict()
        except ValueError:
            args = {}
        body = args.get("content") or args.get("text") or args.get("body")
        if not isinstance(body, str):
            continue
        try:
            parsed = json.loads(body)
        except ValueError:
            continue
        if not isinstance(parsed, dict):
            continue
        st = str(parsed.get("status", "")).lower()
        outc = str(parsed.get("outcome", "")).lower()
        is_fail = st == "failure" or outc == "failure" or parsed.get("success") is False
        is_succ = st == "success" or outc == "success" or parsed.get("success") is True
        if is_fail and not is_succ:
            return True
    return False


def _last_write_failed(messages: list[ModelMessage]) -> bool:
    """True if the most recent ``write_text_file`` tool return reported an error."""
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            if isinstance(part, ToolReturnPart) and part.tool_name == "write_text_file":
                if getattr(part, "is_error", False):
                    return True
                content = (
                    part.content if isinstance(part.content, list) else [part.content]
                )
                for item in content:
                    if isinstance(item, dict) and "error" in item:
                        return True
                    if isinstance(item, str):
                        try:
                            val = json.loads(item)
                        except ValueError:
                            continue
                        if isinstance(val, dict) and "error" in val:
                            return True
                return False
    return False


def _reply_text(response: ModelResponse) -> str:
    return "\n".join(p.content for p in response.parts if isinstance(p, TextPart))


def _first_line(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s:
            return s
    return ""


def load_plan_memory(paths: list[str]) -> str:
    """The listed files in full, each under a ``=== <parent>/<name> ===`` heading."""
    blocks = []
    for raw in paths:
        path = Path(raw)
        name = f"{path.parent.name}/{path.name}"
        try:
            blocks.append(f"=== {name} ===\n{path.read_text(errors='replace').strip()}")
        except OSError:
            blocks.append(f"=== {name} === (not present)")
    return "\n\n".join(blocks)


def _has_tool_call(response: ModelResponse) -> bool:
    return any(isinstance(part, ToolCallPart) for part in response.parts)


def _object_roots(params: ModelRequestParameters) -> ModelRequestParameters:
    """Restore object-typed tool roots for strict OpenAI-compatible endpoints.

    The API planner relaxes numeric leaves for providers that quote numbers,
    and that relaxation also widens the root to ``["object", "string"]``.
    OpenAI Responses rejects any function whose parameters root is not an
    object, so the senior receives the same tools with an object root.
    """

    def fix(tool):
        schema = tool.parameters_json_schema
        if schema.get("type") == "object":
            return tool
        return dataclasses.replace(
            tool, parameters_json_schema={**schema, "type": "object"}
        )

    return dataclasses.replace(
        params,
        function_tools=[fix(t) for t in params.function_tools],
        output_tools=[fix(t) for t in params.output_tools],
    )


def _append_note(messages: list[ModelMessage], note: str) -> list[ModelMessage]:
    """Copy of ``messages`` with ``note`` added to the newest request."""
    out = list(messages)
    for index in range(len(out) - 1, -1, -1):
        if isinstance(out[index], ModelRequest):
            out[index] = dataclasses.replace(
                out[index], parts=[*out[index].parts, UserPromptPart(note)]
            )
            break
    return out


def _prepend_initial_note(
    messages: list[ModelMessage], note: str
) -> list[ModelMessage]:
    """Copy of ``messages`` with ``note`` added to the first request (prefix-cache stable)."""
    out = list(messages)
    for index, msg in enumerate(out):
        if isinstance(msg, ModelRequest):
            out[index] = dataclasses.replace(
                msg, parts=[*msg.parts, UserPromptPart(note)]
            )
            break
    return out


@dataclasses.dataclass
class _ReplayStream(StreamedResponse):
    """Present an already completed response through the streaming interface."""

    _response: ModelResponse = dataclasses.field(kw_only=True)

    def __post_init__(self) -> None:
        self._usage = self._response.usage
        self.provider_response_id = self._response.provider_response_id
        self.provider_details = self._response.provider_details
        self.finish_reason = self._response.finish_reason

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        for index, part in enumerate(self._response.parts):
            yield self._parts_manager.handle_part(vendor_part_id=index, part=part)

    async def close_stream(self) -> None:
        pass

    @property
    def model_name(self) -> str:
        return self._response.model_name or ""

    @property
    def provider_name(self) -> str | None:
        return self._response.provider_name

    @property
    def provider_url(self) -> str | None:
        return self._response.provider_url

    @property
    def timestamp(self) -> datetime:
        return self._response.timestamp


def _newest_images(messages: list[ModelMessage], keep: int) -> list[ModelMessage]:
    """Copy of ``messages`` with all but the ``keep`` newest images replaced by a note."""
    located = [
        (mi, pi, ii)
        for mi, message in enumerate(messages)
        if isinstance(message, ModelRequest)
        for pi, part in enumerate(message.parts)
        if isinstance(part, UserPromptPart) and isinstance(part.content, list)
        for ii, item in enumerate(part.content)
        if isinstance(item, BinaryContent) and item.media_type.startswith("image/")
    ]
    drop = set(located[: max(0, len(located) - keep)])
    if not drop:
        return messages
    out = list(messages)
    for mi in sorted({mi for mi, _, _ in drop}):
        parts = list(out[mi].parts)
        for pi, part in enumerate(parts):
            if any((mi, pi, ii) in drop for ii in range(len(part.content or ()))):
                parts[pi] = dataclasses.replace(
                    part,
                    content=[
                        "[earlier camera image omitted for the senior]"
                        if (mi, pi, ii) in drop
                        else item
                        for ii, item in enumerate(part.content)
                    ],
                )
        out[mi] = dataclasses.replace(out[mi], parts=parts)
    return out


class EscalationModel(WrapperModel):
    """Route each request to the worker, or to the senior on an escalation event."""

    def __init__(
        self,
        worker: Model,
        senior: Model,
        *,
        worker_settings: dict[str, Any] | None = None,
        senior_settings: dict[str, Any] | None = None,
        checkin: int = 12,
        max_share: float = 0.2,
        max_vetoes: int = 3,
        plan: bool = True,
        errors: int = 2,
        corrections: str = "",
        log_path: Path | None = None,
        senior_max_images: int | None = None,
        plan_memory: str | None = None,
        takeover: int = 0,
        max_takeovers: int = 4,
        vla_takeover: VlaTakeover | None = None,
        stall: str | None = None,
        time_replan_s: float | None = None,
        stop_verdict: int = 0,
        worker_corrections: bool = False,
        worker_adaptive_think: bool = False,
    ) -> None:
        super().__init__(worker)
        if checkin < 1 or not 0 < max_share <= 1 or max_vetoes < 0 or errors < 1:
            raise ValueError("invalid escalation budget")
        if stall is not None and stall not in STALL_MODES:
            raise ValueError(
                f"stall must be one of {STALL_MODES} (or unset), got {stall!r}"
            )
        if time_replan_s is not None and not (
            isinstance(time_replan_s, (int, float))
            and math.isfinite(time_replan_s)
            and time_replan_s > 0
        ):
            raise ValueError(
                f"time_replan_s must be positive seconds, got {time_replan_s!r}"
            )
        if takeover < 0 or max_takeovers < 0:
            raise ValueError("invalid takeover budget")
        if takeover and vla_takeover is not None:
            raise ValueError("the check-in takeover and the VLA takeover are exclusive")
        self.senior = senior
        self.worker_settings = worker_settings or {}
        self.senior_settings = senior_settings or {}
        self.checkin = checkin
        self.max_share = max_share
        self.max_vetoes = max_vetoes
        self.errors = errors
        self.corrections = corrections.strip()
        self.log_path = log_path
        self.senior_max_images = senior_max_images
        self.plan_memory = plan_memory
        self.takeover = takeover
        self.max_takeovers = max_takeovers
        if stop_verdict < 0:
            raise ValueError("invalid stop verdict start")
        self.stop_verdict = stop_verdict
        self.worker_corrections = bool(worker_corrections)
        self.worker_adaptive_think = bool(worker_adaptive_think)
        # Check-in turns the senior has taken so far.
        self.checkins = 0
        # Remaining consecutive senior follow-up turns to call finish() after a stop-verdict audit write (capped at MAX_STOP_FINISH_TURNS).
        self.stop_finish_left = 0
        self.stop_finish_checkin = 0
        self.takeovers = 0
        # Requests left in the current takeover, and requests the senior answered in control.
        self.control_left = 0
        self.control_requests = 0
        self.requests = 0
        self.senior_requests = 0
        self.since_senior = 0
        # Without a plan turn, the senior first joins on another event.
        self.planned = not plan
        self.vetoes = 0
        # Tool results already reviewed by the senior do not trigger again.
        self.reviewed_results = 0
        self.vla_takeover = vla_takeover
        #: The stall trigger's mode: None (the window centre, motion tools), "off", "first_frame".
        self.stall = stall
        #: Timed replanning: the interval, and when the next one is due. On wall time
        #: (time.monotonic(), from the wrapper's construction), or, with the Qwen API-wait
        #: rule on (RPENT_QWEN_WAIT=1), on the running budget's new-rule active time
        #: (rpent.planner.timing; request_clock.jsonl's active_new_s): TIME_REPLAN_CLOCK.
        self.time_replan_s = time_replan_s
        self.replan_clock = (
            TIME_REPLAN_CLOCK
            if time_replan_s is not None and timing_.qwen_wait_enabled()
            else None
        )
        self._started = 0.0 if self.replan_clock else time.monotonic()
        self.next_time_replan = (
            self._started + time_replan_s if time_replan_s is not None else None
        )
        self.time_replans = 0
        # What the trigger saw for the current request's senior row (a stall window, a time replan).
        self._seen: dict[str, Any] | None = None
        # VLA takeovers started, requests answered in them, and the current one.
        self.vla_takeovers = 0
        self.vla_requests = 0
        self._vla_active = False
        self._vla_turns = 0
        # Recorded steps seen in tool results (step -> task_progress, success),
        # and the tool results already scanned for them.
        self._vla_states: dict[int, tuple[dict, bool]] = {}
        self._vla_scanned = 0
        # The held object after the newest recorded step (the grasp judge's state).
        self._vla_held: Any = (False, None)
        # The first row states the routing this run uses, so an experiment can
        # check its switches from the log alone.
        config_row: dict[str, Any] = {
            "worker": worker.model_name,
            "senior": senior.model_name,
            "plan": plan,
            "checkin": checkin,
            "errors": errors,
            "max_share": max_share,
            "max_vetoes": max_vetoes,
            "corrections_chars": len(self.corrections),
            "corrections_sha256": (
                hashlib.sha256(self.corrections.encode("utf-8")).hexdigest()
                if self.corrections
                else None
            ),
            "senior_max_images": senior_max_images,
            "plan_memory_chars": len(plan_memory) if plan_memory else 0,
            "takeover": takeover,
            "max_takeovers": max_takeovers,
        }
        if vla_takeover is not None:
            config_row["vla_takeover"] = vla_takeover.config()
        # Only when set, so the row of a run without them is the row earlier code wrote.
        if stall is not None:
            config_row["stall"] = stall
        if time_replan_s is not None:
            config_row["time_replan_s"] = time_replan_s
        if self.replan_clock:
            config_row["time_replan_clock"] = self.replan_clock
        if self.worker_corrections:
            config_row["worker_corrections"] = True
        if self.worker_adaptive_think:
            config_row["worker_adaptive_think"] = True
        self._log({"config": config_row})
        if stop_verdict:
            self._log({"stop_verdict_from_checkin": stop_verdict})

    # -- routing ---------------------------------------------------------------

    def _trigger(self, messages: list[ModelMessage]) -> str | None:
        self._seen = None
        if self.stop_finish_left > 0:
            return "stop_finish"
        if self.control_left > 0:
            return "control"
        results = list(_results(messages))
        if not self.planned:
            names = {name for name, _ in results}
            if {
                "read_text_file",
                "view_env_state",
            } <= names or self.requests + 1 >= PLAN_FALLBACK_REQUEST:
                return "plan"
            return None
        if self.next_time_replan is not None:
            budget = _budget_clock() if self.replan_clock else None
            if self.replan_clock and budget is None:
                now = None  # no budget is running: the active time is unknown, nothing is due
            else:
                now = budget.active_s() if budget is not None else time.monotonic()
            if now is not None and now >= self.next_time_replan:
                self._seen = {
                    "elapsed_s": round(now - self._started, 3),
                    "due_s": round(self.next_time_replan - self._started, 3),
                    "interval_s": self.time_replan_s,
                }
                if budget is not None:  # the active clock: also its wall time
                    self._seen.update(
                        clock=self.replan_clock, wall_s=round(budget.elapsed_s(), 3)
                    )
                self.next_time_replan = now + self.time_replan_s
                self.time_replans += 1
                return TIME_REPLAN
        if self.senior_requests >= self.max_share * (self.requests + 1):
            return None
        fresh = results[self.reviewed_results :]
        if self.stall is None:
            moves = [p for name, r in fresh if name in MOTION_TOOLS if (p := _eef(r))]
            if len(moves) >= STALL_WINDOW:
                window = moves[-STALL_WINDOW:]
                center = [sum(axis) / len(window) for axis in zip(*window)]
                if max(math.dist(p, center) for p in window) < STALL_SPAN_M:
                    return "stall"
        elif self.stall == "first_frame":
            frames = [p for name, r in fresh if _acted(name, r) if (p := _eef(r))]
            if len(frames) >= STALL_WINDOW:
                window = frames[-STALL_WINDOW:]
                moved = max(math.dist(p, window[0]) for p in window[1:])
                if moved < STALL_SPAN_M:
                    self._seen = {"frames": len(window), "max_disp_m": round(moved, 6)}
                    return "stall"
        if len(fresh) >= self.errors and all(
            "error" in r for _, r in fresh[-self.errors :]
        ):
            return "errors"
        if self.since_senior >= self.checkin:
            return "checkin"
        return None

    def _scan_steps(self, messages: list[ModelMessage]) -> list[dict[str, Any]]:
        """The recorded steps in tool results since the last request, oldest first.

        Each newly recorded step whose previous step was seen gets the progress
        event between the two (``judged``): task progress, else ``grasp`` when the
        step newly holds a task object; a step seen again (``view_env_state`` of
        an earlier step) is not judged again. The held object is carried over
        every newly recorded step.
        """
        assert self.vla_takeover is not None
        grasp = self.vla_takeover.grasp_event
        results = list(_results(messages))
        fresh = results[self._vla_scanned :]
        self._vla_scanned = len(results)
        seen = []
        for name, result in fresh:
            recorded = _recorded_step(result)
            if recorded is None:
                continue
            step, progress, success = recorded
            new = step not in self._vla_states
            judged = new and step - 1 in self._vla_states
            before = self._vla_states.get(step - 1) if judged else None
            event = None
            if judged:
                event = self.vla_takeover.progress_event(
                    before[0], progress, before[1], success
                )
            if grasp is not None and new:
                grasped, self._vla_held = grasp(before, result, self._vla_held)
                if event is None and grasped:
                    event = "grasp"
            self._vla_states[step] = (progress, success)
            seen.append(
                {
                    "tool": name,
                    "step": step,
                    "judged": judged,
                    "event": event,
                    "success": success,
                    "interrupted": bool(result.get("interrupted")),
                }
            )
        return seen

    def _vla_failure(self, seen: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The last VLA call among ``seen`` when neither it nor a later step progressed."""
        assert self.vla_takeover is not None
        calls = [
            i
            for i, s in enumerate(seen)
            if s["tool"] in self.vla_takeover.tools
            and s["judged"]
            and not s["interrupted"]
        ]
        if not calls:
            return None
        last = seen[calls[-1]]
        if last["success"] or any(s["event"] for s in seen[calls[-1] :]):
            return None
        return {"tool": last["tool"], "step": last["step"]}

    def _vla_route(self, messages: list[ModelMessage]) -> str | None:
        """The takeover reason when this request belongs to a takeover, else None.

        A takeover starts, once the plan turn is done and while the per-run
        budget lasts (not at the request where the previous one ended): with the
        ``vla_fail`` trigger after a request whose tool results end with an
        unproductive VLA call (not after a takeover request); with ``random``
        when the request's draw is below ``p``. It ends at the first request
        after a result with progress, or after ``tmax`` requests.
        """
        assert self.vla_takeover is not None
        takeover = self.vla_takeover
        seen = self._scan_steps(messages)
        if self._vla_active:
            # These results come from the takeover's own requests: they can end
            # it, but never start another one.
            event = next((s["event"] for s in seen if s["event"]), None)
            if event is None and self._vla_turns < takeover.tmax:
                return takeover.reason
            self._vla_active = False
            row: dict[str, Any] = {
                "request": self.requests + 1,
                "vla_takeover_end": self.vla_takeovers,
                "why": "progress" if event else "tmax",
                "turns": self._vla_turns,
            }
            if event:
                row["event"] = event
            self._log(row)
            return None
        if not self.planned or self.vla_takeovers >= takeover.max_takeovers:
            return None
        if takeover.trigger == "random":
            draw = takeover_draw(takeover.key, self.requests + 1)
            if draw >= takeover.p:
                return None
            after: dict[str, Any] = {"draw": draw, "p": takeover.p}
        else:
            failed = self._vla_failure(seen)
            if failed is None:
                return None
            after = failed
        self.vla_takeovers += 1
        self._vla_active, self._vla_turns = True, 0
        self._log(
            {
                "request": self.requests + 1,
                "vla_takeover": self.vla_takeovers,
                "after": after,
            }
        )
        return takeover.reason

    def _corrections_note(self) -> str:
        if not self.corrections:
            return ""
        return (
            "\nCloud correction memory for this task (your diagnoses and fixes from "
            "earlier episodes; apply an entry only when its situation matches):\n"
            + self.corrections
        )

    def _senior_note(
        self,
        reason: str,
        proposal: dict | None = None,
        *,
        write_failed: bool = False,
    ) -> str:
        if reason == RANDOM_TAKEOVER:
            assert self.vla_takeover is not None
            return (
                "[harness] You are the senior planner and in control of this episode "
                f"(takeover turn {self._vla_turns + 1} of at most "
                f"{self.vla_takeover.tmax}); the worker is paused. Review the latest "
                "results and images and make the next tool call yourself. Control "
                "returns to the worker at the first task progress."
            ) + self._corrections_note()
        if reason == VLA_TAKEOVER:
            assert self.vla_takeover is not None
            return (
                "[harness] You are the senior planner and in control of this episode "
                "since a VLA skill call ended without task progress (takeover turn "
                f"{self._vla_turns + 1} of at most {self.vla_takeover.tmax}); the "
                "worker is paused. Review the latest results and images and make the "
                "next tool call yourself. Control returns to the worker at the first "
                "task progress."
            ) + self._corrections_note()
        if reason == "stop_finish":
            if write_failed:
                status_line = (
                    "Your previous write_text_file call returned an error; fix or skip "
                    "the audit file, then call finish(status='failure') with a concise "
                    "summary of the cause to end the episode"
                )
            else:
                status_line = (
                    "Your failure audit write completed. Call finish(status='failure') "
                    "now with a concise summary of the cause to end the episode"
                )
            return (
                "[harness] You are the senior planner completing your stop verdict "
                f"(review number {self.stop_finish_checkin}). {status_line}; if you "
                "reconsidered after reviewing the latest state, state the updated plan "
                "and make the next tool call instead."
            ) + self._corrections_note()
        if reason == "control":
            turn = self.takeover - self.control_left + 1
            return (
                "[harness] You are in control of this episode (control turn "
                f"{turn} of {self.takeover}); the worker is paused. Review the latest "
                "results and images and make the next tool call yourself. Start your "
                f"reply with {HAND_BACK} once the worker can safely continue from here."
            ) + self._corrections_note()
        why = {
            "plan": "memory and the initial scene have been read; set the overall strategy",
            "stall": "the last robot motions barely moved the end effector",
            "errors": "the last tool calls returned errors",
            "checkin": "periodic review of the worker's progress",
            "giveup": "the worker proposed to end the episode without success",
            TIME_REPLAN: "the scheduled replanning time of this episode has come",
        }[reason]
        note = (
            "[harness] You are the senior planner. A faster worker model runs most "
            f"turns of this shared episode; you take this turn because {why}. Review "
            "the progress and the latest images, state the corrected plan in a few "
            "sentences for the worker, then make the next tool call yourself. Do not "
            "reply with text only."
        )
        note += self._corrections_note()
        if (
            reason == "checkin"
            and self.stop_verdict
            and self.checkins + 1 >= self.stop_verdict
        ):
            note += (
                f"\nThis is your review number {self.checkins + 1} of this episode. "
                "Before planning, judge whether the task can still be completed "
                "from the current state. If there has been no task progress since "
                "your previous review and you see no new approach that the "
                "available tools can carry out, or the scene is in a state they "
                "cannot recover from, end the episode now: write the required failure "
                "audit file first and you will immediately receive the next turn to "
                "call finish(status='failure') yourself (do not combine write_text_file "
                "and finish in the same turn; if no audit is required, call "
                "finish(status='failure') directly). Continuing a lost episode only "
                "costs time. If the task is still achievable, continue as usual."
            )
        if proposal is not None:
            summary = str(proposal.get("summary", ""))[:1200]
            note += (
                f"\nThe worker proposed finish(status={proposal.get('status')!r}): "
                f"{summary}\nIf the task can still be completed, keep working; "
                "otherwise call finish yourself."
            )
        if reason == "plan" and self.plan_memory:
            note += (
                "\nThe task memory for this run follows in full: references from an "
                "earlier solved episode of this task and cross-task lessons. Treat it "
                "as a procedural prior and re-ground every object, fixture and "
                "coordinate from the live observations. Write the plan for the worker "
                "as short numbered steps (the skill or primitive, the object or "
                "fixture, and how to confirm the step from task_progress), then make "
                "the first tool call yourself.\n\n" + self.plan_memory
            )
        if (
            reason in TAKEOVER_REASONS
            and self.takeover
            and self.takeovers < self.max_takeovers
        ):
            note += (
                "\nIf the episode is off track (no task progress over the recent "
                "attempts, the same skill repeated without effect, an object lost or "
                "misplaced, or the worker misreading the state), start your reply "
                f"with {TAKE_CONTROL}: you then make the next {self.takeover} "
                "requests yourself, and you can return control earlier by starting a "
                f"reply with {HAND_BACK}. If the worker is on track, give brief "
                "guidance and make one call as usual."
            )
        return note

    def _labeled(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """Mark senior responses so both models can tell guidance from work."""
        name = self.senior.model_name
        out = []
        for message in messages:
            if isinstance(message, ModelResponse) and (
                message.model_name or ""
            ).startswith(name):
                message = dataclasses.replace(
                    message, parts=[TextPart(SENIOR_LABEL), *message.parts]
                )
            out.append(message)
        return out

    @staticmethod
    def _merge_settings(
        base: ModelSettings | None, extra: dict[str, Any], *, senior: bool
    ) -> ModelSettings:
        settings: dict[str, Any] = dict(base or {})
        if senior:
            # The unified thinking flag is the worker's; the senior uses its own effort.
            settings.pop("thinking", None)
            settings.pop("extra_body", None)
        for key, value in extra.items():
            if key == "extra_body":
                settings["extra_body"] = {**(settings.get("extra_body") or {}), **value}
            else:
                settings[key] = value
        return settings  # type: ignore[return-value]

    def _should_worker_think(self, messages: list[ModelMessage]) -> str | None:
        """Selectively trigger Qwen worker thinking only on critical/recovery turns."""
        if self.requests > 0 and self.since_senior == 0:
            return "post_senior"
        if not messages:
            return None
        last = messages[-1]
        if not isinstance(last, ModelRequest):
            return None
        for name, res in _results([last]):
            inner = (
                (res.get("log") or {}).get("result")
                if isinstance(res.get("log"), dict)
                else None
            )
            payload = inner if isinstance(inner, dict) else res
            if "error" in res or "error" in payload:
                return "last_error"
            if (
                name in ("rldx_skill", "rldx_arm")
                and str(payload.get("status", "")).lower() == "cap"
                and not payload.get("grasped")
                and not payload.get("grasped_now")
            ):
                return "rldx_cap"
        return None

    async def _call(
        self,
        role: str,
        reason: str | None,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse:
        senior = role == "senior"
        model = self.senior if senior else self.wrapped
        extra = dict(self.senior_settings if senior else self.worker_settings)
        if senior:
            params = _object_roots(params)
            if self.senior_max_images is not None:
                messages = _newest_images(messages, self.senior_max_images)
        elif self.worker_corrections and self.corrections:
            messages = _prepend_initial_note(
                messages,
                "[task corrections] Verified lessons from earlier episodes of this "
                "task (apply an entry only when its situation matches):\n"
                + self.corrections,
            )
        started = time.monotonic()
        record: dict[str, Any] = {
            "request": self.requests + 1,
            "role": role,
            "reason": reason,
            "model": model.model_name,
        }
        if senior and self.corrections:
            record["corrections_chars"] = len(self.corrections)
        if senior and reason in ("stall", TIME_REPLAN) and self._seen is not None:
            record["seen"] = self._seen
        merged = self._merge_settings(model_settings, extra, senior=senior)
        if (
            not senior
            and self.worker_adaptive_think
            and "qwen" in model.model_name.lower()
        ):
            think_reason = (
                self._should_worker_think(messages) if reason is None else None
            )
            eb = dict(merged.get("extra_body") or {})
            eb.pop("enable_thinking", None)
            eb["chat_template_kwargs"] = {
                **(eb.get("chat_template_kwargs") or {}),
                "enable_thinking": bool(think_reason),
                "preserve_thinking": True,
            }
            merged["extra_body"] = eb
            if think_reason:
                record["worker_thinking"] = think_reason
        try:
            response = await model.request(
                self._labeled(messages),
                merged,
                params,
            )
        except Exception as exc:
            self._log(
                record
                | {
                    "latency_s": round(time.monotonic() - started, 3),
                    "error": f"{type(exc).__name__}: {exc}"[:2000],
                }
            )
            raise
        usage = response.usage
        self._log(
            record
            | {
                "latency_s": round(time.monotonic() - started, 3),
                "input_tokens": usage.input_tokens,
                "cached_input_tokens": usage.cache_read_tokens,
                "output_tokens": usage.output_tokens,
                "tools": [
                    p.tool_name for p in response.parts if isinstance(p, ToolCallPart)
                ],
            }
        )
        return response

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        reason = None
        if self.vla_takeover is not None:
            reason = self._vla_route(messages)
        if reason is None:
            reason = self._trigger(messages)
        if reason is None:
            response = await self._call(
                "worker", None, messages, model_settings, model_request_parameters
            )
            proposal = _giveup(response)
            if proposal is None or self.vetoes >= self.max_vetoes:
                self._advance(messages, senior=False)
                return response
            self.vetoes += 1
            self._log(
                {
                    "request": self.requests + 1,
                    "role": "worker",
                    "veto": self.vetoes,
                    "proposal": proposal,
                }
            )
            reason = "giveup"
        else:
            proposal = None

        note = self._senior_note(
            reason,
            proposal,
            write_failed=(reason == "stop_finish" and _last_write_failed(messages)),
        )
        if reason == "plan" and self.plan_memory:
            self._log(
                {
                    "request": self.requests + 1,
                    "plan_memory_chars": len(self.plan_memory),
                }
            )
        response = await self._call(
            "senior",
            reason,
            _append_note(messages, note),
            model_settings,
            model_request_parameters,
        )
        self.planned = True
        senior_direct_stop = _giveup(response) is not None
        senior_audit_write = (not senior_direct_stop) and _is_failure_audit_write(
            response
        )
        stop_finish_audit_chained = False
        if reason == "stop_finish":
            self.stop_finish_left -= 1
            if senior_audit_write and self.stop_finish_left > 0:
                stop_finish_audit_chained = True
            else:
                self.stop_finish_left = 0
        if reason == "checkin":
            self.checkins += 1
            if self.stop_verdict and self.checkins >= self.stop_verdict:
                if senior_audit_write:
                    self.stop_finish_left = MAX_STOP_FINISH_TURNS
                    self.stop_finish_checkin = self.checkins
                self._log(
                    {
                        "request": self.requests + 1,
                        "stop_verdict": self.checkins,
                        "stopped": senior_direct_stop,
                        "stopped_by": "senior" if senior_direct_stop else None,
                        "audit_written": senior_audit_write,
                    }
                )
        text = _reply_text(response)
        head = _first_line(text)
        if reason in (VLA_TAKEOVER, RANDOM_TAKEOVER):
            finish = _finish_args(response)
            if finish is not None:
                # Not reviewed (as when GPT-6 runs alone); recorded for the analysis.
                self._log(
                    {
                        "request": self.requests + 1,
                        "vla_takeover_finish": self.vla_takeovers,
                        "status": finish.get("status"),
                        "summary": str(finish.get("summary", ""))[:600],
                    }
                )
        elif reason == "control":
            self.control_left -= 1
            if HAND_BACK in head:
                self.control_left = 0
                self._log({"request": self.requests + 1, "hand_back": self.takeovers})
        elif (
            self.stop_finish_left == 0
            and reason in TAKEOVER_REASONS
            and self.takeover
            and self.takeovers < self.max_takeovers
            and TAKE_CONTROL in head
        ):
            self.takeovers += 1
            self.control_left = self.takeover
            self._log(
                {
                    "request": self.requests + 1,
                    "takeover": self.takeovers,
                    "after": reason,
                }
            )
        worker_stopped = False
        if not _has_tool_call(response):
            # A text-only reply would end the run; hand the guidance to the worker.
            guidance = "\n".join(
                p.content for p in response.parts if isinstance(p, TextPart)
            )
            if reason == "stop_finish":
                worker_note = (
                    f"{SENIOR_LABEL} {guidance}\n"
                    "The senior planner ended this episode after writing the failure "
                    "audit. Call finish(status='failure') now with a concise summary "
                    "of the cause."
                )
            else:
                worker_note = f"{SENIOR_LABEL} {guidance}"
            worker = await self._call(
                "worker",
                f"after_{reason}",
                _append_note(messages, worker_note),
                model_settings,
                model_request_parameters,
            )
            worker_stopped = _giveup(worker) is not None
            response = dataclasses.replace(
                worker, parts=[TextPart(f"{SENIOR_LABEL} {guidance}"), *worker.parts]
            )
        if reason == "stop_finish":
            stopped = senior_direct_stop or worker_stopped
            stopped_by = (
                "senior"
                if senior_direct_stop
                else ("worker" if worker_stopped else None)
            )
            self._log(
                {
                    "request": self.requests + 1,
                    "stop_finish": self.stop_finish_checkin,
                    "stopped": stopped,
                    "stopped_by": stopped_by,
                    "audit_written": stop_finish_audit_chained,
                }
            )
        self._advance(
            messages,
            senior=True,
            control=reason == "control",
            vla=reason in (VLA_TAKEOVER, RANDOM_TAKEOVER),
        )
        return response

    def _advance(
        self,
        messages: list[ModelMessage],
        *,
        senior: bool,
        control: bool = False,
        vla: bool = False,
    ) -> None:
        self.requests += 1
        if senior:
            if control:
                self.control_requests += 1
            elif vla:
                self.vla_requests += 1
                self._vla_turns += 1
            else:
                self.senior_requests += 1
            self.since_senior = 0
            self.reviewed_results = sum(1 for _ in _results(messages))
        else:
            self.since_senior += 1

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncIterator[StreamedResponse]:
        # Routing and vetoes need the complete reply, so stream a finished one.
        response = await self.request(
            messages, model_settings, model_request_parameters
        )
        yield _ReplayStream(
            model_request_parameters=model_request_parameters, _response=response
        )

    def _log(self, row: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _read_corrections(path: str | None) -> str:
    if not path or not Path(path).is_file():
        return ""
    return Path(path).read_text(encoding="utf-8")


def vla_takeover_from_env() -> VlaTakeover | None:
    """The VLA takeover when ``RPENT_ESCALATION_VLA_TAKEOVER=1``; otherwise None."""
    if os.environ.get("RPENT_ESCALATION_VLA_TAKEOVER") != "1":
        return None
    task = os.environ.get("RPENT_ESCALATION_VLA_TAKEOVER_TASK", "")
    # The progress table is RoboCasa's; it is imported only when the switch is on.
    from robots.robocasa import progress

    if task not in progress.REQ and task not in progress.UNLISTED:
        raise ValueError(
            "RPENT_ESCALATION_VLA_TAKEOVER=1 requires RPENT_ESCALATION_VLA_TAKEOVER_TASK "
            f"to name a Target50 task with a progress table, got {task!r}"
        )
    trigger = os.environ.get("RPENT_ESCALATION_VLA_TAKEOVER_TRIGGER") or "vla_fail"
    if trigger not in TAKEOVER_TRIGGERS:
        raise ValueError(
            f"RPENT_ESCALATION_VLA_TAKEOVER_TRIGGER must be one of {sorted(TAKEOVER_TRIGGERS)}, "
            f"got {trigger!r}"
        )
    random_trigger: dict[str, Any] = {}
    if trigger == "random":
        random_trigger = {
            "p": float(os.environ.get("RPENT_ESCALATION_VLA_TAKEOVER_P") or "nan"),
            "key": os.environ.get("RPENT_ESCALATION_VLA_TAKEOVER_KEY", ""),
        }
        if not 0 < random_trigger["p"] <= 1 or not random_trigger["key"]:
            raise ValueError(
                "RPENT_ESCALATION_VLA_TAKEOVER_TRIGGER=random requires "
                "RPENT_ESCALATION_VLA_TAKEOVER_P in (0, 1] and a non-empty "
                "RPENT_ESCALATION_VLA_TAKEOVER_KEY"
            )
    return VlaTakeover(
        progress_event=functools.partial(progress.progress_event, task),
        tmax=int(os.environ.get("RPENT_ESCALATION_VLA_TAKEOVER_TMAX", "8")),
        max_takeovers=int(os.environ.get("RPENT_ESCALATION_VLA_TAKEOVER_MAX", "4")),
        task=task,
        predicates=len(progress.REQ.get(task) or ()),
        grasp_event=functools.partial(progress.grasp_event, task),
        trigger=trigger,
        **random_trigger,
    )


def escalation_from_env(
    worker: Model,
    *,
    output_dir: str | Path,
    reasoning_effort: str,
    robot_name: str = "robocasa",
) -> Model:
    """Wrap ``worker`` when ``RPENT_ESCALATION=1``; otherwise return it unchanged."""
    if os.environ.get("RPENT_ESCALATION") != "1":
        return worker
    from rpent.planner.base import build_api_model
    from rpent.planner.prompt_cache import prompt_cache_from_env
    from rpent.planner.retry import retry_from_env

    model_id = os.environ.get("RPENT_ESCALATION_MODEL")
    key_env = os.environ.get("RPENT_ESCALATION_KEY_ENV")
    if not model_id or not key_env or not os.environ.get(key_env):
        raise ValueError(
            "RPENT_ESCALATION=1 requires RPENT_ESCALATION_MODEL and a non-empty "
            "credential named by RPENT_ESCALATION_KEY_ENV"
        )
    senior = retry_from_env(
        prompt_cache_from_env(
            build_api_model(
                model_id,
                os.environ.get("RPENT_ESCALATION_BASE_URL") or None,
                api_key=os.environ[key_env],
            )
        )
    )
    worker_settings = worker_settings_for(worker, reasoning_effort)
    senior_settings = {
        "openai_reasoning_effort": os.environ.get(
            "RPENT_ESCALATION_REASONING_EFFORT", "low"
        ),
        # Reasoning item ids do not survive turns written by the other model.
        "openai_send_reasoning_ids": False,
    }
    if os.environ.get("RPENT_BASELINE"):
        return _baseline(
            worker,
            senior,
            worker_settings,
            senior_settings,
            output_dir,
            robot_name=robot_name,
        )
    return EscalationModel(
        worker,
        senior,
        worker_settings=worker_settings,
        senior_settings=senior_settings,
        **_lite_triggers(),
        checkin=int(os.environ.get("RPENT_ESCALATION_CHECKIN", "12")),
        max_share=float(os.environ.get("RPENT_ESCALATION_MAX_SHARE", "0.2")),
        plan=os.environ.get("RPENT_ESCALATION_PLAN", "1") != "0",
        errors=int(os.environ.get("RPENT_ESCALATION_ERRORS", "2")),
        corrections=_read_corrections(os.environ.get("RPENT_CLOUD_CORRECTIONS")),
        log_path=Path(output_dir) / "escalation.jsonl",
        senior_max_images=(
            int(os.environ["RPENT_ESCALATION_SENIOR_MAX_IMAGES"])
            if os.environ.get("RPENT_ESCALATION_SENIOR_MAX_IMAGES")
            else None
        ),
        plan_memory=(
            load_plan_memory(plan_files.split(os.pathsep))
            if (plan_files := os.environ.get("RPENT_ESCALATION_PLAN_FILES"))
            else None
        ),
        takeover=int(os.environ.get("RPENT_ESCALATION_TAKEOVER", "0")),
        max_takeovers=int(os.environ.get("RPENT_ESCALATION_MAX_TAKEOVERS", "4")),
        vla_takeover=vla_takeover_from_env(),
        stop_verdict=int(
            (os.environ.get("RPENT_ESCALATION_STOP_VERDICT") or "").strip() or "0"
        ),
        worker_corrections=os.environ.get("RPENT_ESCALATION_WORKER_CORRECTIONS") == "1",
        worker_adaptive_think=os.environ.get("RPENT_WORKER_ADAPTIVE_THINK") == "1",
    )


def _budget_clock() -> Any:
    """The running planner budget's clock under the Qwen API-wait rule, or None.

    ``rpent.planner.timing.run_with_active_timeout`` registers it while a budget runs
    with the rule on; its ``active_s()`` is the new-rule active time that the request
    log records as ``active_new_s`` and its ``elapsed_s()`` the wall time.
    """
    return timing_._qwen.clock


def worker_settings_for(worker: Model, reasoning_effort: str) -> dict[str, Any]:
    """The worker's own request settings: Qwen's thinking is switched off at reasoning effort ``none``."""
    settings: dict[str, Any] = {}
    if reasoning_effort == "none" and "qwen" in worker.model_name.lower():
        settings["extra_body"] = {"enable_thinking": False}
    return settings


def _lite_triggers() -> dict[str, Any]:
    """The lightweight trigger settings that are set (none: the keyword arguments are left out)."""
    out: dict[str, Any] = {}
    vetoes = os.environ.get("RPENT_ESCALATION_MAX_VETOES")
    if vetoes:
        if not vetoes.isdigit():
            raise ValueError(
                f"RPENT_ESCALATION_MAX_VETOES must be a whole number, got {vetoes!r}"
            )
        out["max_vetoes"] = int(vetoes)
    stall = os.environ.get("RPENT_ESCALATION_STALL")
    if stall:
        if stall not in STALL_MODES:
            raise ValueError(
                f"RPENT_ESCALATION_STALL must be one of {STALL_MODES}, got {stall!r}"
            )
        out["stall"] = stall
    replan = os.environ.get("RPENT_ESCALATION_TIME_REPLAN_S")
    if replan:
        try:
            out["time_replan_s"] = float(replan)
        except ValueError:
            raise ValueError(
                f"RPENT_ESCALATION_TIME_REPLAN_S must be seconds, got {replan!r}"
            ) from None
    return out


def _baseline(
    worker: Model,
    senior: Model,
    worker_settings: dict[str, Any],
    senior_settings: dict[str, Any],
    output_dir: str | Path,
    *,
    robot_name: str = "robocasa",
) -> Model:
    """The published method ``RPENT_BASELINE`` names, in place of the escalation routing."""
    clashes = [
        name
        for name in (
            "RPENT_ESCALATION_VLA_TAKEOVER",
            "RPENT_ESCALATION_TAKEOVER",
            "RPENT_CLOUD_CORRECTIONS",
            "RPENT_ESCALATION_PLAN_FILES",
            "RPENT_ESCALATION_STALL",
            "RPENT_ESCALATION_TIME_REPLAN_S",
            "RPENT_ESCALATION_STOP_VERDICT",
            "RPENT_ESCALATION_WORKER_CORRECTIONS",
        )
        if os.environ.get(name) not in (None, "", "0")
    ]
    if os.environ.get("RPENT_ESCALATION_MAX_VETOES"):
        clashes.append("RPENT_ESCALATION_MAX_VETOES")
    if clashes:
        raise ValueError(
            f"RPENT_BASELINE replaces the escalation routing; unset {clashes}"
        )
    from rpent.planner.baselines import baseline_model

    images = os.environ.get("RPENT_ESCALATION_SENIOR_MAX_IMAGES")
    return baseline_model(
        os.environ["RPENT_BASELINE"],
        worker,
        senior,
        worker_settings=worker_settings,
        senior_settings=senior_settings,
        log_path=Path(output_dir) / "escalation.jsonl",
        task=os.environ.get("RPENT_BASELINE_TASK", ""),
        robot=os.environ.get("RPENT_BASELINE_ROBOT", robot_name),
        senior_max_images=int(images) if images else None,
    )
