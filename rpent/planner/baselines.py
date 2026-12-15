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

"""Published planner-executor baselines on the worker/senior pair (opt-in).

``RPENT_BASELINE`` (with ``RPENT_ESCALATION=1``, which builds the senior) replaces
the escalation routing by one of the published methods:

- ``hsp_plan``: HSP-Plan (You et al., IEEE ARSO 2026), :mod:`rpent.planner.hsp_plan`;
- ``brace``: BRACE without its optional E-RECAP module (Liu et al., ICML 2026),
  :mod:`rpent.planner.brace`;
- ``cope``: collaborative online candidate evaluation (4 worker candidates, the worker as a gate,
  the senior only when the gate picks none), :mod:`rpent.planner.cope`;
- ``routellm``: a per-request router between the worker and the senior,
  :mod:`rpent.planner.routellm` (plumbing only: it refuses to run until a
  router specification is given).

The worker (``--model``) executes with the robot's tools; the senior
(``RPENT_ESCALATION_MODEL``) is called only by the method's own rules. It gets
the memory corpus as the escalation senior does: the planner call is a
request on the shared conversation (the agent's messages and request
parameters, so the robot's instructions, the memory files read and every tool
result) with the method's planner prompt added to the newest request, and it may
call the corpus file tools (:data:`READ_TOOLS`), which the agent executes, before
it answers in text (:meth:`BaselineModel.planner_turn`). Like the escalation
senior's requests, a planner request keeps only the newest
``RPENT_ESCALATION_SENIOR_MAX_IMAGES`` images when that is set. Both methods
make their first planner call by the escalation's plan rule (:func:`plan_due`).
Every model call is logged to
``escalation.jsonl`` with the escalation wrapper's row schema (``request``,
``role``, ``reason``, ``model``, ``latency_s`` and the token counts), so the
cost and latency accounting reads both alike; the method's own events are rows
without a ``request`` key. ``RPENT_BASELINE_TASK`` names the task (RoboCasa: the
Target50 task); the robot package (``robots.<robot>.baselines``) supplies
the prompts, the HSP-Plan domain and how a tool result is read
(:class:`Observation`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from rpent.planner.escalation import (
    PLAN_FALLBACK_REQUEST,
    _newest_images,
    _object_roots,
    _results,
)

#: The methods ``RPENT_BASELINE`` selects (``hsp_plan_sens``: HSP-Plan's pre-registered sensitivity variant).
BASELINES = ("hsp_plan", "brace", "hsp_plan_sens", "cope", "routellm")
#: Images of one observation that :func:`latest_images` returns (agentview, navview, wrist).
OBSERVATION_IMAGES = 3
#: The corpus file tools a planner call may use (``rpent/memory/tools.py``; read-only there).
READ_TOOLS = frozenset({"read_text_file", "list_dir"})
#: The text part that marks a planner's file reads in the shared history.
PLANNER_LABEL = "[baseline planner: reading files]"
#: Template keys of the read budget lines every method's prompt set defines.
READ_TEMPLATE_KEYS = ("reads", "no_reads")
#: The largest BRACE SLO ``RPENT_BRACE_SLO_MS`` may set (one hour).
MAX_SLO_MS = 3_600_000


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def result_error(result: Mapping[str, Any]) -> str | None:
    """Return error text from either a top-level or Toolkit-wrapped step result.

    Real Toolkit stateful tools capture ``{"step": ..., "log": {"command": ..., "result": <raw>}}``,
    so an action error returned without raising lives under ``result["log"]["result"]["error"]``.
    """
    err = result.get("error")
    if err:
        return str(err)
    log = result.get("log")
    if isinstance(log, Mapping):
        if log.get("error"):
            return str(log["error"])
        inner = log.get("result")
        if isinstance(inner, Mapping) and inner.get("error"):
            return str(inner["error"])
    return None


@dataclasses.dataclass
class Event:
    """One tool outcome seen in the history: a tool return or an argument-validation retry."""

    kind: str  # "return" | "retry"
    tool: str
    result: dict
    call_id: str | None = None


def events(messages: list[ModelMessage]) -> list[Event]:
    """Tool returns (parsed JSON objects) and retry prompts, oldest first."""
    out: list[Event] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                out.append(
                    Event(
                        "return",
                        part.tool_name,
                        _parsed(part.content),
                        part.tool_call_id,
                    )
                )
            elif isinstance(part, RetryPromptPart) and part.tool_name:
                out.append(Event("retry", part.tool_name, {}, part.tool_call_id))
    return out


def plan_due(
    messages: list[ModelMessage],
    requests: int,
    fallback: int = PLAN_FALLBACK_REQUEST,
) -> bool:
    """The escalation's ``plan`` rule: memory and the initial scene were read, or request ``fallback``."""
    names = {name for name, _ in _results(messages)}
    return {"read_text_file", "view_env_state"} <= names or requests + 1 >= fallback


def planner_params(params: ModelRequestParameters) -> ModelRequestParameters:
    """The agent's request parameters (its instructions included) with only the corpus file tools.

    The object roots are restored as for the escalation senior (``_object_roots``).
    """
    return _object_roots(
        dataclasses.replace(
            params,
            function_tools=[t for t in params.function_tools if t.name in READ_TOOLS],
            output_tools=[],
            allow_text_output=True,
        )
    )


@dataclasses.dataclass
class PlannerCall:
    """One planner call of a method: its prompt and the senior requests it has taken.

    Attributes:
        text: The method's planner prompt (added to the newest request).
        reason: The reason of its senior rows.
        reads_left: Rounds of file reads the call may still hand to the agent.
        extra: Fields its senior rows carry.
        round: Senior requests taken so far.
        latency_s: Their summed latency (the end-to-end planner latency).
    """

    text: str
    reason: str
    reads_left: int
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)
    round: int = 0
    latency_s: float = 0.0


def _parsed(content: Any) -> dict:
    items = content if isinstance(content, list) else [content]
    for item in items:
        if isinstance(item, dict):
            return item
        if isinstance(item, str):
            try:
                value = json.loads(item)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return {}


@dataclasses.dataclass(frozen=True)
class Observation:
    """What a baseline reads from a tool result that shows a recorded environment step.

    Attributes:
        step: The recorded step's index.
        success: The task's success predicate at that step.
        state: The robot's proprioceptive state (end effector, gripper, ...).
        language: The task instruction.
        progress: Intermediate task-progress values, when the robot reports them.
        extra: Further step facts the robot exposes (for example the scene's object names).
    """

    step: int
    success: bool
    state: Mapping[str, Any]
    language: str = ""
    progress: Mapping[str, Any] | None = None
    extra: Mapping[str, Any] = dataclasses.field(default_factory=dict)


#: Reads one parsed tool result; ``None`` when it shows no recorded step.
Observer = Callable[[Mapping[str, Any]], "Observation | None"]


def latest_images(
    messages: list[ModelMessage], keep: int = OBSERVATION_IMAGES
) -> list[BinaryContent]:
    """The images of the newest observation in the history (at most ``keep``)."""
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            if isinstance(part, UserPromptPart) and isinstance(part.content, list):
                images = [
                    item
                    for item in part.content
                    if isinstance(item, BinaryContent)
                    and item.media_type.startswith("image/")
                ]
                if images:
                    return images[:keep]
    return []


def finish_args(response: ModelResponse) -> dict | None:
    for part in response.parts:
        if isinstance(part, ToolCallPart) and part.tool_name == "finish":
            try:
                return part.args_as_dict()
            except ValueError:
                return {}
    return None


def reply_text(response: ModelResponse) -> str:
    return "\n".join(p.content for p in response.parts if isinstance(p, TextPart))


def with_note(messages: list[ModelMessage], note: str) -> list[ModelMessage]:
    """Copy of ``messages`` with ``note`` added to the newest request."""
    out = list(messages)
    for index in range(len(out) - 1, -1, -1):
        if isinstance(out[index], ModelRequest):
            out[index] = dataclasses.replace(
                out[index], parts=[*out[index].parts, UserPromptPart(note)]
            )
            break
    return out


def _read_calls(response: ModelResponse) -> list[ToolCallPart]:
    return [
        p
        for p in response.parts
        if isinstance(p, ToolCallPart) and p.tool_name in READ_TOOLS
    ]


def labeled(response: ModelResponse, label: str) -> ModelResponse:
    """``response`` with a leading text part (kept in the shared history and the transcript)."""
    return dataclasses.replace(response, parts=[TextPart(label), *response.parts])


@dataclasses.dataclass
class _ReplayStream(StreamedResponse):
    """Present an already completed response through the streaming interface."""

    _response: ModelResponse = dataclasses.field(kw_only=True)

    def __post_init__(self) -> None:
        self._usage = self._response.usage
        self.provider_response_id = self._response.provider_response_id
        self.provider_details = self._response.provider_details
        self.finish_reason = self._response.finish_reason

    async def _get_event_iterator(self):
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
    def timestamp(self):
        return self._response.timestamp


class BaselineModel(WrapperModel):
    """The worker as the executor; the senior for the method's planner calls; the shared log.

    Subclasses set ``self.t`` (their prompt templates, including ``reads`` and
    ``no_reads``) and implement :meth:`route`, which answers one agent request
    and returns the response the agent receives.
    """

    #: The ``baseline`` value of the config row.
    name = ""
    #: The key of the method's event rows (``name`` when empty).
    mark_key = ""

    def __init__(
        self,
        worker: Model,
        senior: Model,
        *,
        worker_settings: dict[str, Any] | None = None,
        senior_settings: dict[str, Any] | None = None,
        log_path: Path | None = None,
        task: str = "",
        observe: Observer,
        act_tools: frozenset[str] = frozenset(),
        corpus_path: Callable[[str], bool] | None = None,
        config: Mapping[str, Any] | None = None,
        senior_max_images: int | None = None,
    ) -> None:
        super().__init__(worker)
        if senior_max_images is not None and senior_max_images < 1:
            raise ValueError(
                f"senior_max_images must be positive, got {senior_max_images}"
            )
        #: Newest images a senior request keeps (the escalation senior's cap); None: all.
        self.senior_max_images = senior_max_images
        self.observe = observe
        #: Whether a file-tool path is the memory corpus or the guides (robot-specific).
        self.corpus_path = corpus_path
        #: Tools that act on the robot: only their errors and rejected arguments are action failures.
        self.act_tools = act_tools
        self.senior = senior
        self.worker_settings = worker_settings or {}
        self.senior_settings = senior_settings or {}
        self.log_path = log_path
        self.task = task
        self.requests = 0
        #: Requests the worker answered (a planner's file reads are not executor steps).
        self.worker_steps = 0
        #: Tool call ids of the planner's file reads (their results are not the executor's).
        self.planner_ids: set[str] = set()
        self.last_latency_s = 0.0
        self._handoff = False
        self._log(
            {
                "config": {
                    "baseline": self.name,
                    "worker": worker.model_name,
                    "senior": senior.model_name,
                    "senior_effort": self.senior_settings.get(
                        "openai_reasoning_effort"
                    ),
                    "task": task,
                    **dict(config or {}),
                    # Only when set, so a row without the cap is the row earlier code wrote.
                    **(
                        {"senior_max_images": senior_max_images}
                        if senior_max_images is not None
                        else {}
                    ),
                }
            }
        )

    # -- the agent's interface -------------------------------------------------

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self._handoff = False
        response = await self.route(messages, model_settings, model_request_parameters)
        if not self._handoff:
            self.worker_steps += 1
        self.requests += 1
        return response

    async def route(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse:
        raise NotImplementedError

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncIterator[StreamedResponse]:
        # Routing needs the complete reply, so stream a finished one.
        response = await self.request(
            messages, model_settings, model_request_parameters
        )
        yield _ReplayStream(
            model_request_parameters=model_request_parameters, _response=response
        )

    # -- model calls -------------------------------------------------------------

    @staticmethod
    def _merged_settings(
        base: ModelSettings | None, extra: Mapping[str, Any], *, senior: bool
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

    async def call_worker(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
        *,
        reason: Any = None,
        classify: Any = None,
    ) -> ModelResponse:
        """One executor call; ``classify(response)`` may replace ``reason`` once the reply is known."""
        return await self._call(
            "worker",
            self.wrapped,
            messages,
            self._merged_settings(model_settings, self.worker_settings, senior=False),
            params,
            reason=reason,
            classify=classify,
        )

    async def planner_turn(
        self,
        call: PlannerCall,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse | str:
        """One senior request of ``call``: the planner's reply text, or its file reads for the agent.

        The request is the shared conversation with the planner prompt and the read
        budget (templates ``reads`` / ``no_reads``) added to the newest request, and
        the agent's parameters with only :data:`READ_TOOLS`. While reads are left, a
        reply with read calls is returned to the agent (labeled :data:`PLANNER_LABEL`,
        other parts dropped) and the call continues at the next request; otherwise the
        reply's text is the planner's answer (read calls then are not executed).
        With ``senior_max_images``, only the newest that many images are sent, as in
        the escalation senior's requests.
        """
        if call.reads_left > 0:
            budget = self.t["reads"].format(reads_left=call.reads_left)
        else:
            budget = self.t["no_reads"]
        reads_allowed = call.reads_left > 0

        def annotate(response: ModelResponse) -> dict[str, Any]:
            reads = _read_calls(response) if reads_allowed else []
            return {**call.extra, "planner_round": call.round, "reads": len(reads)}

        sent = with_note(messages, f"{call.text}\n\n{budget}")
        if self.senior_max_images is not None:
            sent = _newest_images(sent, self.senior_max_images)
        response = await self._call(
            "senior",
            self.senior,
            sent,
            self._merged_settings(model_settings, self.senior_settings, senior=True),
            planner_params(params),
            reason=call.reason,
            annotate=annotate,
        )
        call.latency_s += self.last_latency_s
        call.round += 1
        reads = _read_calls(response)
        if reads and reads_allowed:
            call.reads_left -= 1
            self.planner_ids.update(p.tool_call_id for p in reads)
            self._handoff = True
            return dataclasses.replace(
                response, parts=[TextPart(PLANNER_LABEL), *reads]
            )
        return reply_text(response)

    async def _call(
        self,
        role: str,
        model: Model,
        messages: list[ModelMessage],
        settings: ModelSettings,
        params: ModelRequestParameters,
        *,
        reason: Any,
        classify: Any = None,
        annotate: Callable[[ModelResponse], Mapping[str, Any]] | None = None,
    ) -> ModelResponse:
        started = time.monotonic()
        record: dict[str, Any] = {
            "request": self.requests + 1,
            "role": role,
            "reason": reason,
            "model": model.model_name,
        }
        try:
            response = await model.request(messages, settings, params)
        except Exception as exc:
            self._log(
                record
                | {
                    "latency_s": round(time.monotonic() - started, 3),
                    "error": f"{type(exc).__name__}: {exc}"[:2000],
                }
            )
            raise
        except BaseException:
            # Cancelled (the planner timeout) or interrupted: the call never returned.
            self._log(
                record
                | {
                    "latency_s": round(time.monotonic() - started, 3),
                    "cancelled": True,
                }
            )
            raise
        latency = round(time.monotonic() - started, 3)
        self.last_latency_s = latency
        if classify is not None:
            record["reason"] = classify(response)
        usage = response.usage
        self._log(
            record
            | {
                "latency_s": latency,
                "input_tokens": usage.input_tokens,
                "cached_input_tokens": usage.cache_read_tokens,
                "output_tokens": usage.output_tokens,
                "tools": [
                    p.tool_name for p in response.parts if isinstance(p, ToolCallPart)
                ],
                **dict(annotate(response) if annotate is not None else {}),
            }
        )
        return response

    def mark(self, kind: str, **fields: Any) -> None:
        """A method event (no ``request`` key: the call accounting skips it)."""
        self._log({self.mark_key or self.name: kind, "at": self.requests + 1, **fields})

    def _log(self, row: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # A lone surrogate (a model's "\ud800" escape, decoded) has no UTF-8 form: it
        # is written as that escape, so the row stays JSON; other rows are unchanged.
        with self.log_path.open(
            "a", encoding="utf-8", errors="backslashreplace"
        ) as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def baseline_model(
    name: str,
    worker: Model,
    senior: Model,
    *,
    worker_settings: dict[str, Any],
    senior_settings: dict[str, Any],
    log_path: Path,
    task: str,
    robot: str = "robocasa",
    senior_max_images: int | None = None,
) -> WrapperModel:
    """The wrapper of ``RPENT_BASELINE=name`` with the robot's frozen prompts and parameters.

    ``RPENT_BRACE_SLO_MS`` sets BRACE's latency SLO (milliseconds; default
    :attr:`rpent.planner.brace.BraceParams.slo_ms`); the config row records it.
    BRACE's progress quantity is the robot's ``progress_scorer(task)`` when the
    robot module has one, else its ``progress_score``. ``cope`` reads
    ``RPENT_COPE_GATE_RETRY`` (:func:`rpent.planner.cope.cope_model`) and
    ``routellm`` ``RPENT_ROUTER_SPEC`` (:func:`rpent.planner.routellm.router_model`).
    ``senior_max_images`` caps the images of every senior request.
    """
    if name not in BASELINES:
        raise ValueError(
            f"RPENT_BASELINE must be one of {list(BASELINES)}, got {name!r}"
        )
    if not task:
        raise ValueError(
            "RPENT_BASELINE needs RPENT_BASELINE_TASK (the task the episode runs)"
        )
    if name == "cope":
        from rpent.planner.cope import cope_model

        return cope_model(
            worker,
            senior,
            worker_settings=worker_settings,
            senior_settings=senior_settings,
            log_path=log_path,
            task=task,
            senior_max_images=senior_max_images,
        )
    if name == "routellm":
        from rpent.planner.routellm import router_model

        return router_model(
            worker,
            senior,
            worker_settings=worker_settings,
            senior_settings=senior_settings,
            log_path=log_path,
            task=task,
            senior_max_images=senior_max_images,
        )
    import importlib

    rb = importlib.import_module(f"robots.{robot}.baselines")
    common = {
        "worker_settings": worker_settings,
        "senior_settings": senior_settings,
        "log_path": log_path,
        "task": task,
        "observe": rb.observe,
        "act_tools": rb.ACT_TOOLS,
        "corpus_path": rb.corpus_path,
        "senior_max_images": senior_max_images,
    }
    if name == "hsp_plan_sens":
        from rpent.planner.hsp_plan import HspPlanSensModel

        return HspPlanSensModel(
            worker, senior, templates=rb.HSP_TEMPLATES, domain=rb.hsp_domain(), **common
        )
    if name == "hsp_plan":
        from rpent.planner.hsp_plan import HspPlanModel

        return HspPlanModel(
            worker, senior, templates=rb.HSP_TEMPLATES, domain=rb.hsp_domain(), **common
        )
    from rpent.planner.brace import BraceModel, BraceParams

    params = BraceParams()
    slo = os.environ.get("RPENT_BRACE_SLO_MS")
    if slo is not None:
        if not slo.isdigit() or not 0 < int(slo) <= MAX_SLO_MS:
            raise ValueError(
                f"RPENT_BRACE_SLO_MS must be whole milliseconds in 1..{MAX_SLO_MS}, got {slo!r}"
            )
        params = dataclasses.replace(params, slo_ms=int(slo))
    scorer = (
        rb.progress_scorer(task)
        if hasattr(rb, "progress_scorer")
        else rb.progress_score
    )
    return BraceModel(
        worker,
        senior,
        templates=rb.BRACE_TEMPLATES,
        scorer=scorer,
        params=params,
        **common,
    )
