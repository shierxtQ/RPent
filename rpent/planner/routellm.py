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

"""RouteLLM on the worker/senior pair (``RPENT_BASELINE=routellm``): a per-request router.

At each routing decision a pluggable decision function (:data:`DecisionFn`)
chooses whether the worker or the senior answers the agent's request; it may
ask the router model first (:meth:`RouterContext.ask`: the worker's model, as
the paper's router is Qwen3.8-27B). One decision covers its own request and,
with ``hold`` > 1, that many requests in all. The routed call is the request as
the agent made it (the shared conversation and every tool), sent to the chosen
model with that model's settings; a senior request keeps the newest
``senior_max_images`` images and object-typed tool roots, as the escalation
senior's, and a text-only senior reply is handed to the worker, which makes the
turn's tool calls (reason ``after_routed``), as in the escalation wrapper. Every
router call is a ``router`` row and every routed call a ``worker`` or ``senior``
row (reason ``routed``) in the escalation row schema; each request also gets a
``routellm`` decision row (no ``request`` key).

The decision function comes from a router specification file
(``RPENT_ROUTER_SPEC``, a JSON object whose ``decision`` names a factory in
:data:`DECISIONS`). Without a file the wrapper refuses to start. Two decisions
exist: ``placeholder`` refuses to decide, and ``llm_router_v1`` is the shared
RouteLLM design (``ROUTELLM_DESIGN.md``, an untrained LLM-as-router; see
:func:`llm_router_v1`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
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
    SENIOR_LABEL,
    _append_note,
    _newest_images,
    _object_roots,
    _ReplayStream,
)

#: The ``baseline`` value of the config row and the ``RPENT_BASELINE`` name.
NAME = "routellm"
#: The router specification file (JSON); without it the wrapper refuses to start.
SPEC_ENV = "RPENT_ROUTER_SPEC"
#: The reason of a routed call's row, and the role and reason of a router call's row.
ROUTED = "routed"
ROUTER = "router"
#: The routes a decision may take.
ROUTES = ("worker", "senior")


class RouterSpecRequired(RuntimeError):
    """RouteLLM cannot run: its router specification is missing or not implemented."""


@dataclasses.dataclass(frozen=True)
class RouterDecision:
    """One routing decision.

    Attributes:
        route: ``worker`` or ``senior``: who answers.
        hold: Requests the decision covers, this one included.
        note: Text added to the routed request's newest message (None: the request as made).
        info: Logged with the decision (scores, thresholds, the router's reply, ...).
    """

    route: str
    hold: int = 1
    note: str | None = None
    info: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.route not in ROUTES:
            raise ValueError(f"a route is one of {ROUTES}, got {self.route!r}")
        if not isinstance(self.hold, int) or self.hold < 1:
            raise ValueError(f"hold must be a positive integer, got {self.hold!r}")


class RouterContext:
    """What a decision function gets: the agent's request and a way to ask a router model."""

    def __init__(
        self,
        model: RouterModel,
        messages: list[ModelMessage],
        settings: ModelSettings | None,
        params: ModelRequestParameters,
        request: int,
    ) -> None:
        self.model = model
        self.messages = messages
        self.settings = settings
        self.params = params
        self.request = request
        self.router_calls = 0

    async def ask(
        self,
        messages: list[ModelMessage],
        *,
        settings: ModelSettings | None = None,
        params: ModelRequestParameters | None = None,
        annotate: Callable[[ModelResponse], Mapping[str, Any]] | None = None,
    ) -> ModelResponse:
        """One router call (a ``router`` row) to the worker's model, with the worker's settings.

        The paper's router is the worker's model (Qwen3.8-27B), so router calls are
        priced and timed as the worker's, and go through its retry wrapper.
        ``annotate(reply)`` adds fields to the router row (the score).
        """
        self.router_calls += 1
        return await self.model._call(
            ROUTER,
            ROUTER,
            messages,
            settings,
            params or ModelRequestParameters(allow_text_output=True),
            model="worker",
            annotate=annotate,
        )


#: A decision function: the decision for one request, from its context.
DecisionFn = Callable[[RouterContext], Awaitable[RouterDecision]]


async def placeholder_decision(ctx: RouterContext) -> RouterDecision:
    """Refuses: RouteLLM's decision rule is not specified yet."""
    raise RouterSpecRequired(
        "RouteLLM's router is not specified: its prompt, what one decision covers, the "
        "decision rule or threshold and what the router sees are needed (the leader's "
        "RoboTwin router); give them in a router specification file"
    )


# -- llm_router_v1: the shared design (ROUTELLM_DESIGN.md, sha256 febade2c...) -------------

#: The decision name of the shared design.
LLM_ROUTER = "llm_router_v1"
#: The router prompt, verbatim from the design.
ROUTER_PROMPT = (
    "You are a router for a robot-manipulation agent. A small model (Qwen) normally decides "
    "the next action; a large model (GPT-6) is stronger but costly. Given the task and the "
    "latest step, rate how likely it is that the small model will choose a WRONG next action "
    "if it decides this step alone. Answer with one digit only: 1 = almost surely fine, "
    "2 = probably fine, 3 = uncertain, 4 = probably wrong, 5 = almost surely wrong."
)
#: What the router sees, after the prompt: the task instruction, the turns so far, the
#: previous action (tool name and arguments) and the newest tool result text.
ROUTER_CONTEXT = (
    "Task: {task}\nTurns so far: {turns}\nPrevious action: {action}\n"
    "Newest tool result: {result}"
)
#: The newest tool result is cut at this many characters; the router replies in this many tokens.
ROUTER_RESULT_CHARS = 2000
ROUTER_MAX_TOKENS = 4
#: The thresholds the calibration chooses from (route to the senior iff score >= tau).
ROUTER_TAUS = (2, 3, 4, 5)
#: The senior note of a routed senior turn (the escalation wrapper's senior note, this reason).
ROUTED_WHY = "a router judged that the worker is likely to choose a wrong next action at this step"
#: A score the design counts as 1 (the turn goes to the worker), with why.
UNPARSABLE, ROUTER_ERROR = "unparsable", "error"
_DIGIT = re.compile(r"[0-9]")


def router_template_sha256() -> str:
    """sha256 of the router's prompt, context format, cut and token cap (a spec's ``prompt_sha256``)."""
    template = [ROUTER_PROMPT, ROUTER_CONTEXT, ROUTER_RESULT_CHARS, ROUTER_MAX_TOKENS]
    return hashlib.sha256(json.dumps(template).encode()).hexdigest()


def _call_text(name: str, args: Any) -> str:
    """A call as ``name(compact JSON args)``."""
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            return f"{name}({args})"
    return f"{name}({json.dumps(args or {}, separators=(',', ':'), ensure_ascii=False, default=str)})"


def result_text(content: Any) -> str:
    """A tool result's text as the transcript stores it (``api_loop._serialize_tool_result``)."""
    return content if isinstance(content, str) else json.dumps(content, default=str)


def task_language(texts: list[str]) -> str | None:
    """The newest ``task_language`` among tool result texts (JSON objects), or None."""
    for text in reversed(texts):
        try:
            value = json.loads(text)
        except ValueError:
            continue
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, str):
                try:
                    item = json.loads(item)
                except ValueError:
                    continue
            if isinstance(item, dict) and isinstance(item.get("task_language"), str):
                if item["task_language"].strip():
                    return item["task_language"].strip()
    return None


def router_message(*, task: str, turns: int, action: str, result: str) -> str:
    """The router's one user message: the prompt, a blank line, the context."""
    context = ROUTER_CONTEXT.format(
        task=task, turns=turns, action=action, result=result[:ROUTER_RESULT_CHARS]
    )
    return f"{ROUTER_PROMPT}\n\n{context}"


def router_view(messages: list[ModelMessage], fallback_task: str) -> dict[str, Any]:
    """What the router sees of the agent's conversation (text only).

    The task instruction is the newest ``task_language`` in a tool result
    (RoboCasa's instruction), else ``fallback_task``; the previous action is the
    newest model reply's tool calls (``name(args)``, joined by ``; ``), or
    ``(none)``; the newest tool result is the newest tool outcome's text: a tool
    return, or a tool call's argument-validation retry prompt (its content), as
    the episode transcript records both (``api_loop._serialize_tool_result``).
    """
    texts = [
        result_text(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
        or (isinstance(part, RetryPromptPart) and part.tool_name)
    ]
    reply = next((m for m in reversed(messages) if isinstance(m, ModelResponse)), None)
    calls = (
        [p for p in reply.parts if isinstance(p, ToolCallPart)]
        if reply is not None
        else []
    )
    return {
        "task": task_language(texts) or fallback_task,
        "action": "; ".join(_call_text(p.tool_name, p.args) for p in calls) or "(none)",
        "result": texts[-1] if texts else "(none)",
    }


def parse_score(text: str) -> int | None:
    """The router's score: the first ASCII digit of its reply, if it is 1-5; else None."""
    found = _DIGIT.search(text or "")
    if found is None:
        return None
    digit = int(found.group())
    return digit if 1 <= digit <= 5 else None


def _reply_text(response: ModelResponse) -> str:
    return "".join(p.content for p in response.parts if isinstance(p, TextPart))


def senior_note() -> str:
    """The note of a routed senior turn: the escalation wrapper's senior note with :data:`ROUTED_WHY`."""
    return (
        "[harness] You are the senior planner. A faster worker model runs most "
        f"turns of this shared episode; you take this turn because {ROUTED_WHY}. Review "
        "the progress and the latest images, state the corrected plan in a few "
        "sentences for the worker, then make the next tool call yourself. Do not "
        "reply with text only."
    )


def llm_router_v1(spec: Mapping[str, Any]) -> DecisionFn:
    """The shared design's decision: an untrained Qwen3.8 LLM-as-router with threshold ``tau``.

    Request 1 (the initial read of memory and the scene) goes to the worker
    without a router call. Before every later request the router (the worker's
    model, thinking off, ``max_tokens`` 4) scores, from :func:`router_view`, how
    likely the worker is to choose a wrong next action (1-5); the senior answers
    the request iff the score >= ``tau`` (with :func:`senior_note`). An
    unparsable reply or a request that still fails after the worker's retries
    counts as score 1. The spec must name the code's ``prompt_sha256``
    (:func:`router_template_sha256`) and a ``tau`` of :data:`ROUTER_TAUS`.
    """
    tau = spec.get("tau")
    if tau not in ROUTER_TAUS:
        raise RouterSpecRequired(
            f"the {LLM_ROUTER} spec needs tau in {ROUTER_TAUS} (the calibrated threshold), got {tau!r}"
        )
    if spec.get("prompt_sha256") != router_template_sha256():
        raise RouterSpecRequired(
            f"the {LLM_ROUTER} spec's prompt_sha256 {spec.get('prompt_sha256')!r} is not this "
            f"code's router template {router_template_sha256()}"
        )

    async def decide(ctx: RouterContext) -> RouterDecision:
        if ctx.request == 1:
            return RouterDecision("worker", info={"first_turn": True, "tau": tau})
        view = router_view(ctx.messages, ctx.model.task)
        info = {
            "tau": tau,
            **await router_score(ctx, router_message(turns=ctx.request - 1, **view)),
        }
        route = "senior" if info["score"] >= tau else "worker"
        return RouterDecision(
            route,
            note=senior_note() if route == "senior" else None,
            info=info,
        )

    return decide


async def router_score(ctx: RouterContext, text: str) -> dict[str, Any]:
    """One router call on ``text``: the score (1-5), how it was read (``ok``/``unparsable``/``error``), the reply.

    The live decision and the threshold calibration both score through here, so
    they send the same request and read it the same way. An unparsable reply,
    or a request that still fails after the worker's retries, is score 1.
    """
    info: dict[str, Any] = {"score": 1, "parse": None, "reply": None}

    def annotate(reply: ModelResponse) -> dict[str, Any]:
        raw = _reply_text(reply)
        score = parse_score(raw)
        info.update(
            reply=raw[:40],
            score=score if score is not None else 1,
            parse="ok" if score is not None else UNPARSABLE,
        )
        return {"score": info["score"], "parse": info["parse"], "reply": raw[:40]}

    try:
        await ctx.ask(
            [ModelRequest(parts=[UserPromptPart(text)])],
            settings={"max_tokens": ROUTER_MAX_TOKENS},
            annotate=annotate,
        )
    except Exception as exc:  # the worker's retries are spent: the design's score 1
        info.update(
            score=1, parse=ROUTER_ERROR, error=f"{type(exc).__name__}: {exc}"[:300]
        )
    return info


#: Decision factories by the name a router specification's ``decision`` gives.
DECISIONS: dict[str, Callable[[Mapping[str, Any]], DecisionFn]] = {
    "placeholder": lambda spec: placeholder_decision,
    LLM_ROUTER: llm_router_v1,
}


def load_router_spec(path: str | os.PathLike[str] | None) -> tuple[dict[str, Any], str]:
    """The router specification (a JSON object) at ``path`` and its file's sha256.

    Raises :class:`RouterSpecRequired` without a path, for a missing file, or for a
    file that is not a JSON object with a ``decision`` name.
    """
    if not path:
        raise RouterSpecRequired(
            f"RouteLLM needs {SPEC_ENV}: the router specification file (none given)"
        )
    file = Path(path)
    if not file.is_file():
        raise RouterSpecRequired(
            f"RouteLLM's router specification {file} does not exist"
        )
    raw = file.read_bytes()
    try:
        spec = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise RouterSpecRequired(f"{file} is not JSON: {exc}") from None
    if not isinstance(spec, dict) or not isinstance(spec.get("decision"), str):
        raise RouterSpecRequired(f"{file} must be a JSON object with a 'decision' name")
    return spec, hashlib.sha256(raw).hexdigest()


def decision_for(spec: Mapping[str, Any]) -> DecisionFn:
    """The decision function a router specification names (:data:`DECISIONS`)."""
    name = spec.get("decision")
    if name not in DECISIONS:
        raise RouterSpecRequired(
            f"the router specification names decision {name!r}; this code implements "
            f"{sorted(DECISIONS)}"
        )
    return DECISIONS[name](spec)


class RouterModel(WrapperModel):
    """Answers each agent request with the worker or the senior, as the decision function routes it."""

    def __init__(
        self,
        worker: Model,
        senior: Model,
        *,
        decide: DecisionFn,
        decision: str,
        spec_sha256: str | None,
        worker_settings: dict[str, Any] | None = None,
        senior_settings: dict[str, Any] | None = None,
        log_path: Path | None = None,
        task: str = "",
        senior_max_images: int | None = None,
        decision_config: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(worker)
        self.senior = senior
        self.decide = decide
        self.worker_settings = worker_settings or {}
        self.senior_settings = senior_settings or {}
        self.log_path = log_path
        self.task = task
        self.senior_max_images = senior_max_images
        self.requests = 0
        # The decision in force and the requests it still covers.
        self._decision: RouterDecision | None = None
        self._left = 0
        self._log(
            {
                "config": {
                    "baseline": NAME,
                    "worker": worker.model_name,
                    "senior": senior.model_name,
                    "task": task,
                    "senior_effort": self.senior_settings.get(
                        "openai_reasoning_effort"
                    ),
                    "senior_max_images": senior_max_images,
                    "decision": decision,
                    "router_spec_sha256": spec_sha256,
                    # Only when the decision has them (llm_router_v1), so other rows are unchanged.
                    **(dict(decision_config) if decision_config else {}),
                }
            }
        )

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        request = self.requests + 1
        router_calls = 0
        if self._left > 0 and self._decision is not None:
            decision, fresh = self._decision, False
        else:
            ctx = RouterContext(
                self, messages, model_settings, model_request_parameters, request
            )
            decision = await self.decide(ctx)
            if not isinstance(decision, RouterDecision):
                raise TypeError(f"a decision function returned {decision!r}")
            router_calls, fresh = ctx.router_calls, True
            self._decision, self._left = decision, decision.hold
        self._left -= 1
        self._log(
            {
                NAME: "decision",
                "at": request,
                "route": decision.route,
                "fresh": fresh,
                "hold": decision.hold,
                "router_calls": router_calls,
                "note": decision.note is not None,
                "info": dict(decision.info) if fresh else None,
            }
        )
        sent = (
            _append_note(messages, decision.note)
            if decision.note is not None
            else messages
        )
        response = await self._call(
            decision.route,
            ROUTED,
            sent,
            model_settings,
            model_request_parameters,
            model=decision.route,
        )
        if decision.route == "senior" and not any(
            isinstance(p, ToolCallPart) for p in response.parts
        ):
            # A text-only reply would end the run; hand the guidance to the worker (as the escalation wrapper).
            guidance = _reply_text(response)
            worker = await self._call(
                "worker",
                "after_routed",
                _append_note(messages, f"{SENIOR_LABEL} {guidance}"),
                model_settings,
                model_request_parameters,
                model="worker",
            )
            response = dataclasses.replace(
                worker, parts=[TextPart(f"{SENIOR_LABEL} {guidance}"), *worker.parts]
            )
        self.requests += 1
        return response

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

    def _labeled(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """Mark senior responses so both models can tell guidance from work (as the escalation's)."""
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

    async def _call(
        self,
        role: str,
        reason: str,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
        *,
        model: str,
        annotate: Callable[[ModelResponse], Mapping[str, Any]] | None = None,
    ) -> ModelResponse:
        """One request to ``model`` (``worker`` or ``senior``) and its row of ``role``."""
        senior = model == "senior"
        target = self.senior if senior else self.wrapped
        extra = self.senior_settings if senior else self.worker_settings
        if senior:
            params = _object_roots(params)
            if self.senior_max_images is not None:
                messages = _newest_images(messages, self.senior_max_images)
        record: dict[str, Any] = {
            "request": self.requests + 1,
            "role": role,
            "reason": reason,
            "model": target.model_name,
        }
        started = time.monotonic()
        try:
            response = await target.request(
                self._labeled(messages),
                self._merge_settings(model_settings, extra, senior=senior),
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
        except BaseException:
            self._log(
                record
                | {"latency_s": round(time.monotonic() - started, 3), "cancelled": True}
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
                **(dict(annotate(response)) if annotate is not None else {}),
            }
        )
        return response

    def _log(self, row: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open(
            "a", encoding="utf-8", errors="backslashreplace"
        ) as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def router_model(
    worker: Model,
    senior: Model,
    *,
    worker_settings: dict[str, Any],
    senior_settings: dict[str, Any],
    log_path: Path,
    task: str,
    senior_max_images: int | None = None,
) -> RouterModel:
    """The RouteLLM wrapper of the router specification ``RPENT_ROUTER_SPEC`` names.

    Refuses (:class:`RouterSpecRequired`) without a specification file, and for a
    specification whose decision this code does not implement.
    """
    spec, digest = load_router_spec(os.environ.get(SPEC_ENV))
    decide = decision_for(spec)
    decision_config = (
        {"tau": spec["tau"], "prompt_sha256": spec["prompt_sha256"]}
        if spec.get("decision") == LLM_ROUTER
        else None
    )
    if decide is placeholder_decision:
        raise RouterSpecRequired(
            "the router specification names the placeholder decision, which refuses to "
            "route; implement the specified decision first"
        )
    return RouterModel(
        worker,
        senior,
        decide=decide,
        decision=str(spec["decision"]),
        spec_sha256=digest,
        worker_settings=worker_settings,
        senior_settings=senior_settings,
        log_path=log_path,
        task=task,
        senior_max_images=senior_max_images,
        decision_config=decision_config,
    )
