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

"""COPE (Collaborative Online Candidate Evaluation) baseline wrapper (``RPENT_BASELINE=cope``).

At every worker step the worker's exact request is sampled 4 times in
parallel; the samples with a tool call are the candidates 1..k. The worker,
asked again as a gate (its request plus the gate message, without tools),
picks one of them, which runs as the worker's turn; when it picks 0, gives no
parsable selection, one out of range, or its request fails, the senior
selects among the candidates' drafts (``choose_draft`` its only tool,
``tool_choice="required"``; one tool error, then the most frequent draft).
The senior is called on those paths only. Prompts, gate parsing, and draft
selection helpers live in :mod:`rpent.planner.spec_steps` and
:mod:`rpent.planner.spec_verify`, with the following logging and image rules:

- every model call also gets its own row in the escalation row schema: a
  sample is a ``worker`` row (reason ``cope_sample``, its sample index ``sample``
  and the batch's ``parallel`` size), the gate a ``gate`` row (reason
  ``cope_gate``, its ``retries`` and ``retry_wait_s``); the senior's
  selections (``select``) and the worker's own request after every sample
  failed (``fallback``) are logged as qg4 logs them. qg4's step row is written
  unchanged under ``spec``, keyed ``cope_step`` (no ``request`` key, so call
  accounting reads only the call rows);
- a call cancelled by the planner timeout leaves a ``cancelled`` row;
- the senior's requests keep the newest ``senior_max_images`` images (the
  escalation senior's cap of this harness) instead of qg4's block window;
- the config row is a baseline row (``baseline``, ``worker``, ``senior``,
  ``task``, the senior's effort and image cap, qg4's ``spec`` entry and
  ``gate_template_sha256``); there is no escalation routing to record.

The samples', the gate's and the senior's time all count toward the planner
budget, as in qg4 (the gate's retry backoff, like the worker's, is excluded).

With the Qwen API-wait rule on (``RPENT_QWEN_WAIT=1``, :mod:`rpent.planner.timing`),
a step's 4 drafts are one batched edge inference: inside
:func:`~rpent.planner.timing.qwen_wait_batch` their per-request exclusion is off,
and the batch excludes ``max(0, wall - max_i F_i)`` once
(:func:`~rpent.planner.timing.exclude_qwen_wait`; ``F_i`` from each returned
draft's usage; none returned: the whole wall, as a failed request). A
``cope_batch`` row (no ``request`` key) logs the batch's wall time, every
returned draft's ``F``, the maximum and the excluded seconds; the config row then
names the rule (``qwen_wait_batch``). The gate and the fallback are ordinary Qwen
requests under the per-request rule. With the rule off nothing changes.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from rpent.planner import spec_steps as steps_
from rpent.planner import spec_verify as spec_
from rpent.planner import timing as timing_
from rpent.planner.escalation import (
    SENIOR_LABEL,
    _newest_images,
    _object_roots,
    _ReplayStream,
)

#: The ``baseline`` value of the config row and the ``RPENT_BASELINE`` name.
NAME = "cope"
#: Reasons of the per-call rows this port adds (the senior's are qg4's ``select``,
#: the worker's own request after every sample failed is qg4's ``fallback``).
SAMPLE = "cope_sample"
GATE = "cope_gate"
#: The key of the step rows (qg4's ``spec`` row, unchanged, under ``spec``).
STEP_KEY = "cope_step"
#: The key of a step's draft-batch row (the Qwen API-wait rule only; no ``request`` key).
BATCH_KEY = "cope_batch"
#: The config row's name of the batch rule (``max(0, wall - max_i F_i)``), present only with the rule on.
BATCH_RULE = "max_F"
#: ``RPENT_COPE_GATE_RETRY``: qg4's ``RPENT_SPEC_GATE_RETRY`` (no default).
GATE_RETRY_ENV = "RPENT_COPE_GATE_RETRY"


def cope_spec(gate_retry: str) -> spec_.SpecConfig:
    """qg4's settings: mode ``qg4``, ``choose_draft`` enum ``fixed``, 4 samples, the gate retry given."""
    return spec_.SpecConfig(mode=spec_.QG4, choice_enum="fixed", gate_retry=gate_retry)


def _append_note(messages: list[ModelMessage], note: str) -> list[ModelMessage]:
    """Copy of ``messages`` with ``note`` added to the newest request.

    A lone surrogate in the note (a sample's ``"\\ud800"`` escape, decoded and
    rendered into a gate, selection or verify message) has no UTF-8 form, and the
    OpenAI SDK would fail to encode the request body before sending it; it is
    sent as that escape instead. A note without one is unchanged.
    """
    note = note.encode("utf-8", "backslashreplace").decode("utf-8")
    out = list(messages)
    for index in range(len(out) - 1, -1, -1):
        if isinstance(out[index], ModelRequest):
            out[index] = dataclasses.replace(
                out[index], parts=[*out[index].parts, UserPromptPart(note)]
            )
            break
    return out


class CopeModel(WrapperModel):
    """qg4's sampled steps around the worker, with the senior's selection as the fallback."""

    def __init__(
        self,
        worker: Model,
        senior: Model,
        *,
        spec: spec_.SpecConfig,
        worker_settings: dict[str, Any] | None = None,
        senior_settings: dict[str, Any] | None = None,
        log_path: Path | None = None,
        task: str = "",
        senior_max_images: int | None = None,
    ) -> None:
        super().__init__(worker)
        if spec.mode != spec_.QG4 or spec.choice_enum != "fixed":
            raise ValueError(
                f"COPE runs qg4 with choice_enum 'fixed', got {spec.as_row()}"
            )
        if senior_max_images is not None and senior_max_images < 1:
            raise ValueError(
                f"senior_max_images must be positive, got {senior_max_images}"
            )
        self.senior = senior
        self.spec = spec
        self.worker_settings = worker_settings or {}
        self.senior_settings = senior_settings or {}
        self.log_path = log_path
        self.task = task
        self.senior_max_images = senior_max_images
        self.requests = 0
        # The first tool return of the senior's next window (qg4: set at every selection,
        # the gate's or the senior's).
        self.window_from = 0
        # The selections so far, the gate's picks included (the first one has no earlier window).
        self.selections = 0
        # The Qwen API-wait rule (RPENT_QWEN_WAIT=1): the drafts are one batch (the module docstring).
        self.qwen_batch = timing_.qwen_wait_enabled()
        config: dict[str, Any] = {
            "baseline": NAME,
            "worker": worker.model_name,
            "senior": senior.model_name,
            "task": task,
            "senior_effort": self.senior_settings.get("openai_reasoning_effort"),
            "senior_max_images": senior_max_images,
            "spec": spec.as_row(),
            "gate_template_sha256": steps_.gate_template_sha256(),
        }
        if self.qwen_batch:  # only with the rule on, so the row is otherwise unchanged
            config["qwen_wait_batch"] = BATCH_RULE
        self._log({"config": config})

    # -- message & request helpers ---------------------------------------------------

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
        return steps_.merge_settings(settings, extra)  # type: ignore[arg-type]

    async def _call(
        self,
        role: str,
        reason: str | None,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
        attempt: int | None = None,
    ) -> ModelResponse:
        """One model request and its row; ``attempt`` numbers a step's later senior requests."""
        senior = role == "senior"
        model = self.senior if senior else self.wrapped
        extra = self.senior_settings if senior else self.worker_settings
        if senior:
            params = _object_roots(params)
            if self.senior_max_images is not None:
                messages = _newest_images(messages, self.senior_max_images)
        started = time.monotonic()
        record: dict[str, Any] = {
            "request": self.requests + 1,
            "role": role,
            "reason": reason,
            "model": model.model_name,
        }
        if attempt is not None:
            record["attempt"] = attempt
        try:
            response = await model.request(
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
            # Cancelled (the planner timeout) or interrupted: the call never returned.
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
            }
        )
        return response

    def _sampler(self) -> Model:
        """The worker without its retry wrapper (no backoff: parallel waits would pile up)."""
        return steps_.without_retry(self.wrapped)

    # -- the agent's interface -------------------------------------------------------

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        return await self._sampled_step(
            messages, model_settings, model_request_parameters
        )

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncIterator[StreamedResponse]:
        # The step needs complete replies, so stream a finished one.
        response = await self.request(
            messages, model_settings, model_request_parameters
        )
        yield _ReplayStream(
            model_request_parameters=model_request_parameters, _response=response
        )

    # -- sampled worker step ---------------------------------------------------------

    async def _sampled_step(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse:
        """One worker step: sample it, let the gate pick, else the senior select; return the reply.

        Logs one step row per step, also when a request fails (verdict ``ERROR``).
        """
        spec = self.spec
        request = self.requests + 1
        row = steps_.new_row(spec.mode)
        row.update(
            window=None,
            choice_codes=None,
            tools_sha256=None,
            attempts=[],
            choice_errors=[],
            chose_most_frequent=None,
            chose_vote=None,
        )
        row.update(candidates=None, gate=None, path=None, ran_vote=None)
        try:
            batch = (
                timing_.qwen_wait_batch()
                if self.qwen_batch
                else contextlib.nullcontext()
            )
            with batch:
                entries, latency = await spec_.send_samples(
                    self._sampler(),
                    self._labeled(messages),
                    self._merge_settings(
                        model_settings, self.worker_settings, senior=False
                    ),
                    params,
                    spec.samples,
                    spec.sample_timeout_s,
                )
                if self.qwen_batch:  # inside the block: the budget never sees the drafts' wait unexcluded
                    self._exclude_batch(request, entries, latency)
            self._sample_rows(request, entries, latency)
            drafts, replies = steps_.record_samples(row, entries, latency, spec)
            if drafts:
                sample = await self._gate(
                    messages, model_settings, params, replies, row
                )
                if sample is None:
                    code = await self._select(
                        messages, model_settings, params, drafts, row
                    )
                    sample = next(d for d in drafts if d.code == code).samples[0]
                # whether the sample that runs is mv's pick (draft A)
                row["ran_vote"] = row["code"] == drafts[0].code
            elif replies:
                sample = min(replies)
                row.update(verdict="NO_DRAFTS", fallback="first_sample")
            else:
                sample = None
                row.update(verdict="NO_DRAFTS", fallback="worker_request")
            if not drafts:  # no candidate: no gate, no senior
                row.update(candidates=[], path=steps_.NO_CANDIDATES)
            reply = (
                replies[sample]
                if sample is not None
                else await self._call(
                    "worker", steps_.FALLBACK, messages, model_settings, params
                )
            )
        except BaseException as exc:
            row["verdict"] = "ERROR"
            row["errors"].append(f"{type(exc).__name__}: {exc}"[:2000])
            self._log({STEP_KEY: request, "spec": row})
            raise
        row["taken"] = steps_.taken_row(reply, sample)
        self.requests += 1
        self._log({STEP_KEY: request, "spec": row})
        return reply

    def _exclude_batch(
        self, request: int, entries: list[dict[str, Any]], latency: float
    ) -> None:
        """Exclude the drafts' batch wait, ``max(0, wall - max_i F_i)``, and log its ``cope_batch`` row."""
        fs = [
            [
                entry["i"],
                timing_.qwen_f_s(
                    entry.get("input_tokens") or 0,
                    entry.get("cached_input_tokens") or 0,
                    entry.get("output_tokens") or 0,
                ),
            ]
            for entry in entries
            if not entry.get("error")
        ]
        max_f = max((f for _, f in fs), default=0.0)
        excluded = max(0.0, latency - max_f)
        timing_.exclude_qwen_wait(
            excluded,
            source=BATCH_KEY,
            request=request,
            wall_s=latency,
            max_F_s=round(max_f, 4),
            drafts=len(entries),
            returned=len(fs),
        )
        self._log(
            {
                BATCH_KEY: request,
                "wall_s": latency,
                "F_s": [[i, round(f, 4)] for i, f in fs],
                "max_F_s": round(max_f, 4),
                "excluded_s": round(excluded, 3),
                "drafts": len(entries),
                "returned": len(fs),
            }
        )

    def _sample_rows(
        self, request: int, entries: list[dict[str, Any]], latency: float
    ) -> None:
        """One ``worker`` row per sample that returned or failed (the escalation row schema)."""
        for entry in entries:
            row: dict[str, Any] = {
                "request": request,
                "role": "worker",
                "reason": SAMPLE,
                "model": self.wrapped.model_name,
                "sample": entry["i"],
                "parallel": len(entries),
                "batch_latency_s": latency,
                "latency_s": entry.get("latency_s"),
            }
            if entry.get("error"):
                row["error"] = entry["error"]
            else:
                row.update(
                    input_tokens=entry.get("input_tokens"),
                    cached_input_tokens=entry.get("cached_input_tokens"),
                    output_tokens=entry.get("output_tokens"),
                    tools=[c["tool"] for c in entry.get("sequence") or []],
                )
            self._log(row)

    async def _gate(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
        replies: dict[int, ModelResponse],
        row: dict[str, Any],
    ) -> int | None:
        """qg4's gate: the sample of the candidate the worker picks, else None.

        The candidates are the samples with a call, 1..k in sample order. The
        worker's request is the samples' own plus the gate message, without
        tools or a tool choice, sent through the worker's retry wrapper
        (``gate_retry`` ``wrapper``, its backoff excluded from the active time
        as for the worker's own requests) or once (``none``); a request that
        fails is ``gate_error``. Only the reply's text is parsed
        (:func:`spec_steps.parse_gate`); its tool calls are only logged.
        Records ``candidates``, ``gate`` (with the message's cuts,
        ``truncated``, the retries and their backoff, and the route that read
        the selection, ``parse``) and ``path`` in ``row``, and on a pick the
        verdict GATE and the picked sample's draft. A pick is the step's
        selection, as the senior's is: the senior's next window starts after it.
        """
        spec = self.spec
        candidates = [i for i in sorted(replies) if spec_.reply_calls(replies[i])]
        row["candidates"] = candidates
        gate_params, settings = steps_.gate_request(
            params,
            self._merge_settings(model_settings, self.worker_settings, senior=False),
        )
        message, cuts = steps_.gate_message([replies[i] for i in candidates])
        gate: dict[str, Any] = dict.fromkeys(
            (
                "input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "latency_s",
                "truncated",
                "retries",
                "retry_wait_s",
                "reply",
                "tools",
                "selection",
                "reason",
                "parse",
                "error",
            )
        )
        gate["truncated"] = cuts
        row["gate"] = gate
        model = self.wrapped if spec.gate_retry == "wrapper" else self._sampler()
        retries, wait_s = steps_.retry_stats(model)
        started = time.monotonic()
        cancelled = False
        try:
            response = await model.request(
                _append_note(self._labeled(messages), message), settings, gate_params
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:2000]
            gate.update(latency_s=round(time.monotonic() - started, 3), error=error)
            row["errors"].append(f"gate: {error}")
            row["path"] = steps_.GATE_ERROR
            return None
        except BaseException:
            cancelled = True  # the planner timeout: only the call row records it
            raise
        finally:
            now_retries, now_wait_s = steps_.retry_stats(model)
            gate.update(
                retries=now_retries - retries,
                retry_wait_s=round(now_wait_s - wait_s, 3),
            )
            if gate["error"] is not None or cancelled:
                self._gate_row(
                    gate,
                    latency_s=round(time.monotonic() - started, 3),
                    cancelled=cancelled,
                )
        text = spec_.reply_text(response)
        selection, reason, parse = steps_.parse_gate(text)
        usage = response.usage
        gate.update(
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cache_read_tokens,
            output_tokens=usage.output_tokens,
            latency_s=round(time.monotonic() - started, 3),
            reply=text[: steps_.GATE_REPLY_CHARS],
            tools=[part.tool_name for part in spec_.reply_calls(response)],
            selection=selection,
            reason=reason[: steps_.GATE_REPLY_CHARS] if reason is not None else None,
            parse=parse,
        )
        self._gate_row(gate, latency_s=gate["latency_s"])
        row["path"] = path = steps_.gate_path(selection, len(candidates))
        if path != steps_.GATE_PICK:
            return None
        sample = candidates[selection - 1]
        code = next(e["code"] for e in row["samples"] if e["i"] == sample)
        row.update(verdict="GATE", code=code)
        # A pick is the step's selection, as the senior's is: the senior's next window
        # starts after it, and its next selection is not the episode's first.
        self.window_from = len(spec_.tool_returns(messages))
        self.selections += 1
        return sample

    def _gate_row(
        self, gate: dict[str, Any], *, latency_s: float, cancelled: bool = False
    ) -> None:
        """The gate request's ``gate`` row: its tokens and tools, or its error, or ``cancelled``."""
        row: dict[str, Any] = {
            "request": self.requests + 1,
            "role": "gate",
            "reason": GATE,
            "model": self.wrapped.model_name,
            "latency_s": latency_s,
            "retries": gate.get("retries"),
            "retry_wait_s": gate.get("retry_wait_s"),
        }
        if gate.get("error"):
            row["error"] = gate["error"]
        elif cancelled:
            row["cancelled"] = True
        else:
            row.update(
                input_tokens=gate.get("input_tokens"),
                cached_input_tokens=gate.get("cached_input_tokens"),
                output_tokens=gate.get("output_tokens"),
                tools=list(gate.get("tools") or []),
            )
        self._log(row)

    async def _select(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
        drafts: list[spec_.Draft],
        row: dict[str, Any],
    ) -> str:
        """The code the senior selects among ``drafts``, else draft A's (FALLBACK).

        A first answer that calls ``choose_draft`` without an offered code gets the
        verify turns' tool error, without "or act as usual"
        (:func:`spec_verify.choice_error` with ``select_only``), and the senior is
        asked again in the step (its row has ``attempt`` 2); a second answer
        without an offered code, or a first one that is not a ``choose_draft``
        call, falls back to the most frequent draft. The message's window header
        is :data:`spec_steps.QG4_SELECT_HEADER`.
        """
        spec = self.spec
        offered = [draft.code for draft in drafts]
        # The worker's state-changing calls since the previous selection (the
        # senior's or the gate's pick, see _gate).
        row["window"] = spec_.window_entries(messages, self.window_from)
        self.window_from = len(spec_.tool_returns(messages))
        row["choice_codes"] = codes = spec.choice_codes(offered)
        message = steps_.selection_message(
            row["window"],
            drafts,
            spec.samples,
            first=not self.selections,
            gated=True,
        )
        self.selections += 1
        senior_messages = _append_note(messages, message)
        settings: dict[str, Any] = {**(model_settings or {}), "tool_choice": "required"}
        senior_params = steps_.select_params(params, codes)
        row["tools_sha256"] = spec_.tools_sha256(senior_params)
        instructions = next(
            (m.instructions for m in reversed(messages) if isinstance(m, ModelRequest)),
            None,
        )
        while True:
            errors = row["choice_errors"]
            started = time.monotonic()
            response = await self._call(
                "senior",
                steps_.SELECT,
                senior_messages,
                settings,
                senior_params,  # type: ignore[arg-type]
                attempt=len(errors) + 1 if errors else None,
            )
            code, problem = steps_.selected_code(response, offered)
            usage = response.usage
            row["attempts"].append(
                {
                    "tools": [
                        p.tool_name
                        for p in response.parts
                        if isinstance(p, ToolCallPart)
                    ],
                    "code": code,
                    "problem": problem,
                    "input_tokens": usage.input_tokens,
                    "cached_input_tokens": usage.cache_read_tokens,
                    "output_tokens": usage.output_tokens,
                    "latency_s": round(time.monotonic() - started, 3),
                }
            )
            if code is not None:
                freq = {draft.code: draft.freq for draft in drafts}
                row.update(
                    verdict="SELECT",
                    code=code,
                    chose_most_frequent=freq[code] == max(freq.values()),
                    chose_vote=code == offered[0],
                )
                return code
            found = (
                spec_.choice_error(response, offered, select_only=True)
                if len(errors) < spec_.MAX_CHOICE_ERRORS
                else None
            )
            if found is None:
                break
            # A code not offered: its tool error goes back in the same step.
            sent, error, entry = found
            errors.append(entry)
            senior_messages = [
                *senior_messages,
                sent,
                ModelRequest(parts=[error], instructions=instructions),
            ]
        row.update(verdict="FALLBACK", code=offered[0], fallback="most_frequent")
        return offered[0]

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


def cope_model(
    worker: Model,
    senior: Model,
    *,
    worker_settings: dict[str, Any],
    senior_settings: dict[str, Any],
    log_path: Path,
    task: str,
    senior_max_images: int | None = None,
) -> CopeModel:
    """The COPE wrapper with ``RPENT_COPE_GATE_RETRY`` (``wrapper`` | ``none``, no default)."""
    gate_retry = os.environ.get(GATE_RETRY_ENV) or ""
    if gate_retry not in spec_.GATE_RETRIES:
        raise ValueError(
            f"{GATE_RETRY_ENV} must be one of {list(spec_.GATE_RETRIES)} (no default), "
            f"got {gate_retry!r}"
        )
    return CopeModel(
        worker,
        senior,
        spec=cope_spec(gate_retry),
        worker_settings=worker_settings,
        senior_settings=senior_settings,
        log_path=log_path,
        task=task,
        senior_max_images=senior_max_images,
    )
