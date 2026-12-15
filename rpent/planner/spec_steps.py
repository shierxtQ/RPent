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

"""Sampled steps: every worker step is sampled and one sample is taken (opt-in).

``RPENT_SPEC_MODE=b4`` ("best of 4", in the escalation wrapper): at every
worker request the worker's exact request is sent ``RPENT_SPEC_SAMPLES`` times
(default 4) in parallel, as a verify turn's drafts are, and the samples with a
call are grouped into drafts A-D (a sample is its reply's whole call sequence,
as in a verify turn). The senior is asked at every such step, also when all
samples made the same calls. Its request is the worker's (the shared
history under the senior's image window, at the senior's settings) plus the
verify message (the worker's state-changing calls since the senior's previous
request, then the drafts), with ``choose_draft`` as its only tool and
``tool_choice="required"``. It can only select. A first ``choose_draft`` call
without an offered code (unoffered, missing or unparsable) gets the verify
turns' tool error naming the valid codes, without their "or act as usual",
once, in the same step; a second answer without an offered code, or one whose
first call is not ``choose_draft``, is a FALLBACK: the most frequent draft runs
(ties: the lowest sample index), the draft ``mv`` takes. The chosen draft's
sample reply is returned unchanged as the worker's own turn, so every call the
senior saw in that draft runs, and no other; the senior's reply never enters
the history. There are no other senior turns. The senior's requests are logged
as ``select`` rows.

``RPENT_SPEC_MODE=mv`` (majority of 4, :class:`VoteModel`, without the
escalation wrapper): the most frequent draft's sample is the step (the majority
over whole call sequences).

``RPENT_SPEC_MODE=qg4`` (in the escalation wrapper, with
``RPENT_SPEC_CHOICE_ENUM=fixed``): the samples with a call are the candidates,
numbered 1..k in sample order and not grouped. The worker is asked first, as a
gate: its request is the samples' own (the same history and settings, its
thinking switch included) plus one user message, :data:`GATE_HEADER` and one
:data:`GATE_CANDIDATE` line per candidate (its text cut at
:data:`GATE_TEXT_CHARS`, each call's arguments at :data:`GATE_ARGS_CHARS`),
without tools or a tool choice. ``RPENT_SPEC_GATE_RETRY`` (no default) sends
it through the worker's retry wrapper (``wrapper``: only a request that still
fails is a gate error) or once (``none``). Its reply's text decides
(:func:`parse_gate`): the first JSON object in it by its ``selection`` (a JSON
integer, or a string of ASCII digits), or, only when no object decodes (as
Qwen's JSON with a single-quoted reason), the first ``"selection": n`` inside
braces. 1..k runs that candidate's own sample reply (path ``gate_pick``,
verdict GATE); 0, no such selection, a selection out of range, or a failed
request leads to ``b4``'s selection over the candidates' drafts (path
``gate_zero``, ``gate_unparsable``, ``gate_out_of_range`` or ``gate_error``;
verdict SELECT or FALLBACK). Its message is ``b4``'s with the window header
:data:`QG4_SELECT_HEADER`; a gate pick is a selection too, so the window holds
the calls since the previous selection, the gate's or the senior's, as in
``b4``. The gate's reply, like the senior's, never enters the history. Its row
also has ``candidates`` (sample indices), ``gate`` (tokens, latency, the
message's cuts, retries and their backoff, the reply cut at
:data:`GATE_REPLY_CHARS`, the parsed selection and reason, the route that read
the selection, ``parse``, any error), ``path`` and ``ran_vote`` (whether the
sample that ran is in draft A, ``mv``'s pick).

In all three, a step without a draft (every sample text-only or failed) takes
the first sample that returned, as the worker alone would (no gate in
``qg4``: path ``no_candidates``), and a step whose every sample failed makes
the worker's own request (with its retries, logged as a ``fallback`` worker
row). Each step logs one row (``spec`` in ``b4`` and ``qg4``, ``vote`` in
``mv``); the samples', the gate's and the senior's time counts toward the
planner budget.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from rpent.planner import spec_verify as spec_

#: The senior row reason of a ``b4`` selection request.
SELECT = "select"
#: The worker row reason of a step whose every sample failed.
FALLBACK = "fallback"
#: The ``mv`` log, next to the escalation wrapper's (which an ``mv`` run never writes).
VOTE_LOG = "vote.jsonl"
#: ``b4``: the senior chose an offered code (SELECT) or did not (FALLBACK: draft A runs).
B4_VERDICTS = ("SELECT", "FALLBACK", "NO_DRAFTS", "ERROR")
#: ``mv``: draft A runs (VOTE).
MV_VERDICTS = ("VOTE", "NO_DRAFTS", "ERROR")
#: Selection requests of a ``b4`` step at most: the first, and one per tool error.
SELECT_ATTEMPTS = 1 + spec_.MAX_CHOICE_ERRORS
#: ``b4``'s verify message: the role note (its first line), the window header (the
#: first selection of an episode has the no-calls line instead), the closing line.
SELECT_ROLE = (
    "[b4 selection] Each step, a small model (Qwen) proposes up to 4 candidate next "
    "calls for the robot. Select the one that should run next. You select only; you "
    "cannot write your own call."
)
SELECT_HEADER = "Since your last selection, these state-changing calls ran:"
#: ``qg4``'s window header: the last selection may be the gate's pick, not the senior's.
QG4_SELECT_HEADER = "Since the last selection, these state-changing calls ran:"
SELECT_FIRST = "No state-changing calls have run yet."
SELECT_FOOTER = "Call choose_draft with the code of the candidate that should run next."
#: ``choose_draft``'s description in ``b4``.
SELECT_DESCRIPTION = (
    "Select which of Qwen's candidate calls runs next. It runs as Qwen's call, "
    "exactly as listed."
)
#: ``qg4``'s decision paths: the gate picked a candidate; the senior selected because
#: the gate chose 0, gave no parsable selection, one out of range, or failed; or no
#: sample made a call (no gate, no senior).
GATE_PICK = "gate_pick"
GATE_ZERO = "gate_zero"
GATE_UNPARSABLE = "gate_unparsable"
GATE_OUT_OF_RANGE = "gate_out_of_range"
GATE_ERROR = "gate_error"
NO_CANDIDATES = "no_candidates"
QG4_PATHS = (
    GATE_PICK,
    GATE_ZERO,
    GATE_UNPARSABLE,
    GATE_OUT_OF_RANGE,
    GATE_ERROR,
    NO_CANDIDATES,
)
#: The paths on which the senior selects, as in ``b4``.
SELECT_PATHS = (GATE_ZERO, GATE_UNPARSABLE, GATE_OUT_OF_RANGE, GATE_ERROR)
#: ``qg4``: the gate's pick runs (GATE), else the senior's selection as in ``b4``.
QG4_VERDICTS = ("GATE", "SELECT", "FALLBACK", "NO_DRAFTS", "ERROR")
#: ``qg4``'s gate message, the one place of its wording: the header, a blank line,
#: then one candidate line per candidate (its text, cut, and every call in order).
GATE_HEADER = (
    "[gate] Below are up to 4 candidate next steps proposed for the robot. Judge "
    "each against the task goal, the current robot state and the remaining step "
    "budget. Select a candidate only if it is safe and useful now. If no candidate "
    "is acceptable, select 0. Do not propose a new action and do not call any tool. "
    'Reply with JSON only: {"selection": <candidate number, or 0>, "reason": '
    '"<short reason>"}'
)
GATE_CANDIDATE = "Candidate {n}: {text} / calls: {calls}"
GATE_CALL = "{tool}({args})"
GATE_CALLS_JOIN = "; "
#: A candidate's text, and each of its calls' arguments (compact JSON, as the verify
#: message's window shows a call), in the gate message.
GATE_TEXT_CHARS = 2000
GATE_ARGS_CHARS = 1000
#: The gate reply kept in a step row (long enough that every reply of the gate smoke is whole).
GATE_REPLY_CHARS = 4000
#: How the gate's selection was read (a step row's ``gate["parse"]``; None without one):
#: from the first JSON object that decodes, or rescued when no object decodes.
PARSE_STRICT = "strict"
PARSE_RESCUED = "rescued"
GATE_PARSES = (PARSE_STRICT, PARSE_RESCUED)
#: A string ``selection``: ASCII digits only (no sign, space or other digits).
_DIGITS = re.compile(r"[0-9]+")
#: The rescue's ``"selection"\s*:\s*"?\s*(-?[0-9]+)(?![0-9.eE])\s*"?``: ASCII digits, not
#: the start of a decimal or an exponent. ``\s*"?\s*`` is written ``\s*(?:"\s*)?`` (the
#: same strings, but a long run of spaces costs linear time, not quadratic), and the
#: trailing ``\s*"?``, which always matches, is left out: neither changes where a match
#: starts or what it captures.
_RESCUE = re.compile(r'"selection"\s*:\s*(?:"\s*)?(-?[0-9]+)(?![0-9.eE])')
_BRACES = re.compile(r"[{}]")


def without_retry(model: Model) -> Model:
    """``model`` without its retry wrappers: samples are sent once (no backoff piles up)."""
    from rpent.planner.retry import RetryingModel

    while isinstance(model, RetryingModel):
        model = model.wrapped
    return model


def retry_stats(model: Model) -> tuple[int, float]:
    """Retries and backoff seconds so far of ``model``'s retry wrappers (0 and 0.0 without one)."""
    from rpent.planner.retry import RetryingModel

    retries, wait_s = 0, 0.0
    while isinstance(model, RetryingModel):
        retries, wait_s = retries + model.retry_count, wait_s + model.retry_wait_s
        model = model.wrapped
    return retries, wait_s


def merge_settings(base: ModelSettings | None, extra: dict[str, Any]) -> ModelSettings:
    """``base`` with a model's own settings on top; ``extra_body`` is merged, not replaced."""
    settings: dict[str, Any] = dict(base or {})
    for key, value in extra.items():
        if key == "extra_body":
            settings["extra_body"] = {**(settings.get("extra_body") or {}), **value}
        else:
            settings[key] = value
    return settings  # type: ignore[return-value]


def select_params(
    params: ModelRequestParameters, codes: Sequence[str]
) -> ModelRequestParameters:
    """The worker's request parameters with ``choose_draft`` (enum ``codes``) as the only tool."""
    tool = spec_.choose_draft_tool(codes, SELECT_DESCRIPTION)
    return dataclasses.replace(params, function_tools=[tool])


def selection_message(
    window: Sequence[dict[str, Any]],
    drafts: Sequence[spec_.Draft],
    sampled: int,
    *,
    first: bool,
    gated: bool = False,
) -> str:
    """``b4``'s verify message: role note, window, drafts (as in a verify turn), closing line.

    The window is the worker's state-changing calls since the last selection.
    At the episode's ``first`` selection an empty window is the no-calls line;
    any other empty window is ``- (none)`` under the header. ``gated``
    (``qg4``, where the last selection may be the gate's pick) changes only
    the header, to :data:`QG4_SELECT_HEADER`.
    """
    lines = [SELECT_ROLE]
    if first and not window:
        lines.append(SELECT_FIRST)
    else:
        header = QG4_SELECT_HEADER if gated else SELECT_HEADER
        lines += [header, *spec_.window_lines(window)]
    lines += [*spec_.draft_lines(drafts, sampled), SELECT_FOOTER]
    return "\n".join(lines)


def selected_code(
    response: ModelResponse, offered: Sequence[str]
) -> tuple[str | None, str | None]:
    """The offered code a selection reply chose with its first call, or None and why not."""
    calls = [part for part in response.parts if isinstance(part, ToolCallPart)]
    if not calls:
        return None, "no tool call"
    if calls[0].tool_name != spec_.CHOOSE_DRAFT:
        return None, f"first call is {calls[0].tool_name}"
    try:
        code = calls[0].args_as_dict().get("code")
    except (ValueError, AttributeError):
        code = None
    if not isinstance(code, str) or code not in offered:
        return None, f"code {code!r} not offered"
    return code, None


def gate_message(
    candidates: Sequence[ModelResponse],
) -> tuple[str, list[dict[str, Any]]]:
    """``qg4``'s gate message for candidates 1..k (each a sample's whole reply), and its cuts.

    A candidate's text is cut at :data:`GATE_TEXT_CHARS`, each call's arguments
    at :data:`GATE_ARGS_CHARS`. Each cut is one entry: the candidate, ``field``
    (``text``, or ``args`` of the reply's call number ``call``, from 0) and the
    full length in ``chars``.
    """
    lines, cuts = [], []
    for n, reply in enumerate(candidates, 1):
        text = spec_.reply_text(reply).strip()
        if len(text) > GATE_TEXT_CHARS:
            cuts.append(
                {"candidate": n, "field": "text", "call": None, "chars": len(text)}
            )
        calls = []
        for j, part in enumerate(spec_.reply_calls(reply)):
            args = spec_.raw_args(part)
            if len(args) > GATE_ARGS_CHARS:
                cuts.append(
                    {"candidate": n, "field": "args", "call": j, "chars": len(args)}
                )
            calls.append(
                GATE_CALL.format(tool=part.tool_name, args=args[:GATE_ARGS_CHARS])
            )
        lines.append(
            GATE_CANDIDATE.format(
                n=n, text=text[:GATE_TEXT_CHARS], calls=GATE_CALLS_JOIN.join(calls)
            )
        )
    return "\n".join([GATE_HEADER, "", *lines]), cuts


def gate_template_sha256() -> str:
    """sha256 of the gate message's wording, formats and cuts (the config row's ``gate_template_sha256``)."""
    template = [
        GATE_HEADER,
        GATE_CANDIDATE,
        GATE_CALL,
        GATE_CALLS_JOIN,
        GATE_TEXT_CHARS,
        GATE_ARGS_CHARS,
    ]
    return hashlib.sha256(json.dumps(template).encode()).hexdigest()


def gate_request(
    params: ModelRequestParameters, settings: ModelSettings
) -> tuple[ModelRequestParameters, ModelSettings]:
    """The gate's parameters and settings: the worker's, without any tool or tool choice."""
    tools = {"function_tools": [], "output_tools": [], "native_tools": []}
    gate_settings = {k: v for k, v in settings.items() if k != "tool_choice"}
    return (
        dataclasses.replace(params, **tools, allow_text_output=True),
        gate_settings,  # type: ignore[return-value]
    )


def parse_gate(text: str) -> tuple[int | None, str | None, str | None]:
    """The gate's choice in its reply's ``text``: the selection, the reason and how they were read.

    Strict: the first JSON object in ``text`` (tried at each ``{`` in order)
    decides by its ``selection``, an integer (a JSON integer, or a string of
    ASCII digits, as Qwen quotes numbers; no ``selection`` or any other value
    gives none), with its ``reason`` when that is a string. Rescued: only when
    no object decodes (an object nested too deeply to decode counts as none,
    as does Qwen's JSON with a single-quoted reason), the first
    ``"selection": n`` (an optional minus and ASCII digits, quoted or not, not
    followed by a digit, ``.``, ``e`` or ``E``) inside braces (the brace depth
    before it, counted from the start of ``text`` and never below 0, is
    positive) gives the selection, without a reason. Either way a digit string
    longer than Python converts gives none. The rescue is one pass over
    ``text``, so a long reply with many braces stays fast.

    Returns the selection (None: none), the reason, and the route that read
    the selection (:data:`PARSE_STRICT` or :data:`PARSE_RESCUED`; None without
    a selection).
    """
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            found, _ = decoder.raw_decode(text, start)
        except RecursionError:  # too deep to decode: no object, as for a malformed one
            break
        except ValueError:
            start = text.find("{", start + 1)
            continue
        raw, reason = found.get("selection"), found.get("reason")
        selection = None
        if isinstance(raw, int) and not isinstance(raw, bool):
            selection = raw
        elif isinstance(raw, str) and _DIGITS.fullmatch(raw):
            selection = _integer(raw)
        return (
            selection,
            reason if isinstance(reason, str) else None,
            PARSE_STRICT if selection is not None else None,
        )
    selection = _rescued(text)
    return selection, None, PARSE_RESCUED if selection is not None else None


def _rescued(text: str) -> int | None:
    """The first ``"selection": n`` inside braces in ``text`` (:func:`parse_gate`), else None.

    The depth is carried from one match to the next, so each brace is counted once.
    """
    depth, counted = 0, 0
    for match in _RESCUE.finditer(text):
        for brace in _BRACES.finditer(text, counted, match.start()):
            depth = depth + 1 if brace.group() == "{" else max(depth - 1, 0)
        counted = match.start()
        if depth > 0:
            return _integer(match.group(1))
    return None


def _integer(digits: str) -> int | None:
    """``int(digits)``, or None beyond the interpreter's digit limit."""
    try:
        return int(digits)
    except ValueError:
        return None


def gate_path(selection: int | None, candidates: int) -> str:
    """The step's path after the gate answered: a pick of 1..``candidates``, or why not."""
    if selection is None:
        return GATE_UNPARSABLE
    if selection == 0:
        return GATE_ZERO
    return GATE_PICK if 1 <= selection <= candidates else GATE_OUT_OF_RANGE


def new_row(mode: str) -> dict[str, Any]:
    """A step row before its samples (the ``b4``-only keys are added by the caller)."""
    return {
        "mode": mode,
        "samples": [],
        "drafts_latency_s": None,
        "drafts": [],
        "unanimous": None,
        "verdict": None,
        "code": None,
        "fallback": None,
        "taken": None,
        "errors": [],
    }


def record_samples(
    row: dict[str, Any],
    entries: list[dict[str, Any]],
    latency: float,
    spec: spec_.SpecConfig,
) -> tuple[list[spec_.Draft], dict[int, ModelResponse]]:
    """Group a step's samples into drafts and record them, with unanimity (all samples, one call)."""
    drafts, replies = spec_.drafts_of(entries, spec.coord_tol_m)
    row.update(
        samples=entries,
        drafts_latency_s=latency,
        drafts=[draft.as_row() for draft in drafts],
        unanimous=len(drafts) == 1 and drafts[0].freq == spec.samples,
    )
    row["errors"] += [
        f"sample {e['i']}: {e['error']}" for e in entries if e.get("error")
    ]
    return drafts, replies


def taken_row(reply: ModelResponse, sample: int | None) -> dict[str, Any]:
    """What the step returned: the sample (None: the worker's own request) and its calls."""
    calls = spec_.reply_calls(reply)
    return {
        "sample": sample,
        "tool": calls[0].tool_name if calls else None,
        "args": spec_.raw_args(calls[0]) if calls else None,
        "calls": len(calls),
        "sequence": spec_.call_rows(calls),
        "tool_call_ids": [part.tool_call_id for part in calls],
    }


def append_row(path: Path | None, row: dict[str, Any]) -> None:
    """One JSON line (no file without a path); a lone surrogate is written escaped.

    As in the escalation log: such a character (a model's escaped one, decoded) has
    no UTF-8 form, and its escape keeps the row JSON; other rows are unchanged.
    """
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", errors="backslashreplace") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


class VoteModel(WrapperModel):
    """The worker alone; each step is the majority of its sampled replies (``RPENT_SPEC_MODE=mv``)."""

    def __init__(
        self,
        worker: Model,
        spec: spec_.SpecConfig,
        *,
        worker_settings: dict[str, Any] | None = None,
        log_path: Path | None = None,
    ) -> None:
        super().__init__(worker)
        if spec.mode != "mv":
            raise ValueError(f"VoteModel runs spec mode mv, got {spec.mode!r}")
        self.spec = spec
        # The agent loop adds the worker's provider settings only to a bare model (Qwen's
        # thinking switch), so the wrapper adds them, as the escalation wrapper does.
        self.worker_settings = worker_settings or {}
        self.log_path = log_path
        self.requests = 0
        append_row(
            log_path, {"config": {"worker": worker.model_name, "spec": spec.as_row()}}
        )

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        spec, request = self.spec, self.requests + 1
        row = new_row(spec.mode)
        settings = merge_settings(model_settings, self.worker_settings)
        try:
            entries, latency = await spec_.send_samples(
                without_retry(self.wrapped),
                messages,
                settings,
                model_request_parameters,
                spec.samples,
                spec.sample_timeout_s,
            )
            drafts, replies = record_samples(row, entries, latency, spec)
            if drafts:
                sample = drafts[0].samples[0]
                row.update(verdict="VOTE", code=drafts[0].code)
            elif replies:
                sample = min(replies)
                row.update(verdict="NO_DRAFTS", fallback="first_sample")
            else:
                sample = None
                row.update(verdict="NO_DRAFTS", fallback="worker_request")
            reply = (
                replies[sample]
                if sample is not None
                else await self._worker_request(
                    request, messages, settings, model_request_parameters
                )
            )
        except BaseException as exc:
            row["verdict"] = "ERROR"
            row["errors"].append(f"{type(exc).__name__}: {exc}"[:2000])
            append_row(self.log_path, {"request": request, "vote": row})
            raise
        row["taken"] = taken_row(reply, sample)
        self.requests += 1
        append_row(self.log_path, {"request": request, "vote": row})
        return reply

    async def _worker_request(
        self,
        request: int,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse:
        """The worker's own request (with its retries), logged as a ``fallback`` worker row."""
        record = {
            "request": request,
            "role": "worker",
            "reason": FALLBACK,
            "model": self.wrapped.model_name,
        }
        started = time.monotonic()
        try:
            response = await self.wrapped.request(messages, model_settings, params)
        except Exception as exc:
            append_row(
                self.log_path,
                record
                | {
                    "latency_s": round(time.monotonic() - started, 3),
                    "error": f"{type(exc).__name__}: {exc}"[:2000],
                },
            )
            raise
        usage = response.usage
        append_row(
            self.log_path,
            record
            | {
                "latency_s": round(time.monotonic() - started, 3),
                "input_tokens": usage.input_tokens,
                "cached_input_tokens": usage.cache_read_tokens,
                "output_tokens": usage.output_tokens,
                "tools": [
                    p.tool_name for p in response.parts if isinstance(p, ToolCallPart)
                ],
            },
        )
        return response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncIterator[StreamedResponse]:
        # The vote needs complete replies, so stream the finished one.
        from rpent.planner.escalation import _ReplayStream

        response = await self.request(
            messages, model_settings, model_request_parameters
        )
        yield _ReplayStream(
            model_request_parameters=model_request_parameters, _response=response
        )
