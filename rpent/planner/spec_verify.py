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

"""Verify turns of the escalation wrapper: the worker drafts, the senior chooses (opt-in).

``RPENT_SPEC=1`` (with ``RPENT_ESCALATION=1``, no takeover, no events mode)
turns every senior turn into a verify turn. The worker's exact next request is
sent ``RPENT_SPEC_SAMPLES`` times (default 4) in parallel, with the provider's
default sampling and without the worker's retry wrapper. A reply's tool calls,
all of them in order, are its sample, and the samples are grouped into drafts
A, B, ... (the same tools with the same arguments in the same order, each
coordinate within ``RPENT_SPEC_COORD_TOL_M``, default 0.02 m, call by call;
most frequent first, ties by sample index). Samples still running after
``RPENT_SPEC_SAMPLE_TIMEOUT_S`` (default 120) are cancelled. The senior's request
is the usual one plus one more user message (the worker's state-changing calls
since the senior's last turn, then the drafts) and one more tool,
``choose_draft(code)``. ``RPENT_SPEC_CHOICE_ENUM`` (no default) sets its enum:
``present`` lists the codes offered, and the tool comes only with drafts;
``fixed`` lists every code a turn can have (A-D for 4 samples) in every senior
request, so the senior's tool list never changes. If the senior's first call is
``choose_draft`` with an offered code, the chosen draft's calls run in its place
(ACCEPT for A, PICK otherwise): the first under the senior's call id, a later
one under that id with ``_2``, ``_3``, ...; the senior's other calls are
dropped. A first ``choose_draft`` call without an offered code gets a tool
error in the same turn: the senior's next request has its reply up to that call
and pydantic-ai's retry prompt naming the valid codes, and that reply gives the
verdict (at most :data:`MAX_CHOICE_ERRORS` such errors per turn; each is logged).
Anything else is an OVERRIDE and runs as a plain senior turn, without
``choose_draft`` (a ``choose_draft`` call left in the reply is removed and
logged as an invalid choice). Without any draft (every sample text-only or
failed: NO_DRAFTS) the turn is a plain senior turn. A give-up turn takes no
samples: the worker's intercepted ``finish`` is the only draft.

``RPENT_SPEC_MODE`` selects when the senior comes in:

- ``s1`` (default): at the wrapper's usual turns (plan, stall, errors, check-in
  every ``RPENT_ESCALATION_CHECKIN`` requests, give-up);
- ``s2`` (with ``RPENT_ESCALATION_CHECKIN=window``): the check-in counter is
  replaced by a window of the worker's state-changing calls since the senior's
  last turn (reason ``window``, once it holds k calls). k starts at
  ``RPENT_SPEC_K0`` and after a verify turn becomes k + 1 on ACCEPT, stays on
  PICK or NO_DRAFTS, and halves on OVERRIDE, within ``RPENT_SPEC_KMIN`` (1) and
  ``RPENT_SPEC_KMAX`` (8). ``RPENT_SPEC_AIMD_SCOPE`` sets which verify turns
  move k (``all``; ``window``: the window turns only; ``no_giveup``: all but
  the give-up review) and ``RPENT_SPEC_AIMD_MATCH`` how an OVERRIDE that makes
  a draft's calls (all of them, in order) counts for k (``override``; ``draft``:
  as that draft's ACCEPT or PICK; the verdict stays OVERRIDE). These three have
  no default;
- ``b4``, ``mv`` and ``qg4`` (:mod:`rpent.planner.spec_steps`): every worker
  step is sampled; the senior selects one sample (``b4``), the majority is
  taken (``mv``, without the senior), or the worker itself picks a candidate
  as a gate and the senior selects as in ``b4`` only when the gate picks none
  (``qg4``, which needs ``RPENT_SPEC_CHOICE_ENUM=fixed`` and
  ``RPENT_SPEC_GATE_RETRY``: ``wrapper`` sends the gate's request through the
  worker's retry wrapper, ``none`` sends it once; no default).

``RPENT_SPEC_DRAFT_TIME`` (``count`` or ``exclude``; no default in ``s1`` and
``s2``) sets whether a turn's draft batch counts toward the planner's
active-time budget or is excluded from it like a retry backoff
(:mod:`rpent.planner.timing`). ``b4``, ``mv`` and ``qg4`` take none: their
samples are the steps, and their time counts.

A tool result is state-changing (an *act* call) when its JSON names its own
tool in ``log.command.action``, as the toolkit's state capture after every
non-readonly tool does; perception and file tools are *look* calls and never
enter the window. The senior's own calls (a chosen draft included) never enter
it either; the worker's call after a text-only senior reply does. Every verify
turn writes one ``spec`` row to ``escalation.jsonl`` and the config row records
the settings under ``spec``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import math
import os
import re
import string
import time
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

SPEC_MODES = ("s1", "s2", "b4", "mv", "qg4")
#: Modes whose senior turns are verify turns (the escalation wrapper's routing).
VERIFY_MODES = ("s1", "s2")
#: Modes that sample every worker step (:mod:`rpent.planner.spec_steps`).
STEP_MODES = ("b4", "mv", "qg4")
#: The mode whose worker gates its own samples before the senior selects.
QG4 = "qg4"
#: ``RPENT_SPEC_GATE_RETRY`` (``qg4`` only, no default): ``wrapper`` sends the gate's
#: request through the worker's retry wrapper (rate limits, server errors and transient
#: failures retried, the backoff excluded from the active time); ``none`` sends it once.
GATE_RETRIES = ("wrapper", "none")
#: The S2 trigger, and the ``RPENT_ESCALATION_CHECKIN`` value that selects it.
WINDOW = "window"
CHOOSE_DRAFT = "choose_draft"
#: Tool errors a verify turn returns for ``choose_draft`` without an offered code;
#: pydantic-ai's default retry budget for the agent's own tools.
MAX_CHOICE_ERRORS = 1
#: ``RPENT_SPEC_CHOICE_ENUM``: ``present`` lists only the codes offered, and
#: ``choose_draft`` comes only with drafts; ``fixed`` lists every code a turn can
#: have (A-D for 4 samples) in every request that can choose.
CHOICE_ENUMS = ("present", "fixed")
#: A verify turn that did not complete (the senior call failed, or the turn was cancelled) is ``ERROR``.
VERDICTS = ("ACCEPT", "PICK", "OVERRIDE", "NO_DRAFTS", "ERROR")
DEFAULT_K_MIN = 1
DEFAULT_K_MAX = 8
DEFAULT_SAMPLES = 4
#: Draft codes are letters; at most this many samples (codes A-H).
MAX_SAMPLES = 8
DEFAULT_COORD_TOL_M = 0.02
DEFAULT_SAMPLE_TIMEOUT_S = 120.0
#: ``RPENT_SPEC_DRAFT_TIME``: whether the draft batches count toward the active-time budget.
DRAFT_TIMES = ("count", "exclude")
#: ``RPENT_SPEC_AIMD_SCOPE`` (s2): which verify turns move k.
AIMD_SCOPES = ("all", WINDOW, "no_giveup")
#: ``RPENT_SPEC_AIMD_MATCH`` (s2): how an OVERRIDE that makes a draft's call counts for k.
AIMD_MATCHES = ("override", "draft")
#: The give-up review's trigger (the wrapper's reason).
GIVEUP = "giveup"
#: Arguments compared by distance (within the tolerance), per tool.
COORDINATE_FIELDS: Mapping[str, tuple[str, ...]] = {
    "move_to": ("xyz",),
    "scripted_grasp": ("xyz",),
    "move_delta": ("dxyz",),
    "navigate_to": ("xy",),
}
WINDOW_ARGS_CHARS = 200
REASON_CHARS = 160
#: Error text kept in a spec row's window entry.
LOG_TEXT_CHARS = 2000
HEADER = "[spec verify] Since your last turn Qwen made these state-changing calls:"
EMPTY_WINDOW = "- (none)"
FOOTER = (
    "To accept a draft, call choose_draft with its code and nothing else. "
    "Otherwise act as usual."
)
CHOOSE_DRAFT_DESCRIPTION = (
    "Accept one of Qwen's sampled next calls from the [spec verify] message; "
    "it then runs as your own call."
)
#: Every variable :func:`spec_from_env` reads.
ENV_VARS = (
    "RPENT_SPEC",
    "RPENT_SPEC_MODE",
    "RPENT_SPEC_K0",
    "RPENT_SPEC_KMIN",
    "RPENT_SPEC_KMAX",
    "RPENT_SPEC_SAMPLES",
    "RPENT_SPEC_COORD_TOL_M",
    "RPENT_SPEC_SAMPLE_TIMEOUT_S",
    "RPENT_SPEC_DRAFT_TIME",
    "RPENT_SPEC_AIMD_SCOPE",
    "RPENT_SPEC_AIMD_MATCH",
    "RPENT_SPEC_CHOICE_ENUM",
    "RPENT_SPEC_GATE_RETRY",
)
#: The window variables, which apply to ``s2`` only.
WINDOW_VARS = (
    "RPENT_SPEC_K0",
    "RPENT_SPEC_KMIN",
    "RPENT_SPEC_KMAX",
    "RPENT_SPEC_AIMD_SCOPE",
    "RPENT_SPEC_AIMD_MATCH",
)
_NUMBER = re.compile(r"^\s*-?\d+(\.\d+)?([eE][-+]?\d+)?\s*$")


@dataclasses.dataclass(frozen=True)
class SpecConfig:
    """Settings of the verify turns and sampled steps (see the module docstring)."""

    mode: str = "s1"
    #: The window's first k; ``s2`` needs it (no default), ``s1`` has no window.
    k0: int | None = None
    k_min: int = DEFAULT_K_MIN
    k_max: int = DEFAULT_K_MAX
    samples: int = DEFAULT_SAMPLES
    coord_tol_m: float = DEFAULT_COORD_TOL_M
    sample_timeout_s: float = DEFAULT_SAMPLE_TIMEOUT_S
    #: One of :data:`DRAFT_TIMES`; required in ``s1``/``s2`` (no default). ``b4``,
    #: ``mv`` and ``qg4`` take none: their samples are the steps, which always count.
    draft_time: str | None = None
    #: ``s2`` only, required: one of :data:`AIMD_SCOPES` and of :data:`AIMD_MATCHES`.
    aimd_scope: str | None = None
    aimd_match: str | None = None
    #: One of :data:`CHOICE_ENUMS`; required where the senior chooses (not ``mv``);
    #: ``qg4`` takes ``fixed`` only.
    choice_enum: str | None = None
    #: ``qg4`` only, required: one of :data:`GATE_RETRIES` (no default).
    gate_retry: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in SPEC_MODES:
            raise ValueError(
                f"spec mode must be one of {SPEC_MODES}, got {self.mode!r}"
            )
        if self.window and (
            self.k0 is None or not 1 <= self.k_min <= self.k0 <= self.k_max
        ):
            raise ValueError(
                f"spec s2 needs 1 <= k_min <= k0 <= k_max (k0 has no default), got "
                f"{self.k_min}, {self.k0}, {self.k_max}"
            )
        if self.stepwise:
            if self.draft_time not in (None, "count"):
                raise ValueError(
                    f"spec {self.mode} samples every step, and that time always counts"
                )
            object.__setattr__(self, "draft_time", "count")
        elif self.draft_time not in DRAFT_TIMES:
            raise ValueError(
                f"spec draft_time must be one of {DRAFT_TIMES} (no default), "
                f"got {self.draft_time!r}"
            )
        if self.window and (
            self.aimd_scope not in AIMD_SCOPES or self.aimd_match not in AIMD_MATCHES
        ):
            raise ValueError(
                f"spec s2 needs aimd_scope in {AIMD_SCOPES} and aimd_match in "
                f"{AIMD_MATCHES} (no default), got {self.aimd_scope!r}, {self.aimd_match!r}"
            )
        if not self.window and (self.aimd_scope or self.aimd_match):
            raise ValueError("spec aimd_scope and aimd_match apply to s2 only")
        if self.senior and self.choice_enum not in CHOICE_ENUMS:
            raise ValueError(
                f"spec {self.mode} needs choice_enum in {CHOICE_ENUMS} (no default), "
                f"got {self.choice_enum!r}"
            )
        if not self.senior and self.choice_enum is not None:
            raise ValueError("spec mv has no senior: choice_enum does not apply")
        if self.mode == QG4 and self.choice_enum != "fixed":
            raise ValueError(
                f"spec qg4 needs choice_enum 'fixed', got {self.choice_enum!r}"
            )
        if self.mode == QG4 and self.gate_retry not in GATE_RETRIES:
            raise ValueError(
                f"spec qg4 needs gate_retry in {GATE_RETRIES} (no default), "
                f"got {self.gate_retry!r}"
            )
        if self.mode != QG4 and self.gate_retry is not None:
            raise ValueError(f"spec gate_retry applies to qg4 only, not {self.mode}")
        if not 1 <= self.samples <= MAX_SAMPLES:
            raise ValueError(
                f"spec samples must be 1-{MAX_SAMPLES}, got {self.samples}"
            )
        if not self.coord_tol_m >= 0 or not self.sample_timeout_s > 0:
            raise ValueError("spec coord_tol_m must be >= 0 and sample_timeout_s > 0")

    @property
    def window(self) -> bool:
        """Whether the senior comes in on the act-call window (``s2``)."""
        return self.mode == "s2"

    @property
    def stepwise(self) -> bool:
        """Whether every worker step is sampled (``b4``, ``mv``, ``qg4``)."""
        return self.mode in STEP_MODES

    @property
    def senior(self) -> bool:
        """Whether the senior chooses among the drafts (every mode but ``mv``)."""
        return self.mode != "mv"

    def choice_codes(self, offered: Sequence[str]) -> list[str] | None:
        """The ``choose_draft`` enum of a request that offers ``offered``; None: no tool.

        ``present``: the offered codes, and no tool without drafts. ``fixed``:
        every code a turn can have, drafts or not, so the tool list never changes.
        """
        if self.choice_enum == "fixed":
            return list(string.ascii_uppercase[: self.samples])
        return list(offered) or None

    def as_row(self) -> dict[str, Any]:
        """The config row's ``spec`` entry; the window's k is null outside ``s2``.

        ``gate_retry`` is listed in ``qg4`` only, so the other modes' rows are unchanged.
        """
        return {
            "mode": self.mode,
            "samples": self.samples,
            "coord_tol_m": self.coord_tol_m,
            "sample_timeout_s": self.sample_timeout_s,
            "k0": self.k0 if self.window else None,
            "k_min": self.k_min if self.window else None,
            "k_max": self.k_max if self.window else None,
            "draft_time": self.draft_time,
            "aimd_scope": self.aimd_scope if self.window else None,
            "aimd_match": self.aimd_match if self.window else None,
            "choice_enum": self.choice_enum,
            **({"gate_retry": self.gate_retry} if self.mode == QG4 else {}),
        }


def spec_from_env(environ: Mapping[str, str] | None = None) -> SpecConfig | None:
    """The verify-turn settings when ``RPENT_SPEC=1``; None when it is unset or 0.

    Any other value of ``RPENT_SPEC``, any ``RPENT_SPEC_*`` variable while it is
    off, a window variable outside ``s2``, a draft time in ``b4``/``mv``/``qg4``,
    a choice enum in ``mv`` and a gate retry outside ``qg4`` are refused rather
    than ignored. These have no default: ``RPENT_SPEC_DRAFT_TIME``
    (``s1``/``s2``), ``RPENT_SPEC_CHOICE_ENUM`` (all but ``mv``; ``fixed`` in
    ``qg4``), ``RPENT_SPEC_GATE_RETRY`` (``qg4``), and in ``s2``
    ``RPENT_SPEC_K0``, ``RPENT_SPEC_AIMD_SCOPE`` and ``RPENT_SPEC_AIMD_MATCH``.
    """
    env = os.environ if environ is None else environ
    flag = env.get("RPENT_SPEC") or "0"
    stray = [name for name in ENV_VARS[1:] if env.get(name)]
    if flag not in ("0", "1") or (flag == "0" and stray):
        raise ValueError(
            f"RPENT_SPEC must be 1 for the verify turns (got {flag!r}; also set: {stray})"
        )
    if flag == "0":
        return None
    mode = env.get("RPENT_SPEC_MODE") or "s1"
    if mode != "s2" and (window := [n for n in WINDOW_VARS if env.get(n)]):
        raise ValueError(f"{window} apply only with RPENT_SPEC_MODE=s2")
    if mode != QG4 and env.get("RPENT_SPEC_GATE_RETRY"):
        raise ValueError("RPENT_SPEC_GATE_RETRY applies only with RPENT_SPEC_MODE=qg4")
    refused = {
        "b4": ["RPENT_SPEC_DRAFT_TIME"],
        "mv": ["RPENT_SPEC_DRAFT_TIME", "RPENT_SPEC_CHOICE_ENUM"],
        QG4: ["RPENT_SPEC_DRAFT_TIME"],
    }
    if extra := [name for name in refused.get(mode, []) if env.get(name)]:
        raise ValueError(f"RPENT_SPEC_MODE={mode} takes no {extra}")
    required = {
        "s1": ["RPENT_SPEC_DRAFT_TIME", "RPENT_SPEC_CHOICE_ENUM"],
        "s2": [
            "RPENT_SPEC_DRAFT_TIME",
            "RPENT_SPEC_CHOICE_ENUM",
            "RPENT_SPEC_K0",
            "RPENT_SPEC_AIMD_SCOPE",
            "RPENT_SPEC_AIMD_MATCH",
        ],
        "b4": ["RPENT_SPEC_CHOICE_ENUM"],
        QG4: ["RPENT_SPEC_CHOICE_ENUM", "RPENT_SPEC_GATE_RETRY"],
    }.get(mode, [])
    if missing := [name for name in required if not env.get(name)]:
        raise ValueError(f"RPENT_SPEC_MODE={mode} needs {missing} (no default)")

    def number(name: str, default: float | None, kind: type) -> Any:
        raw = env.get(name)
        try:
            return kind(raw) if raw else default
        except ValueError:
            raise ValueError(f"{name} must be a {kind.__name__}, got {raw!r}") from None

    return SpecConfig(
        mode=mode,
        k0=number("RPENT_SPEC_K0", None, int),
        k_min=number("RPENT_SPEC_KMIN", DEFAULT_K_MIN, int),
        k_max=number("RPENT_SPEC_KMAX", DEFAULT_K_MAX, int),
        samples=number("RPENT_SPEC_SAMPLES", DEFAULT_SAMPLES, int),
        coord_tol_m=number("RPENT_SPEC_COORD_TOL_M", DEFAULT_COORD_TOL_M, float),
        sample_timeout_s=number(
            "RPENT_SPEC_SAMPLE_TIMEOUT_S", DEFAULT_SAMPLE_TIMEOUT_S, float
        ),
        draft_time=env.get("RPENT_SPEC_DRAFT_TIME") or None,
        aimd_scope=env.get("RPENT_SPEC_AIMD_SCOPE") or None,
        aimd_match=env.get("RPENT_SPEC_AIMD_MATCH") or None,
        choice_enum=env.get("RPENT_SPEC_CHOICE_ENUM") or None,
        gate_retry=env.get("RPENT_SPEC_GATE_RETRY") or None,
    )


def aimd(k: int, verdict: str, config: SpecConfig) -> int:
    """The next window size: k + 1 on ACCEPT, k // 2 on OVERRIDE, else k (within bounds)."""
    if verdict == "ACCEPT":
        return min(k + 1, config.k_max)
    if verdict == "OVERRIDE":
        return max(k // 2, config.k_min)
    return k


def aimd_verdict(
    trigger: str, verdict: str, matched: str | None, config: SpecConfig
) -> str | None:
    """The verdict an ``s2`` verify turn's k follows; None when the turn leaves k alone.

    Outside ``aimd_scope`` (``window``: a turn of another trigger; ``no_giveup``:
    the give-up review) k stays. With ``aimd_match="draft"`` an OVERRIDE that
    makes draft ``matched``'s calls counts as ACCEPT for A, PICK otherwise.
    """
    if not config.window:
        return None
    if (config.aimd_scope == WINDOW and trigger != WINDOW) or (
        config.aimd_scope == "no_giveup" and trigger == GIVEUP
    ):
        return None
    if verdict == "OVERRIDE" and matched is not None and config.aimd_match == "draft":
        return "ACCEPT" if matched == "A" else "PICK"
    return verdict


# -- the window: the worker's state-changing calls since the senior's last turn --


def parse_result(part: ToolReturnPart) -> dict:
    """A tool return's JSON object (the first dict, or JSON-object string, in its content)."""
    content = part.content if isinstance(part.content, list) else [part.content]
    for item in content:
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


def tool_returns(messages: Sequence[ModelMessage]) -> list[ToolReturnPart]:
    """Every tool return in the history, oldest first."""
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def tool_calls(messages: Sequence[ModelMessage]) -> dict[str, ToolCallPart]:
    """The history's tool calls by ``tool_call_id``."""
    return {
        part.tool_call_id: part
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    }


def is_act(tool: str, result: Mapping[str, Any]) -> bool:
    """Whether a result is a state-changing call's: its ``log.command.action`` is ``tool``."""
    log = result.get("log")
    command = log.get("command") if isinstance(log, dict) else None
    return isinstance(command, dict) and command.get("action") == tool


def compact(value: Any) -> str:
    """Compact JSON (no spaces, non-ASCII kept)."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)


def raw_args(part: ToolCallPart) -> str:
    """A call's arguments as the model wrote them, in compact JSON (unparsable: as sent)."""
    if isinstance(part.args, str):
        try:
            value = json.loads(part.args) if part.args.strip() else {}
        except ValueError:
            return part.args
        return compact(value)
    return compact(part.args or {})


def _first(*values: Any) -> Any:
    return next((v for v in values if v not in (None, "")), None)


def window_entries(
    messages: Sequence[ModelMessage], start: int
) -> list[dict[str, Any]]:
    """The act calls among the tool returns from index ``start`` on, as spec rows record them.

    ``progress`` lists the ``task_progress`` keys whose value differs from the
    state right before the call: the newest earlier act call's state. Before
    the first act call, the look at the highest ``step`` seen stands in (the
    initial state). Looks never replace an act call's state, so a look at an
    older step (such as ``view_env_state(step=2)``) is never the baseline.
    """
    calls = tool_calls(messages)
    entries = []
    before: dict | None = None
    acted = False  # whether ``before`` is an act call's state
    highest = -1  # the highest step of a look that stood in
    for index, part in enumerate(tool_returns(messages)):
        result = parse_result(part)
        progress = result.get("task_progress")
        act = is_act(part.tool_name, result)
        step = result.get("step")
        if not isinstance(step, int) or isinstance(step, bool):
            step = None
        if index >= start and act:
            log = result["log"]
            outcome = log.get("result") if isinstance(log.get("result"), dict) else {}
            error = _first(outcome.get("error"), result.get("error"))
            reason = (
                None if error else _first(outcome.get("reason"), result.get("reason"))
            )
            call = calls.get(part.tool_call_id)
            changed = None
            if isinstance(progress, dict) and isinstance(before, dict):
                changed = {
                    key: [before.get(key), progress.get(key)]
                    for key in [*before, *(k for k in progress if k not in before)]
                    if before.get(key) != progress.get(key)
                }
            entries.append(
                {
                    "tool_call_id": part.tool_call_id,
                    "tool": part.tool_name,
                    "args": raw_args(call) if call is not None else None,
                    "ok": outcome.get("ok"),
                    "error": str(error)[:LOG_TEXT_CHARS] if error else None,
                    "reason": str(reason)[:LOG_TEXT_CHARS] if reason else None,
                    "progress": changed,
                    "success": result.get("success"),
                    "elapsed_s": _first(
                        log.get("elapsed_s"), result.get("agent_elapsed_s")
                    ),
                }
            )
        if not isinstance(progress, dict):
            continue
        if act:
            before, acted = progress, True
        elif not acted and step is not None and step > highest:
            before, highest = progress, step
    return entries


def window_line(entry: Mapping[str, Any]) -> str:
    """One act call of the verdict message: tool and args, then the result's fields."""
    args = entry["args"] if entry.get("args") is not None else "{}"
    fields = [f"{entry['tool']} {args[:WINDOW_ARGS_CHARS]}"]
    if entry.get("ok") is not None:
        fields.append(f"ok={compact(entry['ok'])}")
    if entry.get("error"):
        fields.append(f"error: {entry['error'][:REASON_CHARS]}")
    elif entry.get("reason"):
        fields.append(f"reason: {entry['reason'][:REASON_CHARS]}")
    if entry.get("progress"):
        fields.append(
            "progress: "
            + ", ".join(
                f"{key} {compact(a)}→{compact(b)}"
                for key, (a, b) in entry["progress"].items()
            )
        )
    if entry.get("success") is not None:
        fields.append(f"success={compact(entry['success'])}")
    if isinstance(entry.get("elapsed_s"), (int, float)) and not isinstance(
        entry["elapsed_s"], bool
    ):
        fields.append(f"{entry['elapsed_s']:.1f} s")
    return "- " + " | ".join(fields)


# -- drafts: the worker's sampled next calls, grouped --


def call_rows(parts: Sequence[ToolCallPart]) -> list[dict[str, str]]:
    """Calls as spec rows record a sample's or a draft's ``sequence``: tool and compact args."""
    return [{"tool": part.tool_name, "args": raw_args(part)} for part in parts]


@dataclasses.dataclass(frozen=True)
class Draft:
    """One group of samples: the first member's calls, in order, as the worker wrote them."""

    code: str
    #: The first call; ``rest`` holds the later calls of a multi-call sample.
    part: ToolCallPart
    samples: tuple[int, ...]
    #: ``samples``, or ``giveup`` for the worker's intercepted finish.
    source: str = "samples"
    rest: tuple[ToolCallPart, ...] = ()

    @property
    def parts(self) -> tuple[ToolCallPart, ...]:
        """Every call of the draft, in order: all of them run when it is chosen."""
        return (self.part, *self.rest)

    @property
    def freq(self) -> int:
        return len(self.samples) if self.source == "samples" else 1

    def as_row(self) -> dict[str, Any]:
        """The spec row's draft: ``tool`` and ``args`` of its first call, ``sequence`` of all."""
        return {
            "code": self.code,
            "tool": self.part.tool_name,
            "args": raw_args(self.part),
            "sequence": call_rows(self.parts),
            "freq": self.freq,
            "samples": list(self.samples),
            "source": self.source,
        }


def _canon(value: Any) -> Any:
    """Numbers as floats (numeric strings too), JSON-array strings as lists, recursively.

    Booleans stay distinct from numbers (``true`` is not ``1``).
    """
    if value is None:
        return value
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        if _NUMBER.match(value):
            return float(value)
        if value.strip().startswith("["):
            try:
                parsed = json.loads(value)
            except ValueError:
                return value
            return _canon(parsed) if isinstance(parsed, list) else value
        return value
    if isinstance(value, list):
        return [_canon(item) for item in value]
    if isinstance(value, dict):
        return {key: _canon(item) for key, item in value.items()}
    return value


def canonical_args(part: ToolCallPart) -> dict[str, Any]:
    """A call's arguments for grouping, after the leading-zero repair.

    Arguments that still do not parse come back as pydantic-ai's
    ``{"INVALID_JSON": <text>}``, so they match only the identical text.
    """
    from rpent.planner.tool_args import _repaired

    return _canon(_repaired(part).args_as_dict())


def _point(value: Any) -> list[float] | None:
    if isinstance(value, list) and value and all(isinstance(v, float) for v in value):
        return value
    return None


def same_call(
    a: ToolCallPart, b: ToolCallPart, tol_m: float = DEFAULT_COORD_TOL_M
) -> bool:
    """Same tool and arguments; a coordinate argument may differ by up to ``tol_m``.

    An argument given (even at its default) differs from one left out; arguments
    that do not parse must be identical strings.
    """
    if a.tool_name != b.tool_name:
        return False
    ca, cb = canonical_args(a), canonical_args(b)
    if set(ca) != set(cb):
        return False
    coords = COORDINATE_FIELDS.get(a.tool_name, ())
    for key, value in ca.items():
        pa, pb = (_point(value), _point(cb[key])) if key in coords else (None, None)
        if pa is not None and pb is not None and len(pa) == len(pb):
            if math.dist(pa, pb) > tol_m + 1e-9:
                return False
        elif value != cb[key]:
            return False
    return True


def same_calls(
    a: Sequence[ToolCallPart],
    b: Sequence[ToolCallPart],
    tol_m: float = DEFAULT_COORD_TOL_M,
) -> bool:
    """As many calls, in the same order, each pair :func:`same_call`."""
    return len(a) == len(b) and all(same_call(x, y, tol_m) for x, y in zip(a, b))


def group_samples(
    samples: Sequence[tuple[int, Sequence[ToolCallPart]]],
    tol_m: float = DEFAULT_COORD_TOL_M,
) -> list[Draft]:
    """Drafts A, B, ... from ``(sample index, calls)`` pairs, most frequent first.

    A sample is its reply's calls, all of them in order (at least one). It
    joins the first group whose first member makes :func:`same_calls`; ties in
    size go to the group with the lower first sample index.
    """
    groups: list[list[tuple[int, tuple[ToolCallPart, ...]]]] = []
    for index, parts in sorted(
        ((i, tuple(calls)) for i, calls in samples), key=lambda item: item[0]
    ):
        for group in groups:
            if same_calls(group[0][1], parts, tol_m):
                group.append((index, parts))
                break
        else:
            groups.append([(index, parts)])
    groups.sort(key=lambda group: (-len(group), group[0][0]))
    return [
        Draft(
            string.ascii_uppercase[n],
            group[0][1][0],
            tuple(i for i, _ in group),
            rest=group[0][1][1:],
        )
        for n, group in enumerate(groups)
    ]


def window_lines(window: Sequence[Mapping[str, Any]]) -> list[str]:
    """A verify message's window: one line per act call, or ``- (none)``."""
    return [window_line(entry) for entry in window] or [EMPTY_WINDOW]


def draft_lines(drafts: Sequence[Draft], sampled: int) -> list[str]:
    """A verify message's drafts: the header, then one line per draft.

    ``sampled`` is the number of samples sent (the frequencies' denominator).
    """
    header = f"Qwen's next call, sampled {sampled} time{'s' if sampled != 1 else ''}:"
    return [header, *(draft_line(draft, sampled) for draft in drafts)]


def verdict_message(
    window: Sequence[Mapping[str, Any]], drafts: Sequence[Draft], sampled: int
) -> str:
    """The user message appended to a verify turn's senior request (``s1``, ``s2``)."""
    return "\n".join(
        [HEADER, *window_lines(window), *draft_lines(drafts, sampled), FOOTER]
    )


def draft_line(draft: Draft, sampled: int) -> str:
    """One draft of the verdict message: code, frequency, then every call in order.

    The calls of a multi-call draft are joined by ``then``; each is its tool and
    its arguments as the worker wrote them (compact JSON, uncut).
    """
    calls = " then ".join(f"{p.tool_name} {raw_args(p)}" for p in draft.parts)
    return f"{draft.code} {draft.freq}/{sampled} {calls}"


def choose_draft_tool(
    codes: Sequence[str], description: str = CHOOSE_DRAFT_DESCRIPTION
) -> ToolDefinition:
    """The verify turn's extra senior tool; its enum lists only ``codes``.

    ``description`` is the verify turns' unless given (``b4`` has its own).
    """
    return ToolDefinition(
        name=CHOOSE_DRAFT,
        description=description,
        parameters_json_schema={
            "type": "object",
            "properties": {"code": {"type": "string", "enum": list(codes)}},
            "required": ["code"],
            "additionalProperties": False,
        },
    )


def with_choose_draft(
    params: ModelRequestParameters, codes: Sequence[str]
) -> ModelRequestParameters:
    """``params`` with ``choose_draft`` appended after the existing tools."""
    return dataclasses.replace(
        params, function_tools=[*params.function_tools, choose_draft_tool(codes)]
    )


def tools_sha256(params: ModelRequestParameters) -> str:
    """sha256 of the tool definitions a request sends (names, descriptions, schemas)."""
    tools = [
        [t.name, t.description, t.parameters_json_schema, t.strict]
        for t in [*params.function_tools, *params.output_tools]
    ]
    return hashlib.sha256(
        json.dumps(tools, sort_keys=True, default=str).encode()
    ).hexdigest()


def _call_row(part: ToolCallPart) -> dict[str, Any]:
    return {
        "tool": part.tool_name,
        "args": raw_args(part),
        "tool_call_id": part.tool_call_id,
    }


def chosen_calls(choice: ToolCallPart, draft: Draft) -> list[ToolCallPart]:
    """The draft's calls as the senior's, in place of its ``choose_draft`` call ``choice``.

    The first keeps the senior's call id and item id. Each later call of a
    multi-call draft gets that call id with ``_2``, ``_3``, ... and no item id,
    so every call pairs with its own result on both wires.
    """
    first = dataclasses.replace(
        choice, tool_name=draft.part.tool_name, args=draft.part.args
    )
    return [
        first,
        *(
            dataclasses.replace(
                choice,
                tool_name=part.tool_name,
                args=part.args,
                tool_call_id=f"{choice.tool_call_id}_{n}",
                id=None,
            )
            for n, part in enumerate(draft.rest, 2)
        ),
    ]


def apply_verdict(
    response: ModelResponse, drafts: Sequence[Draft]
) -> tuple[ModelResponse, dict[str, Any]]:
    """The senior's reply with its choice applied, and the spec row's verdict fields.

    ACCEPT (code A) or PICK: the reply's first call is ``choose_draft`` with a
    listed code. That call becomes the chosen draft's calls, all of them in
    order (:func:`chosen_calls`), and the reply keeps its model name, usage and
    text, so it stays the senior's turn in the history. The reply's other calls
    are dropped. Otherwise OVERRIDE (NO_DRAFTS when there are no drafts): every
    ``choose_draft`` call (a later one, or a first one without an offered code
    once the turn's :func:`choice_error` budget is spent) is removed, since the
    agent has no such tool, and the rest of the reply runs.
    """
    parts = response.parts
    calls = [i for i, part in enumerate(parts) if isinstance(part, ToolCallPart)]
    by_code = {draft.code: draft for draft in drafts}
    if calls and parts[calls[0]].tool_name == CHOOSE_DRAFT:
        first = parts[calls[0]]
        code = first.args_as_dict().get("code")
        if isinstance(code, str) and code in by_code:
            chosen = chosen_calls(first, by_code[code])
            kept: list[Any] = []
            for i, part in enumerate(parts):
                if i == calls[0]:
                    kept += chosen
                elif i not in calls:
                    kept.append(part)
            return dataclasses.replace(response, parts=kept), {
                "verdict": "ACCEPT" if code == drafts[0].code else "PICK",
                "code": code,
                "invalid_choice": None,
                "executed": [_call_row(part) for part in chosen],
                "dropped": [_call_row(parts[i]) for i in calls[1:]],
            }
    invalid = [
        {"position": n, **_call_row(parts[i])}
        for n, i in enumerate(calls)
        if parts[i].tool_name == CHOOSE_DRAFT
    ]
    if invalid:
        response = dataclasses.replace(
            response,
            parts=[
                part
                for part in parts
                if not (
                    isinstance(part, ToolCallPart) and part.tool_name == CHOOSE_DRAFT
                )
            ],
        )
    return response, {
        "verdict": "OVERRIDE" if drafts else "NO_DRAFTS",
        "code": None,
        "invalid_choice": invalid or None,
        "executed": [
            _call_row(part) for part in response.parts if isinstance(part, ToolCallPart)
        ],
        "dropped": [],
    }


def choice_error(
    response: ModelResponse, offered: Sequence[str], *, select_only: bool = False
) -> tuple[ModelResponse, RetryPromptPart, dict[str, Any]] | None:
    """The tool error for a reply whose first call is ``choose_draft`` without an offered code.

    None for any other reply. Otherwise the reply up to that call (the senior's
    next request repeats it), pydantic-ai's retry prompt answering the call and
    naming the valid codes (``offered``), and the spec row's entry: the call,
    the error, the reply's later calls (dropped) and its text. A verify turn's
    senior may act instead ("or act as usual"); ``select_only`` (a ``b4`` or
    ``qg4`` selection, whose only tool is ``choose_draft``) leaves that out. A
    selection always has drafts, so the no-drafts text is a verify turn's.
    """
    parts = response.parts
    calls = [i for i, part in enumerate(parts) if isinstance(part, ToolCallPart)]
    if not calls or parts[calls[0]].tool_name != CHOOSE_DRAFT:
        return None
    call = parts[calls[0]]
    code = call.args_as_dict().get("code")
    if isinstance(code, str) and code in offered:
        return None
    named = (
        f"Code {code[:40]!r} was not offered."
        if isinstance(code, str)
        else "No code was given."
    )
    act = "" if select_only else ", or act as usual"
    if not offered:
        valid = "This turn has no drafts, so no code is valid: act as usual."
    elif len(offered) == 1:
        valid = f"The only valid code is {offered[0]}: call choose_draft with it{act}."
    else:
        valid = (
            f"The valid codes are {', '.join(offered)}: call choose_draft with one "
            f"of them{act}."
        )
    error = RetryPromptPart(
        f"{named} {valid}", tool_name=CHOOSE_DRAFT, tool_call_id=call.tool_call_id
    )
    sent = dataclasses.replace(response, parts=parts[: calls[0] + 1])
    return (
        sent,
        error,
        {
            **_call_row(call),
            "error": error.content,
            "dropped": [_call_row(parts[i]) for i in calls[1:]],
            "text": reply_text(response)[:LOG_TEXT_CHARS],
        },
    )


def reply_calls(response: ModelResponse) -> list[ToolCallPart]:
    """A reply's tool calls in order (a sample's whole call sequence)."""
    return [part for part in response.parts if isinstance(part, ToolCallPart)]


def matched_draft(
    response: ModelResponse, drafts: Sequence[Draft], tol_m: float
) -> str | None:
    """The code of the draft whose calls are the reply's calls (:func:`same_calls`), or None.

    Recorded for an OVERRIDE: the senior made a draft's calls itself, all of
    them in order and nothing else, instead of choosing it with ``choose_draft``.
    """
    made = reply_calls(response)
    if not made:
        return None
    return next((d.code for d in drafts if same_calls(made, d.parts, tol_m)), None)


def reply_text(response: ModelResponse) -> str:
    """A reply's text parts, one per line."""
    return "\n".join(p.content for p in response.parts if isinstance(p, TextPart))


async def send_samples(
    sampler: Model,
    messages: list[ModelMessage],
    settings: ModelSettings | None,
    params: ModelRequestParameters,
    count: int,
    timeout_s: float,
) -> tuple[list[dict[str, Any]], float]:
    """Send one request ``count`` times in parallel: a log entry per sample, and the batch's latency.

    Entry ``i`` is the ``i``-th request launched: its first tool call (``tool``,
    ``args``), the number of calls, every call in order (``sequence``, the
    sample), the text, thinking characters, tokens, latency and error. A failed
    sample, or one still running after ``timeout_s`` (then cancelled), has an
    ``error`` and no reply. The caller pops the private keys ``_parts`` (the
    calls) and ``_reply`` (the reply) before logging.
    """

    async def sample(index: int) -> dict[str, Any]:
        started = time.monotonic()
        entry: dict[str, Any] = {"i": index}
        try:
            response = await sampler.request(messages, settings, params)
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        else:
            made = reply_calls(response)
            entry.update(
                tool=made[0].tool_name if made else None,
                args=raw_args(made[0]) if made else None,
                calls=len(made),
                sequence=call_rows(made),
                text=reply_text(response),
                thinking_chars=sum(
                    len(p.content)
                    for p in response.parts
                    if isinstance(p, ThinkingPart)
                ),
                input_tokens=response.usage.input_tokens,
                cached_input_tokens=response.usage.cache_read_tokens,
                output_tokens=response.usage.output_tokens,
                error=None,
                _parts=tuple(made),
                _reply=response,
            )
        entry["latency_s"] = round(time.monotonic() - started, 3)
        return entry

    started = time.monotonic()
    tasks = [asyncio.ensure_future(sample(i)) for i in range(count)]
    try:
        await asyncio.wait(tasks, timeout=timeout_s)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    latency = round(time.monotonic() - started, 3)
    entries = [
        {"i": index, "error": f"timed out after {timeout_s:g} s", "latency_s": latency}
        if task.cancelled()
        else task.result()
        for index, task in enumerate(tasks)
    ]
    return entries, latency


def drafts_of(
    entries: list[dict[str, Any]], tol_m: float
) -> tuple[list[Draft], dict[int, ModelResponse]]:
    """Group sampled entries into drafts; tag each entry with its draft's code.

    Pops the private keys of :func:`send_samples` and returns the replies by
    sample index (samples that returned, with or without a call).
    """
    drafts = group_samples(
        [(e["i"], e["_parts"]) for e in entries if e.get("_parts")], tol_m
    )
    codes = {i: draft.code for draft in drafts for i in draft.samples}
    replies = {}
    for entry in entries:
        entry.pop("_parts", None)
        if (reply := entry.pop("_reply", None)) is not None:
            replies[entry["i"]] = reply
        entry["code"] = codes.get(entry["i"])
    return drafts, replies
