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

"""Evidence checks for the final test's COPE arms (``planner = "cope"``, ``RPENT_BASELINE=cope``).

Validates COPE's ``escalation.jsonl`` log layout (:mod:`rpent.planner.cope`):
one ``cope_step`` row per worker step (steps 1..N, only the last may be ERROR)
holding the sampled-step summary under ``spec`` (:func:`step_problems` with
:func:`draft_problems` and :func:`gate_problems`: samples, drafts, codes, the
gate's cuts, retries, parse route and path, the candidate that ran, and senior
selection attempts and tool errors), paired with per-call rows in the
escalation row schema: a ``worker``/``cope_sample`` row per sample the step row
lists (index, latency, error, tokens), a ``gate``/``cope_gate`` row exactly when
the step row has a gate (its error or tokens and retries), the senior's
``select`` rows (one per attempt the step row lists, the one after a tool error
numbered ``attempt`` 2; none on a gate pick) and the worker's ``fallback`` row
of a step whose every sample failed. No other row may appear.
"""

from __future__ import annotations

import hashlib
import json
import string
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

#: ``checkin`` of a spec ``s2`` rule: GPT-6 comes in once the window holds k act calls
#: (``rpent.planner.spec_verify.WINDOW``); also the reason of those turns.
WINDOW = "window"
#: Spec modes of a final-test arm (``RPENT_SPEC_MODE``): ``s1`` keeps the check-ins, ``s2`` the window.
SPEC_MODES = ("s1", "s2", "b4", "mv", "qg4")
#: Modes that sample every worker step (``rpent.planner.spec_steps``): ``b4``, GPT-6 selects (a
#: hybrid arm without a call rule); ``mv``, the majority of Qwen's samples (a Qwen-alone arm);
#: ``qg4``, Qwen's gate picks a sample and GPT-6 selects as in ``b4`` when it picks none (hybrid).
STEP_MODES = ("b4", "mv", "qg4")
QG4 = "qg4"
#: The sampled-step modes of a hybrid arm without a call rule (GPT-6 selects at worker steps).
SELECT_MODES = ("b4", QG4)
#: The senior row reason of a ``b4`` selection, and the worker row reason of a step whose every
#: sample failed (the worker's own request).
SELECT = "select"
FALLBACK = "fallback"
#: Verdicts of a ``b4``, an ``mv`` and a ``qg4`` step row.
B4_VERDICTS = ("SELECT", "FALLBACK", "NO_DRAFTS", "ERROR")
MV_VERDICTS = ("VOTE", "NO_DRAFTS", "ERROR")
QG4_VERDICTS = ("GATE", "SELECT", "FALLBACK", "NO_DRAFTS", "ERROR")
#: ``qg4``'s decision paths (``rpent.planner.spec_steps.QG4_PATHS``), those on which GPT-6
#: selects, and the gate reply a step row keeps.
GATE_PICK, GATE_ZERO, GATE_UNPARSABLE = "gate_pick", "gate_zero", "gate_unparsable"
GATE_OUT_OF_RANGE, GATE_ERROR, NO_CANDIDATES = (
    "gate_out_of_range",
    "gate_error",
    "no_candidates",
)
QG4_PATHS = (
    GATE_PICK,
    GATE_ZERO,
    GATE_UNPARSABLE,
    GATE_OUT_OF_RANGE,
    GATE_ERROR,
    NO_CANDIDATES,
)
SELECT_PATHS = (GATE_ZERO, GATE_UNPARSABLE, GATE_OUT_OF_RANGE, GATE_ERROR)
GATE_REPLY_CHARS = 4000
#: ``qg4``'s gate message cuts a candidate's text and each call's arguments
#: (``rpent.planner.spec_steps.GATE_TEXT_CHARS`` and ``GATE_ARGS_CHARS``).
GATE_TEXT_CHARS = 2000
GATE_ARGS_CHARS = 1000
#: How the gate's selection was read (``rpent.planner.spec_steps.GATE_PARSES``, a gate's
#: ``parse``): from the first JSON object that decodes, or rescued when none decodes.
GATE_PARSES = ("strict", "rescued")
#: ``qg4``'s gate message (``GATE_HEADER``, ``GATE_CANDIDATE``, ``GATE_CALL`` and
#: ``GATE_CALLS_JOIN`` of ``rpent.planner.spec_steps``): with the two cuts, the template
#: a qg4 config row hashes (:func:`gate_template_sha256`).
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
#: ``qg4``'s ``gate_retry`` (``RPENT_SPEC_GATE_RETRY``, no default): the gate's request
#: through Qwen's retry wrapper, or sent once (``rpent.planner.spec_verify.GATE_RETRIES``).
GATE_RETRIES = ("wrapper", "none")
#: The retries per request of RPent's retry wrapper when ``RPENT_API_RETRIES`` is unset
#: (``rpent.planner.retry.retry_from_env``); a qg4 gate request through it retries at most
#: that often (it has no tools, so no empty-argument re-requests either).
API_RETRIES = 8
#: How many times a ``b4`` step asks GPT-6 before draft A runs.
SELECT_ATTEMPTS = 2
#: RPent's verify-turn defaults (``rpent.planner.spec_verify``); the launcher passes only k0,
#: which has no default (an ``s2`` arm sets ``window_k0``).
SPEC_SAMPLES = 4
SPEC_COORD_TOL_M = 0.02
SPEC_SAMPLE_TIMEOUT_S = 120.0
SPEC_K_MIN = 1
SPEC_K_MAX = 8
#: RPent's verify-turn choices without a default (final-test arm keys ``draft_time``, and
#: in ``s2`` ``aimd_scope`` and ``aimd_match``; the launcher passes each).
SPEC_DRAFT_TIMES = ("count", "exclude")
SPEC_AIMD_SCOPES = ("all", WINDOW, "no_giveup")
SPEC_AIMD_MATCHES = ("override", "draft")
#: RPent's ``choose_draft`` enum (final-test arm key ``choice_enum``, no default): ``present`` lists
#: the codes offered, and the tool comes only with drafts; ``fixed`` lists A-D in every senior request.
SPEC_CHOICE_ENUMS = ("present", "fixed")
#: Verdicts of a spec row; ``ERROR``: the senior call failed or the turn was cancelled.
SPEC_VERDICTS = ("ACCEPT", "PICK", "OVERRIDE", "NO_DRAFTS", "ERROR")
#: Tool errors a verify turn returns for ``choose_draft`` without an offered code
#: (``rpent.planner.spec_verify.MAX_CHOICE_ERRORS``): the senior is asked again in the turn.
SPEC_CHOICE_ERRORS = 1
#: State-changing RoboCasa tools (``robots/robocasa/tools.py`` primitives): a draft's step type.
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


def spec_config(
    mode: str,
    k0: int | None = None,
    *,
    draft_time: str | None = None,
    aimd_scope: str | None = None,
    aimd_match: str | None = None,
    choice_enum: str | None = None,
    gate_retry: str | None = None,
) -> dict[str, Any]:
    """The config row's ``spec`` entry of a launch in ``mode`` (RPent's ``SpecConfig.as_row``).

    ``draft_time`` (``s1``/``s2``), ``choice_enum`` (all but ``mv``; ``qg4``:
    ``fixed``) and ``gate_retry`` (``qg4`` only, which alone lists it), and in
    ``s2`` ``k0``, ``aimd_scope`` and ``aimd_match``, have no default. ``b4``,
    ``mv`` and ``qg4`` take no draft time: their samples are the steps and
    always count.
    """
    if mode not in SPEC_MODES:
        raise ValueError(f"spec mode must be one of {SPEC_MODES}, got {mode!r}")
    window = mode == "s2"
    if not window and (k0, aimd_scope, aimd_match) != (None, None, None):
        raise ValueError("spec k0, aimd_scope and aimd_match apply to mode s2 only")
    if window and k0 is None:
        raise ValueError("spec mode s2 needs k0, the window's first k (no default)")
    if mode in STEP_MODES:
        if draft_time is not None:
            raise ValueError(
                f"spec mode {mode} takes no draft_time (its samples always count)"
            )
        draft_time = "count"
    elif draft_time not in SPEC_DRAFT_TIMES:
        raise ValueError(
            f"spec draft_time must be one of {SPEC_DRAFT_TIMES} (no default), got {draft_time!r}"
        )
    if window and (
        aimd_scope not in SPEC_AIMD_SCOPES or aimd_match not in SPEC_AIMD_MATCHES
    ):
        raise ValueError(
            f"spec mode s2 needs aimd_scope in {SPEC_AIMD_SCOPES} and aimd_match in "
            f"{SPEC_AIMD_MATCHES} (no default), got {aimd_scope!r}, {aimd_match!r}"
        )
    if mode == "mv" and choice_enum is not None:
        raise ValueError("spec mode mv has no GPT-6: choice_enum does not apply")
    if mode != "mv" and choice_enum not in SPEC_CHOICE_ENUMS:
        raise ValueError(
            f"spec choice_enum must be one of {SPEC_CHOICE_ENUMS} (no default), got {choice_enum!r}"
        )
    if mode == QG4 and choice_enum != "fixed":
        raise ValueError(
            f"spec mode qg4 needs choice_enum 'fixed', got {choice_enum!r}"
        )
    if mode == QG4 and gate_retry not in GATE_RETRIES:
        raise ValueError(
            f"spec mode qg4 needs gate_retry in {GATE_RETRIES} (no default), got {gate_retry!r}"
        )
    if mode != QG4 and gate_retry is not None:
        raise ValueError(f"spec gate_retry applies to mode qg4 only, not {mode}")
    return {
        "mode": mode,
        "samples": SPEC_SAMPLES,
        "coord_tol_m": SPEC_COORD_TOL_M,
        "sample_timeout_s": SPEC_SAMPLE_TIMEOUT_S,
        "k0": k0,
        "k_min": SPEC_K_MIN if window else None,
        "k_max": SPEC_K_MAX if window else None,
        "draft_time": draft_time,
        "aimd_scope": aimd_scope,
        "aimd_match": aimd_match,
        "choice_enum": choice_enum,
        **({"gate_retry": gate_retry} if mode == QG4 else {}),
    }


def gate_template_sha256() -> str:
    """The ``gate_template_sha256`` a qg4 config row must record.

    As RPent's ``spec_steps.gate_template_sha256``: sha256 of the gate message's
    wording, formats and both cuts.
    """
    template = [
        GATE_HEADER,
        GATE_CANDIDATE,
        GATE_CALL,
        GATE_CALLS_JOIN,
        GATE_TEXT_CHARS,
        GATE_ARGS_CHARS,
    ]
    return hashlib.sha256(json.dumps(template).encode()).hexdigest()


def api_retries(env: Mapping[str, str]) -> int:
    """The retries per request of RPent's retry wrapper in an episode with ``env``.

    As ``rpent.planner.retry.retry_from_env``: ``RPENT_API_RETRIES``, else
    :data:`API_RETRIES`; at 0 or below there is no wrapper, so no retry.
    """
    return max(0, int(env.get("RPENT_API_RETRIES", str(API_RETRIES))))


def draft_kind(tools: Sequence[Any]) -> str:
    """A draft's step type from its calls' tools: ``act`` (any state-changing primitive),
    else ``finish``, else ``look``; ``none`` without a call."""
    if not tools:
        return "none"
    if any(tool in ACT_TOOLS for tool in tools):
        return "act"
    return "finish" if "finish" in tools else "look"


def _sequence(entry: Mapping[str, Any]) -> list[tuple[Any, Any]]:
    """A logged sample's, draft's or step's calls in order, as (tool, compact args) pairs."""
    return [(c.get("tool"), c.get("args")) for c in entry.get("sequence") or []]


def _choice_code(args: Any) -> Any:
    """The code of a logged ``choose_draft`` call (its compact JSON arguments), or None."""
    try:
        value = json.loads(args) if isinstance(args, str) else args
    except ValueError:
        return None
    return value.get("code") if isinstance(value, dict) else None


def _has_call(sample: Mapping[str, Any]) -> bool:
    """Whether a logged sample returned a tool call (a candidate for a draft)."""
    return not sample.get("error") and sample.get("tool") is not None


def draft_problems(
    where: str, row: Mapping[str, Any], samples: int, *, giveup: bool = False
) -> list[str]:
    """Where a row's samples, drafts, frequencies and codes disagree with each other.

    A give-up row has no samples and offers the worker's finish alone (A, 1/1).
    Any other row has one entry per sample sent (``i`` = 0, 1, ...; a turn cut
    off before its samples returned, verdict ERROR, may have none and then no
    drafts). A sample is its reply's calls in order (``sequence``; ``tool``,
    ``args`` and ``calls`` are its first call and their number). Every sample
    with a call carries the code of the draft that lists it, and every other
    sample none; each draft lists its samples in order, its frequency is their
    number, its calls are its first sample's, every member made the same tools
    in the same order, and the drafts are coded A, B, ... most frequent first
    (ties: the lower first sample), so the frequencies sum to the samples with
    a call.
    """
    entries = list(row.get("samples") or [])
    drafts = list(row.get("drafts") or [])
    if giveup:
        shape = [
            (d.get("code"), d.get("source"), d.get("freq"), d.get("samples"))
            for d in drafts
        ]
        if (
            entries
            or shape != [("A", "giveup", 1, [])]
            or _sequence(drafts[0]) != [("finish", drafts[0].get("args"))]
        ):
            return [
                f"{where}: a give-up row has no samples and the finish alone as A 1/1"
            ]
        return []
    if not entries:
        if row.get("verdict") == "ERROR" and not drafts:
            return []
        return [
            f"{where}: no samples, but {samples} were sent at every turn but a give-up"
        ]
    problems = []
    if [s.get("i") for s in entries] != list(range(samples)):
        problems.append(
            f"{where}: samples {[s.get('i') for s in entries]}, expected 0-{samples - 1}"
        )
    calls = {s.get("i"): s for s in entries if _has_call(s)}
    codes = [d.get("code") for d in drafts]
    if codes != list(string.ascii_uppercase[: len(drafts)]):
        problems.append(f"{where}: draft codes {codes}")
    members: dict[Any, list[int]] = {}
    for sample in entries:
        made = _sequence(sample)
        if not sample.get("error") and (
            len(made) != sample.get("calls")
            or (made[:1] or [(None, None)])[0]
            != (sample.get("tool"), sample.get("args"))
        ):
            problems.append(
                f"{where}: sample {sample.get('i')} logs {sample.get('calls')!r} calls from "
                f"{sample.get('tool')!r}, its sequence {made}"
            )
        code = sample.get("code")
        if (code is not None) != (sample.get("i") in calls) or (
            code is not None and code not in codes
        ):
            problems.append(
                f"{where}: sample {sample.get('i')} has code {code!r} (call: {sample.get('i') in calls})"
            )
        if code is not None:
            members.setdefault(code, []).append(sample.get("i"))
    order = []
    for draft in drafts:
        listed = list(draft.get("samples") or [])
        first = calls.get(listed[0]) if listed else None
        if (
            draft.get("source", "samples") != "samples"
            or not listed
            or listed != sorted(listed)
        ):
            problems.append(
                f"{where}: draft {draft.get('code')} lists samples {listed}"
            )
        elif listed != members.get(draft.get("code")) or draft.get("freq") != len(
            listed
        ):
            problems.append(
                f"{where}: draft {draft.get('code')} {draft.get('freq')}/{samples} lists "
                f"{listed}, its samples are {members.get(draft.get('code'))}"
            )
        elif (
            first is None
            or _sequence(draft) != _sequence(first)
            or (draft.get("tool"), draft.get("args"))
            != (_sequence(first) or [(None, None)])[0]
        ):
            problems.append(
                f"{where}: draft {draft.get('code')} is not its first sample's calls"
            )
        elif any(
            [t for t, _ in _sequence(calls.get(i) or {})]
            != [t for t, _ in _sequence(draft)]
            for i in listed
        ):
            problems.append(
                f"{where}: draft {draft.get('code')} groups samples with other calls: "
                f"{[[t for t, _ in _sequence(calls.get(i) or {})] for i in listed]}"
            )
        order.append((-len(listed), listed[0] if listed else -1))
    if order != sorted(order):
        problems.append(
            f"{where}: drafts not most frequent first {[d.get('freq') for d in drafts]}"
        )
    if sum(int(d.get("freq") or 0) for d in drafts) != len(calls):
        problems.append(
            f"{where}: draft frequencies sum to {sum(int(d.get('freq') or 0) for d in drafts)}, "
            f"{len(calls)} samples made a call"
        )
    if row.get("verdict") != "ERROR" and (row.get("verdict") == "NO_DRAFTS") != (
        not calls
    ):
        problems.append(
            f"{where}: verdict {row.get('verdict')} with {len(calls)} samples that made a call"
        )
    return problems


def step_problems(
    where: str,
    row: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    gate_max_retries: int = API_RETRIES,
) -> list[str]:
    """Where one sampled step's row disagrees with itself (``b4``, ``mv``, ``qg4``; :func:`check_steps`).

    Beyond :func:`draft_problems`: unanimity (one draft made by every sample);
    the code that ran (``b4``: GPT-6's, else draft A; ``mv``: draft A) and its
    first sample's reply, all its calls, as the step; without a draft the first
    sample that returned, or the worker's own request when none did. In ``b4``
    also GPT-6's answers: a first ``choose_draft`` without an offered code gets
    one tool error (``choice_errors``) and one more request, a second answer
    without an offered code, or a first one that is not ``choose_draft``, is a
    FALLBACK; then the chose-most-frequent and chose-A flags and the
    ``choose_draft`` codes of the arm's enum. In ``qg4`` the gate first
    (:func:`gate_problems`, its retries at most ``gate_max_retries``): its
    pick (GATE) runs that candidate's own sample and asks GPT-6 nothing; on
    every other path GPT-6's answers are ``b4``'s.
    """
    mode, samples = spec["mode"], int(spec["samples"])
    verdict = row.get("verdict")
    if verdict not in {"b4": B4_VERDICTS, QG4: QG4_VERDICTS}.get(mode, MV_VERDICTS):
        return [f"{where}: unknown verdict {verdict!r}"]
    problems = draft_problems(where, row, samples)
    if mode == QG4:
        problems += gate_problems(where, row, spec, max_retries=gate_max_retries)
    if verdict == "ERROR":
        return problems
    drafts = list(row.get("drafts") or [])
    codes = [d.get("code") for d in drafts]
    freq = {d.get("code"): d.get("freq") for d in drafts}
    entries = {s.get("i"): s for s in row.get("samples") or []}
    taken, code = row.get("taken") or {}, row.get("code")
    if row.get("unanimous") != (len(drafts) == 1 and drafts[0].get("freq") == samples):
        problems.append(
            f"{where}: unanimous={row.get('unanimous')!r} with drafts {[d.get('freq') for d in drafts]}"
        )
    if verdict == "NO_DRAFTS":
        returned = sorted(i for i, s in entries.items() if not s.get("error"))
        want = ("first_sample", returned[0]) if returned else ("worker_request", None)
        if (row.get("fallback"), taken.get("sample"), code) != (*want, None):
            problems.append(
                f"{where}: NO_DRAFTS took {row.get('fallback')!r} sample {taken.get('sample')!r}, "
                f"expected {want}"
            )
    elif verdict == "GATE":
        pass  # the gate's pick: gate_problems
    elif (
        not drafts
        or code != (code if verdict == "SELECT" else codes[0])
        or code not in codes
    ):
        problems.append(f"{where}: {verdict} of code {code!r} with drafts {codes}")
    else:
        first = (
            next(d for d in drafts if d.get("code") == code).get("samples") or [None]
        )[0]
        # the step is that sample's reply: every call of the draft, in order
        if (taken.get("sample"), taken.get("tool"), _sequence(taken)) != (
            first,
            (entries.get(first) or {}).get("tool"),
            _sequence(entries.get(first) or {}),
        ):
            problems.append(
                f"{where}: ran sample {taken.get('sample')!r} with {_sequence(taken)}, "
                f"draft {code}'s first is {first}"
            )
        if row.get("fallback") != ("most_frequent" if verdict == "FALLBACK" else None):
            problems.append(f"{where}: {verdict} with fallback {row.get('fallback')!r}")
    if mode not in SELECT_MODES:
        return problems
    attempts = list(row.get("attempts") or [])
    tried = [(a.get("code"), bool(a.get("problem"))) for a in attempts]
    errors = list(row.get("choice_errors") or [])
    # one answer per request: the first, then one after each tool error (at most
    # SPEC_CHOICE_ERRORS); FALLBACK when no answer chose an offered code
    want = {
        "SELECT": [(None, True)] * len(errors) + [(code, False)],
        "FALLBACK": [(None, True)] * (len(errors) + 1),
        "NO_DRAFTS": [],
        "GATE": [],  # qg4: no GPT-6 request on a gate pick
    }[verdict]
    if tried != want or len(errors) > SPEC_CHOICE_ERRORS or (errors and not attempts):
        problems.append(
            f"{where}: {verdict} after GPT-6 answers {tried} with {len(errors)} tool errors"
        )
    # a tool error answers a first choose_draft call without an offered code, and only it
    for n, (entry, asked) in enumerate(zip(errors, attempts), 1):
        called = list(asked.get("tools") or [])
        if (
            called[:1] != ["choose_draft"]
            or entry.get("tool") != "choose_draft"
            or _choice_code(entry.get("args")) in codes
            or len(entry.get("dropped") or []) != len(called) - 1
        ):
            problems.append(
                f"{where}: tool error {n} for {entry.get('args')!r} (drafts {codes}), "
                f"GPT-6 calls {called}"
            )
    if (
        verdict == "FALLBACK"
        and attempts
        and len(errors) < SPEC_CHOICE_ERRORS
        and (attempts[-1].get("tools") or [])[:1] == ["choose_draft"]
    ):
        problems.append(
            f"{where}: FALLBACK after a choose_draft without an offered code that got "
            f"{len(errors)} of {SPEC_CHOICE_ERRORS} tool errors"
        )
    flags = (row.get("chose_most_frequent"), row.get("chose_vote"))
    if verdict == "SELECT" and code in freq:
        if flags != (freq[code] == max(freq.values()), code == codes[0]):
            problems.append(
                f"{where}: chose_most_frequent/chose_vote {flags} for {code} of {freq}"
            )
    elif flags != (None, None):
        problems.append(
            f"{where}: chose_most_frequent/chose_vote {flags} without GPT-6's choice"
        )
    enum = (
        list(string.ascii_uppercase[:samples])
        if spec.get("choice_enum") == "fixed"
        else codes
    )
    # GPT-6 was asked at every step with drafts (b4), or when the gate picked none (qg4)
    asked = bool(drafts) and verdict != "GATE"
    if row.get("choice_codes") != (enum if asked else None):
        problems.append(
            f"{where}: choose_draft offered {row.get('choice_codes')!r}, the arm's "
            f"{spec.get('choice_enum')!r} enum gives {enum if asked else None!r}"
        )
    return problems


def gate_cuts(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The cuts RPent's gate message makes for candidates 1..k, given their logged samples.

    As ``rpent.planner.spec_steps.gate_message``: a candidate's stripped text
    longer than :data:`GATE_TEXT_CHARS`, and each call whose compact arguments
    are longer than :data:`GATE_ARGS_CHARS` (``call``: its index), with the full
    length.
    """
    cuts: list[dict[str, Any]] = []
    for n, entry in enumerate(entries, 1):
        text = str(entry.get("text") or "").strip()
        if len(text) > GATE_TEXT_CHARS:
            cuts.append(
                {"candidate": n, "field": "text", "call": None, "chars": len(text)}
            )
        for j, call in enumerate(entry.get("sequence") or []):
            args = str((call.get("args") if isinstance(call, Mapping) else None) or "")
            if len(args) > GATE_ARGS_CHARS:
                cuts.append(
                    {"candidate": n, "field": "args", "call": j, "chars": len(args)}
                )
    return cuts


def gate_problems(
    where: str,
    row: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    max_retries: int = API_RETRIES,
) -> list[str]:
    """Where a ``qg4`` step row's candidates, gate and path disagree (:func:`step_problems`).

    The candidates are the samples with a call, in sample order. Without one
    the path is ``no_candidates``, with no gate and no GPT-6 (NO_DRAFTS).
    Otherwise the gate lists its message's cuts (:func:`gate_cuts` of the
    candidates' samples) and its retries (at most ``max_retries``, the retry
    wrapper's, with ``gate_retry`` ``wrapper``; none with ``none``),
    and it answered (tokens, its reply cut at :data:`GATE_REPLY_CHARS`) or
    failed (an error, no selection: ``gate_error``), and its selection gives
    the path: 1..k ``gate_pick``, 0 ``gate_zero``,
    none ``gate_unparsable``, any other ``gate_out_of_range``. An integer
    selection the gate answered was read ``strict`` or ``rescued``
    (``parse``, :data:`GATE_PARSES`; a rescued one has no reason); without a
    selection, or after a failure, ``parse`` is None (the key is always
    there). A pick is
    verdict GATE: the picked candidate's own sample ran, all its calls, under
    its draft's code; every other path is GPT-6's (SELECT or FALLBACK,
    :func:`step_problems`). ``ran_vote`` says whether the code that ran is
    draft A's. A failed step (ERROR) is held only to what it logged.
    """
    problems: list[str] = []
    verdict, path, gate = row.get("verdict"), row.get("path"), row.get("gate")
    entries = list(row.get("samples") or [])
    made = [s.get("i") for s in entries if _has_call(s)]
    candidates = row.get("candidates")
    if path not in (*QG4_PATHS, *((None,) if verdict == "ERROR" else ())):
        return [f"{where}: path {path!r}"]
    if candidates != made and (verdict != "ERROR" or candidates is not None):
        problems.append(
            f"{where}: candidates {candidates!r}, the samples with a call are {made}"
        )
    if verdict == "ERROR" or path is None:
        return problems
    if not made or path == NO_CANDIDATES:
        if (path, gate, verdict, row.get("ran_vote")) != (
            NO_CANDIDATES,
            None,
            "NO_DRAFTS",
            None,
        ) or made:
            problems.append(
                f"{where}: path {path} with {len(made)} candidates, gate {gate!r}, "
                f"verdict {verdict}"
            )
        return problems
    if not isinstance(gate, Mapping):
        return [
            *problems,
            f"{where}: {len(made)} candidates on path {path} without a gate",
        ]
    by_index = {s.get("i"): s for s in entries}
    cuts = gate_cuts([by_index[i] for i in made])
    if gate.get("truncated") != cuts:
        problems.append(
            f"{where}: the gate message's cuts {gate.get('truncated')!r}, its candidates' "
            f"samples give {cuts!r}"
        )
    retries = gate.get("retries")
    # the wrapper retries the gate's one request at most max_retries times; "none" never
    most = max_retries if spec.get("gate_retry") == "wrapper" else 0
    if (
        not isinstance(retries, int)
        or isinstance(retries, bool)
        or not 0 <= retries <= most
    ):
        problems.append(
            f"{where}: the gate retried {retries!r} times with gate_retry "
            f"{spec.get('gate_retry')!r} (at most {most})"
        )
    selection, error, reply = (
        gate.get("selection"),
        gate.get("error"),
        gate.get("reply"),
    )
    if error:
        want = GATE_ERROR if selection is None else None
    elif not isinstance(selection, int) or isinstance(selection, bool):
        want = GATE_UNPARSABLE if selection is None else None
    elif selection == 0:
        want = GATE_ZERO
    else:
        want = GATE_PICK if 1 <= selection <= len(made) else GATE_OUT_OF_RANGE
    if path != want:
        problems.append(
            f"{where}: path {path} with the gate's selection {selection!r} of "
            f"{len(made)} candidates (error {error!r})"
        )
    # read strictly or rescued exactly when the gate answered with an integer selection; the key
    # is always there, and a rescued selection comes without a reason
    integer = isinstance(selection, int) and not isinstance(selection, bool)
    parse = gate.get("parse", "<missing>")
    if parse not in (GATE_PARSES if integer and not error else (None,)):
        problems.append(
            f"{where}: the gate's parse route {parse!r} with its selection "
            f"{selection!r} (error {error!r})"
        )
    elif parse == "rescued" and gate.get("reason") is not None:
        problems.append(
            f"{where}: a rescued selection with the reason {gate.get('reason')!r}"
        )
    if not error and (
        gate.get("input_tokens") is None
        or not isinstance(reply, str)
        or len(reply) > GATE_REPLY_CHARS
    ):
        problems.append(
            f"{where}: the gate answered without tokens or a reply cut at {GATE_REPLY_CHARS}"
        )
    if (verdict == "GATE") != (path == GATE_PICK) or (
        path != GATE_PICK and verdict not in ("SELECT", "FALLBACK")
    ):
        problems.append(f"{where}: verdict {verdict} on path {path}")
    elif verdict == "GATE" and want == GATE_PICK:
        # the executed reply is the picked candidate's own sample, every call of it
        picked = next(s for s in entries if s.get("i") == made[selection - 1])
        taken = row.get("taken") or {}
        if (taken.get("sample"), taken.get("tool"), _sequence(taken)) != (
            picked.get("i"),
            picked.get("tool"),
            _sequence(picked),
        ) or (row.get("code"), row.get("fallback")) != (picked.get("code"), None):
            problems.append(
                f"{where}: the gate picked candidate {selection} (sample {picked.get('i')}, "
                f"draft {picked.get('code')}), but sample {taken.get('sample')!r} ran with "
                f"{_sequence(taken)} as {row.get('code')!r}"
            )
    drafts = list(row.get("drafts") or [])
    if row.get("ran_vote") != (
        bool(drafts) and row.get("code") == drafts[0].get("code")
    ):
        problems.append(
            f"{where}: ran_vote {row.get('ran_vote')!r} with code {row.get('code')!r}"
        )
    return problems


def _count(value: Any) -> float:
    """A logged count or duration; 0 for anything that is not a number (a malformed row)."""
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    return value if numeric else 0


def steps_summary(rows: Sequence[Mapping[str, Any]], mode: str) -> dict[str, Any]:
    """One sampled-steps episode for the score: verdicts, unanimity, GPT-6's choices, samples, time.

    ``fallbacks`` counts the steps by the row's ``fallback``: ``most_frequent``
    (``b4``: GPT-6 chose no offered code, draft A ran), ``first_sample`` and
    ``worker_request`` (no draft). ``b4`` and ``qg4`` also count GPT-6's tool
    errors (``choice_errors``) and the selections made after one. ``qg4`` also
    counts the steps by path (``by_path``), the gate's requests, failures,
    tokens, latency, message cuts (``gate_cuts``), retries and their backoff,
    GPT-6's requests on ``gate_error`` steps (``gate_error_gpt6_requests``), and
    the steps whose sample is draft A's (``ran_vote``).
    """
    kinds = ("most_frequent",) * (mode in SELECT_MODES) + (
        "first_sample",
        "worker_request",
    )
    verdicts = {"b4": B4_VERDICTS, QG4: QG4_VERDICTS}.get(mode, MV_VERDICTS)
    out: dict[str, Any] = {
        "mode": mode,
        "steps": len(rows),
        "by_verdict": dict.fromkeys(verdicts, 0),
        "fallbacks": dict.fromkeys(kinds, 0),
        "unanimous": 0,
        "samples": 0,
        "samples_failed": 0,
        "samples_without_call": 0,
        "sample_input_tokens": 0,
        "sample_output_tokens": 0,
        "samples_latency_s": 0.0,
    }
    if mode in SELECT_MODES:
        out.update(
            gpt6_requests=0,
            choice_errors=0,
            selected_after_error=0,
            chose_most_frequent=0,
            chose_vote=0,
            unanimous_selections=0,
            gpt6_output_tokens=0,
            gpt6_latency_s=0.0,
        )
    if mode == QG4:
        out.update(
            by_path=dict.fromkeys(QG4_PATHS, 0),
            gpt6_steps=0,
            gate_requests=0,
            gate_errors=0,
            gate_input_tokens=0,
            gate_output_tokens=0,
            gate_latency_s=0.0,
            gate_cuts=0,
            gate_retries=0,
            gate_retry_wait_s=0.0,
            gate_error_gpt6_requests=0,
            ran_vote=0,
        )
    for row in rows:
        verdict = (
            row.get("verdict") if row.get("verdict") in out["by_verdict"] else "ERROR"
        )
        out["by_verdict"][verdict] += 1
        if row.get("fallback") in out["fallbacks"]:
            out["fallbacks"][row["fallback"]] += 1
        out["unanimous"] += bool(row.get("unanimous"))
        for sample in row.get("samples") or []:
            out["samples"] += 1
            out["samples_failed"] += bool(sample.get("error"))
            out["samples_without_call"] += (
                not sample.get("error") and sample.get("tool") is None
            )
            out["sample_input_tokens"] += int(sample.get("input_tokens") or 0)
            out["sample_output_tokens"] += int(sample.get("output_tokens") or 0)
        out["samples_latency_s"] += float(row.get("drafts_latency_s") or 0.0)
        if mode == QG4:
            gate = row.get("gate") if isinstance(row.get("gate"), Mapping) else None
            if row.get("path") in out["by_path"]:
                out["by_path"][row["path"]] += 1
            out["gpt6_steps"] += bool(row.get("attempts"))
            out["gate_requests"] += gate is not None
            out["gate_errors"] += bool(gate and gate.get("error"))
            out["gate_input_tokens"] += int((gate or {}).get("input_tokens") or 0)
            out["gate_output_tokens"] += int((gate or {}).get("output_tokens") or 0)
            out["gate_latency_s"] += float((gate or {}).get("latency_s") or 0.0)
            cuts, retries, wait_s = (
                (gate or {}).get(k) for k in ("truncated", "retries", "retry_wait_s")
            )
            out["gate_cuts"] += len(cuts) if isinstance(cuts, list) else 0
            out["gate_retries"] += _count(retries)
            out["gate_retry_wait_s"] += _count(wait_s)
            if row.get("path") == GATE_ERROR:
                out["gate_error_gpt6_requests"] += len(row.get("attempts") or [])
            out["ran_vote"] += row.get("ran_vote") is True
        if mode in SELECT_MODES:
            attempts = row.get("attempts") or []
            out["gpt6_requests"] += len(attempts)
            errors = len(row.get("choice_errors") or [])
            out["choice_errors"] += errors
            out["selected_after_error"] += bool(errors) and verdict == "SELECT"
            out["chose_most_frequent"] += row.get("chose_most_frequent") is True
            out["chose_vote"] += row.get("chose_vote") is True
            out["unanimous_selections"] += (
                bool(row.get("unanimous")) and verdict == "SELECT"
            )
            out["gpt6_output_tokens"] += sum(
                int(a.get("output_tokens") or 0) for a in attempts
            )
            out["gpt6_latency_s"] += sum(
                float(a.get("latency_s") or 0.0) for a in attempts
            )
    for key in (
        "samples_latency_s",
        "gpt6_latency_s",
        "gate_latency_s",
        "gate_retry_wait_s",
    ):
        if key in out:
            out[key] = round(out[key], 3)
    return out


# The verbatim copy ends here.


# ---------------------------------------------------------------------------
# COPE's log layout (new; not in qg4)
# ---------------------------------------------------------------------------

#: The step rows' key (``rpent.planner.cope.STEP_KEY``) and the reasons of the per-call rows.
STEP_KEY = "cope_step"
SAMPLE = "cope_sample"
GATE = "cope_gate"
#: The draft-batch rows' key and the config row's rule name under the Qwen API-wait rule
#: (``rpent.planner.cope.BATCH_KEY``, ``BATCH_RULE``).
BATCH_KEY = "cope_batch"
BATCH_RULE = "max_F"
#: The gate retry setting of COPE arms (qg4's Run B choice, QG4_SPEC Amendments 2.5).
DEFAULT_GATE_RETRY = "wrapper"


def expected_config(
    *,
    worker: str,
    senior: str,
    task: str,
    senior_effort: str,
    senior_max_images: int | None,
    gate_retry: str,
) -> dict[str, Any]:
    """The config row a COPE launch must write (``rpent.planner.cope.CopeModel``)."""
    return {
        "baseline": "cope",
        "worker": worker,
        "senior": senior,
        "task": task,
        "senior_effort": senior_effort,
        "senior_max_images": senior_max_images,
        "spec": spec_config(QG4, choice_enum="fixed", gate_retry=gate_retry),
        "gate_template_sha256": gate_template_sha256(),
    }


def qwen_wait_rule(env: Mapping[str, str]) -> tuple[float, float, float, float] | None:
    """The Qwen API-wait rule's F coefficients (a, b, c, d) in an episode with ``env``, or None when off.

    As ``rpent.planner.timing``: on with ``RPENT_QWEN_WAIT=1``, F from ``RPENT_QWEN_WAIT_F``.
    """
    if str(env.get("RPENT_QWEN_WAIT", "")) != "1":
        return None
    coef = tuple(float(x) for x in str(env.get("RPENT_QWEN_WAIT_F", "")).split(","))
    if len(coef) != 4 or any(not x >= 0.0 for x in coef):
        raise ValueError(
            f"RPENT_QWEN_WAIT_F {env.get('RPENT_QWEN_WAIT_F')!r} is not four nonnegative numbers"
        )
    return coef  # type: ignore[return-value]


def f_s(
    coef: Sequence[float], input_tokens: Any, cached_tokens: Any, output_tokens: Any
) -> float:
    """The rule's no-wait inference time F of one request (``rpent.planner.timing._QwenWait.f_s``)."""
    a, b, c, d = coef
    cached = max(0, int(cached_tokens or 0))
    uncached = max(0, int(input_tokens or 0) - cached)
    return (
        a
        + b * uncached / 1000.0
        + c * cached / 1000.0
        + d * max(0, int(output_tokens or 0)) / 100.0
    )


def _batch_problems(
    n: int,
    batches: Sequence[Mapping[str, Any]],
    samples: Sequence[Mapping[str, Any]],
    coef: Sequence[float] | None,
) -> list[str]:
    """A step's draft-batch row against its sample rows: one row exactly when the rule is on and the step
    sampled, its wall time the batch's, every returned draft's F from its tokens, and the exclusion
    ``max(0, wall - max_i F_i)`` (none returned: the whole wall)."""
    if coef is None:
        return (
            [
                f"request {n}: {len(batches)} draft-batch rows although the Qwen API-wait rule is off"
            ]
            if batches
            else []
        )
    if not samples:
        return (
            [f"request {n}: a draft-batch row without sample rows"] if batches else []
        )
    if len(batches) != 1:
        return [
            f"request {n}: {len(batches)} draft-batch rows for one batch of samples"
        ]
    row, problems = batches[0], []
    walls = {r.get("batch_latency_s") for r in samples}
    returned = sorted(
        (r for r in samples if "error" not in r), key=lambda r: r.get("sample")
    )
    fs = [
        [
            r.get("sample"),
            f_s(
                coef,
                r.get("input_tokens"),
                r.get("cached_input_tokens"),
                r.get("output_tokens"),
            ),
        ]
        for r in returned
    ]
    max_f = max((f for _, f in fs), default=0.0)
    wall = row.get("wall_s")
    if (
        len(walls) != 1
        or not isinstance(wall, (int, float))
        or abs(float(wall) - float(next(iter(walls)) or 0)) > 1e-6
    ):
        problems.append(
            f"request {n}: the draft batch's wall {wall!r}, the samples' batch latency {sorted(walls, key=str)}"
        )
    if (row.get("drafts"), row.get("returned")) != (len(samples), len(returned)):
        problems.append(
            f"request {n}: the draft batch counts {row.get('drafts')!r} drafts, {row.get('returned')!r} "
            f"returned; the samples {len(samples)}, {len(returned)}"
        )
    logged = row.get("F_s") or []
    if [x[0] for x in logged] != [i for i, _ in fs] or any(
        abs(float(x[1]) - f) > 1e-4 for x, (_, f) in zip(logged, fs)
    ):
        problems.append(
            f"request {n}: the draft batch's F {logged!r}, from the samples' tokens {[[i, round(f, 4)] for i, f in fs]}"
        )
    if abs(float(row.get("max_F_s") or 0.0) - max_f) > 1e-4:
        problems.append(
            f"request {n}: the draft batch's max F {row.get('max_F_s')!r}, replayed {round(max_f, 4)}"
        )
    want = max(0.0, float(wall or 0.0) - max_f)
    if (
        not isinstance(row.get("excluded_s"), (int, float))
        or abs(float(row["excluded_s"]) - want) > 0.0015
    ):
        problems.append(
            f"request {n}: the draft batch excluded {row.get('excluded_s')!r} s, replayed {round(want, 3)} s "
            "(max(0, wall - max F))"
        )
    return problems


def read_rows(path: Path) -> tuple[list[dict[str, Any]], int]:
    """(rows, unparsable lines) of a JSON-lines file; no file -> ([], 0)."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return [], 0
    rows, bad = [], 0
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return rows, bad


def _call_problems(
    n: int,
    row: Mapping[str, Any],
    samples: Sequence[Mapping[str, Any]],
    gates: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Where step ``n``'s sample and gate rows disagree with its step row."""
    problems: list[str] = []
    entries = {s.get("i"): s for s in row.get("samples") or []}
    error_step = row.get("verdict") == "ERROR"
    got = [s.get("sample") for s in samples]
    if got != sorted(entries) and not (error_step and set(got) <= set(entries)):
        problems.append(
            f"step {n}: sample rows {got}, the step row lists {sorted(entries)}"
        )
    for call in samples:
        entry = entries.get(call.get("sample")) or {}
        if bool(call.get("error")) != bool(entry.get("error")) or call.get(
            "latency_s"
        ) != entry.get("latency_s"):
            problems.append(
                f"step {n}: sample row {call.get('sample')} disagrees with its entry"
            )
        elif not call.get("error") and [
            call.get(k) for k in ("input_tokens", "output_tokens")
        ] != [entry.get(k) for k in ("input_tokens", "output_tokens")]:
            problems.append(
                f"step {n}: sample row {call.get('sample')} tokens disagree with its entry"
            )
        if call.get("parallel") != len(entries) and not error_step:
            problems.append(
                f"step {n}: sample row {call.get('sample')} parallel {call.get('parallel')!r}"
            )
    gate = row.get("gate") if isinstance(row.get("gate"), Mapping) else None
    if len(gates) != (gate is not None):
        problems.append(
            f"step {n}: {len(gates)} gate rows, the step row has {'a' if gate else 'no'} gate"
        )
    elif gate is not None:
        call = gates[0]
        if call.get("cancelled"):
            if not error_step:
                problems.append(
                    f"step {n}: a cancelled gate row in a {row.get('verdict')} step"
                )
        elif bool(call.get("error")) != bool(gate.get("error")) or (
            not call.get("error")
            and [call.get(k) for k in ("input_tokens", "output_tokens")]
            != [gate.get(k) for k in ("input_tokens", "output_tokens")]
        ):
            problems.append(
                f"step {n}: the gate row disagrees with the step row's gate"
            )
        if call.get("retries") != gate.get("retries"):
            problems.append(
                f"step {n}: the gate row's retries {call.get('retries')!r}, the gate's {gate.get('retries')!r}"
            )
    return problems


def check(
    path: Path,
    want: Mapping[str, Any],
    *,
    require_config_row: bool = True,
    result_valid: bool = True,
    gate_max_retries: int = API_RETRIES,
    qwen_wait: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Check a COPE launch's ``escalation.jsonl`` (see the module docstring).

    ``qwen_wait`` is the Qwen API-wait rule's F (:func:`qwen_wait_rule`; None when the
    rule is off): with it, every step that sampled has one draft-batch row that
    :func:`_batch_problems` replays; without it, none may exist. Returns ``{"ok",
    "problems", "evidence", "counts"}``; ``counts["baseline"]`` is qg4's step summary
    (:func:`steps_summary`) with the method's name, plus the batch exclusion's total.
    """
    spec = want["spec"]
    problems: list[str] = []
    counts: dict[str, Any] = {
        "requests": 0,
        "worker_calls": 0,
        "worker_errors": 0,
        "senior_calls": 0,
        "senior_errors": 0,
        "senior_by_reason": {SELECT: 0},
        "errors_trigger": 0,
        "vetoes": 0,
        "after_guidance_calls": 0,
        "gate_calls": 0,
        "gate_errors": 0,
        "baseline": {"name": "cope"},
    }
    evidence: dict[str, Any] = {"log": path.is_file(), "config_row": None}
    if not path.is_file():
        if result_valid:
            problems.append(
                "no escalation.jsonl although the episode has a valid result"
            )
        return {
            "ok": not problems,
            "problems": problems,
            "evidence": evidence,
            "counts": counts,
        }
    rows, bad = read_rows(path)
    if bad:
        evidence["unparsable_lines"] = bad
    configs = [r["config"] for r in rows if isinstance(r.get("config"), dict)]
    for config in configs:
        problems.extend(
            f"config row {key}={config.get(key)!r}, expected {value!r}"
            for key, value in want.items()
            if config.get(key) != value
        )
    if len(configs) > 1:
        problems.append(f"{len(configs)} config rows (one wrapper per episode)")
    evidence["config_row"] = configs[0] if configs else None
    if not configs and require_config_row:
        problems.append("escalation.jsonl has no config row")
    steps: dict[Any, list[Mapping[str, Any]]] = {}
    calls: dict[tuple[Any, str], list[Mapping[str, Any]]] = {}
    batches: dict[Any, list[Mapping[str, Any]]] = {}
    for row in rows:
        if "config" in row:
            continue
        if BATCH_KEY in row:
            batches.setdefault(row.get(BATCH_KEY), []).append(row)
            continue
        if STEP_KEY in row:
            if isinstance(row.get("spec"), dict):
                steps.setdefault(row.get(STEP_KEY), []).append(row["spec"])
            else:
                problems.append(f"step row {row.get(STEP_KEY)!r} without its spec row")
            continue
        role, reason = row.get("role"), row.get("reason")
        kind = {
            ("worker", SAMPLE): "sample",
            ("gate", GATE): "gate",
            ("senior", SELECT): "senior",
            ("worker", FALLBACK): "worker",
        }.get((role, reason))
        if kind is None or "request" not in row:
            problems.append(
                f"a COPE log has no {role or list(row)[:2]} row ({reason!r}, request {row.get('request')})"
            )
            continue
        calls.setdefault((row.get("request"), kind), []).append(row)
        failed = "error" in row or bool(row.get("cancelled"))
        if kind in ("sample", "worker"):
            counts["worker_errors" if failed else "worker_calls"] += 1
        elif kind == "gate":
            counts["gate_errors" if failed else "gate_calls"] += 1
        else:
            counts["senior_errors" if failed else "senior_calls"] += 1
            if not failed:
                counts["senior_by_reason"][SELECT] += 1
    numbers = sorted(n for n in steps if isinstance(n, int) and not isinstance(n, bool))
    if len(numbers) != len(steps) or numbers != list(range(1, len(numbers) + 1)):
        problems.append(
            f"step rows at requests {sorted(steps, key=str)[:12]}, expected 1..{len(steps)}"
        )
    if stray := sorted({n for n, _ in calls} - set(steps), key=str):
        problems.append(f"requests {stray[:10]} without a step row")
    if stray := sorted(set(batches) - set(steps), key=str):
        problems.append(f"draft-batch rows at requests {stray[:10]} without a step row")
    for n in numbers:
        if len(steps[n]) != 1:
            problems.append(f"request {n}: {len(steps[n])} step rows, expected 1")
            continue
        row = steps[n][0]
        problems.extend(
            step_problems(f"spec row {n}", row, spec, gate_max_retries=gate_max_retries)
        )
        problems.extend(
            _call_problems(
                n, row, calls.get((n, "sample"), []), calls.get((n, "gate"), [])
            )
        )
        problems.extend(
            _batch_problems(
                n, batches.get(n, []), calls.get((n, "sample"), []), qwen_wait
            )
        )
        seniors, workers = calls.get((n, "senior"), []), calls.get((n, "worker"), [])
        attempts = [a.get("tools") for a in row.get("attempts") or []]
        own = row.get("fallback") == "worker_request"
        if row.get("verdict") == "ERROR":
            if n != numbers[-1]:
                problems.append(f"spec row {n}: a failed step before the last")
            sent_ok = [
                r.get("tools")
                for r in seniors
                if "error" not in r and not r.get("cancelled")
            ] == attempts and len(workers) <= 1
        else:
            sent_ok = (
                [r.get("tools") for r in seniors] == attempts
                and len(workers) == own
                and not any(
                    "error" in r or r.get("cancelled") for r in seniors + workers
                )
            )
        if not sent_ok:
            problems.append(
                f"request {n}: GPT-6 rows {[r.get('tools') for r in seniors]} and {len(workers)} worker "
                f"rows for a {row.get('verdict')} step with attempts {attempts}"
            )
        # the request after a tool error is the step's attempt 2, as in a verify turn
        numbered = [r.get("attempt") for r in seniors]
        if numbered != [None, *range(2, len(seniors) + 1)][: len(seniors)]:
            problems.append(f"request {n}: GPT-6 rows numbered {numbered}")
    counts["requests"] = len(numbers)
    counts["baseline"].update(
        steps_summary([steps[n][0] for n in numbers if len(steps[n]) == 1], QG4)
    )
    if (
        qwen_wait is not None
    ):  # only with the rule on, so the counts are otherwise unchanged
        counts["baseline"]["qwen_batches"] = sum(len(v) for v in batches.values())
        counts["baseline"]["qwen_batch_excluded_s"] = round(
            sum(float(r.get("excluded_s") or 0.0) for v in batches.values() for r in v),
            3,
        )
    evidence["step_rows"] = len(numbers)
    return {
        "ok": not problems,
        "problems": problems,
        "evidence": evidence,
        "counts": counts,
    }
