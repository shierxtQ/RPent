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

"""One hybrid RC-ECC episode: Qwen worker plus GPT-6 senior (stages 2, 3 and the test).

- the call rules (GPT-6 plan turn, check-in every K requests, N consecutive tool
  errors) and the ECC rule's six-rung ladder;
- the environment ``hybrid_cell.sh`` needs (it sources the credentials file itself);
- the escalation evidence check: a finished episode's ``escalation.jsonl`` must
  show the plan on or off, K, N and the cloud corrections it was launched with;
- the per-episode record: outcome, GPT-6 calls by reason, how often the errors
  trigger fired, Qwen and GPT-6 tokens and list-price cost.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.ecc_robocasa import common as C

SPLIT = "target"
#: The senior's routing reasons (``rpent/planner/escalation.py``); ``control`` needs takeover.
SENIOR_REASONS = ("plan", "stall", "errors", "checkin", "giveup")
#: The senior's reason of a timed replanning turn (``RPENT_ESCALATION_TIME_REPLAN_S``).
TIME_REPLAN = "time_replan"
#: Its clock with the Qwen API-wait rule on (``rpent/planner/escalation.py`` TIME_REPLAN_CLOCK).
TIME_REPLAN_CLOCK = "active_new"
#: The stall trigger's lengths (``rpent/planner/escalation.py`` STALL_WINDOW, STALL_SPAN_M).
STALL_WINDOW, STALL_SPAN_M = 4, 0.01
#: The senior's reason in a VLA takeover (``RPENT_ESCALATION_VLA_TAKEOVER=1``).
VLA_TAKEOVER = "vla_takeover"
#: The senior's reason in a takeover of the random trigger (its timing control).
RANDOM_TAKEOVER = "random_takeover"
#: The takeover triggers and their routing reasons.
TAKEOVER_TRIGGERS = {"vla_fail": VLA_TAKEOVER, "random": RANDOM_TAKEOVER}
#: The escalation log's VLA-takeover rows: a takeover's start, its end, a finish in it.
VLA_ROWS = ("vla_takeover", "vla_takeover_end", "vla_takeover_finish")
#: How a VLA takeover ends (``vla_takeover_end.why``).
VLA_END_REASONS = ("progress", "tmax")
#: The plan turn comes at this request at the latest (``PLAN_FALLBACK_REQUEST``).
PLAN_FALLBACK_REQUEST = 6
#: The Target50 protocol's planner time per episode (the ported cell launcher).
TARGET50_TIMEOUT_S = {"atomic": 1800, "composite_seen": 3600, "composite_unseen": 3600}


@dataclass(frozen=True)
class Rule:
    """When the worker calls GPT-6: plan turn on/off, check-in every K, N errors in a row."""

    plan: bool
    checkin: int
    errors: int

    def __post_init__(self) -> None:
        if not isinstance(self.plan, bool):
            raise ValueError(f"plan must be true/false, got {self.plan!r}")
        for name in ("checkin", "errors"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

    def config_name(self, rung: int) -> str:
        """The rung label of ``scripts/ecc/run_ecc_stage2.py`` (``config_name``), e.g. ``c2_gptplan_K12_N4``."""
        return f"c{rung}_{'gptplan' if self.plan else 'qwenplan'}_K{self.checkin}_N{self.errors}"

    def as_json(self) -> dict[str, Any]:
        """The rule as ``scripts/ecc/run_ecc_stage2.py``'s rule files store it."""
        return {
            "gpt_plan": self.plan,
            "checkin_K": self.checkin,
            "errors_N": self.errors,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> Rule:
        return cls(
            plan=value["gpt_plan"], checkin=value["checkin_K"], errors=value["errors_N"]
        )


#: The ECC rule's stage-2 ladder (``CONFIGS`` in ``scripts/ecc/run_ecc_stage2.py``), weakest first.
LEADER_LADDER = (
    Rule(False, 12, 4),
    Rule(True, 12, 4),
    Rule(False, 6, 4),
    Rule(True, 6, 4),
    Rule(True, 6, 3),
    Rule(True, 6, 2),
)


def parse_ladder(value: Sequence[Any] | None) -> tuple[Rule, ...]:
    """Rungs from the config: ``[{plan = "gpt"|"qwen", checkin = K, errors = N}, ...]``."""
    if not value:
        return LEADER_LADDER
    rungs = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"ladder rung must be a table, got {item!r}")
        plan = item.get("plan")
        if plan in ("gpt", "gpt-6", "GPT-6"):
            plan = True
        elif plan in ("qwen", "Qwen"):
            plan = False
        rungs.append(
            Rule(plan=plan, checkin=item.get("checkin"), errors=item.get("errors"))
        )
    if len(set(rungs)) != len(rungs):
        raise ValueError("ladder rungs repeat a configuration")
    return tuple(rungs)


def model_name(model_id: str) -> str:
    """``openai-chat:qwen3.6-27b`` -> ``qwen3.6-27b`` (the name escalation.jsonl logs)."""
    return model_id.split(":", 1)[1] if ":" in model_id else model_id


# ---------------------------------------------------------------------------
# the launcher's environment
# ---------------------------------------------------------------------------


def hybrid_env(
    cfg: Mapping[str, Any],
    *,
    split: str,
    try_n: int,
    endpoint: C.Endpoint,
    rule: Rule,
    timeout_s: int,
    corrections: Path | None = None,
    corrections_sha256: str = "",
    stop_verdict: int = 0,
    takeover: int = 0,
    max_takeovers: int = 4,
    worker_corrections: bool = False,
    adaptive_think: bool = False,
    parent: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Everything ``hybrid_cell.sh`` needs; it sources the credentials file itself."""
    from scripts.ecc_robocasa.stage1 import base_env

    cred, worker, senior = cfg["credentials"], cfg["worker"], cfg["senior"]
    if split not in TARGET50_TIMEOUT_S:
        raise ValueError(f"unknown split {split!r}")
    env = base_env(cfg, parent)
    env.update(
        RC_GPU=str(endpoint.gpu),
        VLA_ENDPOINT=endpoint.url,
        ECC_RC_TRY=str(try_n),
        ECC_RC_CRED_FILE=str(cred.get("file") or ""),
        ECC_RC_WORKER_KEY_VAR=str(cred.get("worker_key_var") or ""),
        ECC_RC_SENIOR_BASE_URL_VAR=str(cred.get("senior_base_url_var") or ""),
        ECC_RC_SENIOR_KEY_VAR=str(cred.get("senior_key_var") or ""),
        ECC_RC_WORKER_BASE_URL=str(worker.get("base_url") or ""),
        ECC_RC_WORKER_MODEL=str(worker["model"]),
        ECC_RC_WORKER_EFFORT=str(worker["reasoning_effort"]),
        ECC_RC_SENIOR_MODEL=str(senior["model"]),
        ECC_RC_SENIOR_EFFORT=str(senior["reasoning_effort"]),
        ECC_RC_MAX_SHARE=str(senior["max_share"]),
        ECC_RC_PLAN="1" if rule.plan else "0",
        ECC_RC_CHECKIN=str(rule.checkin),
        ECC_RC_ERRORS=str(rule.errors),
        ECC_RC_CORRECTIONS=str(corrections or ""),
        ECC_RC_CORRECTIONS_SHA256=corrections_sha256 if corrections else "",
        ECC_RC_TIMEOUT_S=str(int(timeout_s)),
        ECC_RC_MAX_TURNS=str(cfg["episode"]["max_turns"]),
        ECC_RC_LLVMPIPE_SCRIPT=str(cfg["paths"].get("llvmpipe_index_script") or ""),
        ECC_RC_MESA_EGL_VENDOR=str(cfg["paths"]["mesa_egl_vendor_json"]),
    )
    if stop_verdict > 0:
        env["ECC_RC_STOP_VERDICT"] = str(int(stop_verdict))
    if takeover > 0:
        env["ECC_RC_TAKEOVER"] = str(int(takeover))
        env["ECC_RC_MAX_TAKEOVERS"] = str(int(max_takeovers))
    if worker_corrections:
        env["ECC_RC_WORKER_CORRECTIONS"] = "1"
    if adaptive_think:
        env["ECC_RC_ADAPTIVE_THINK"] = "1"
    return env


def expected_routing(
    cfg: Mapping[str, Any],
    rule: Rule,
    *,
    corrections_text: str = "",
    vla_takeover: Mapping[str, Any] | None = None,
    lite: Mapping[str, Any] | None = None,
    stop_verdict: int = 0,
    takeover: int = 0,
    max_takeovers: int = 4,
    worker_corrections: bool = False,
    adaptive_think: bool = False,
) -> dict[str, Any]:
    """What a finished episode's escalation log must show for ``rule``.

    ``vla_takeover`` (``{"tmax", "max", "task"}``, optionally ``"trigger"``,
    default ``vla_fail``, and for the random trigger ``"p"`` and ``"key"``) is the
    takeover the episode was launched with, the grasp rule on; without it the log
    must show none. ``lite`` (``final_test.lite_knobs``: ``max_share``,
    ``max_vetoes``, ``stall``, ``time_replan_s``, each optional) is a
    lightweight-trigger arm's settings; its keys appear only when set.
    """
    import hashlib

    stripped = corrections_text.strip()
    out: dict[str, Any] = {
        "plan": rule.plan,
        "checkin": rule.checkin,
        "errors": rule.errors,
        "max_share": float(cfg["senior"]["max_share"]),
        "corrections_chars": len(stripped),
        "corrections_sha256": hashlib.sha256(stripped.encode("utf-8")).hexdigest()
        if stripped
        else None,
        "worker": model_name(str(cfg["worker"]["model"])),
        "senior": model_name(str(cfg["senior"]["model"])),
    }
    if vla_takeover is not None:
        trigger = str(vla_takeover.get("trigger") or "vla_fail")
        if trigger not in TAKEOVER_TRIGGERS:
            raise ValueError(f"unknown takeover trigger {trigger!r}")
        out["vla_takeover"] = {
            "tmax": int(vla_takeover["tmax"]),
            "max": int(vla_takeover["max"]),
            "task": str(vla_takeover["task"]),
            "trigger": trigger,
            "grasp": True,
        }
        if trigger == "random":
            out["vla_takeover"].update(
                p=float(vla_takeover["p"]), key=str(vla_takeover["key"])
            )
    for key, value in (lite or {}).items():  # only for a lightweight-trigger arm
        out[key] = float(value) if key in ("max_share", "time_replan_s") else value
    # The Qwen API-wait rule (the episode env's RPENT_QWEN_WAIT=1) puts the timed replan on the budget's
    # new-rule active time; only then does the row name the clock.
    if "time_replan_s" in out and qwen_wait_on(cfg):
        out["time_replan_clock"] = TIME_REPLAN_CLOCK
    if stop_verdict > 0:
        out["stop_verdict"] = int(stop_verdict)
    if takeover > 0:
        out["takeover"] = int(takeover)
        out["max_takeovers"] = int(max_takeovers)
    if worker_corrections:
        out["worker_corrections"] = True
    if adaptive_think:
        out["worker_adaptive_think"] = True
    return out


def qwen_wait_on(cfg: Mapping[str, Any]) -> bool:
    """Whether the config's episodes run with the Qwen API-wait rule (``RPENT_QWEN_WAIT=1`` in ``episode.env``)."""
    return (
        str(((cfg.get("episode") or {}).get("env") or {}).get("RPENT_QWEN_WAIT", ""))
        == "1"
    )


def takeover_draw(key: str, request: int) -> float:
    """``rpent.planner.escalation.takeover_draw``, recomputed here from its definition.

    The first 8 bytes of ``sha256("<key>|<request>")`` as a big-endian integer,
    divided by 2**64.
    """
    import hashlib

    digest = hashlib.sha256(f"{key}|{request}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


# ---------------------------------------------------------------------------
# escalation evidence
# ---------------------------------------------------------------------------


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


def config_row_problems(
    config: Mapping[str, Any], expected: Mapping[str, Any]
) -> list[str]:
    """Differences between the wrapper's config row and the rule the episode was launched with."""
    problems = []
    for key in ("plan", "checkin", "errors", "corrections_chars"):
        if config.get(key) != expected.get(key):
            problems.append(
                f"config row {key}={config.get(key)!r}, expected {expected.get(key)!r}"
            )
    try:
        share = float(config.get("max_share"))
    except (TypeError, ValueError):
        share = -1.0
    if not math.isclose(share, float(expected["max_share"])):
        problems.append(
            f"config row max_share={config.get('max_share')!r}, expected {expected['max_share']}"
        )
    if expected.get("corrections_sha256") != config.get("corrections_sha256"):
        problems.append(
            "config row corrections_sha256 differs from the corrections file"
        )
    for key in ("worker", "senior"):
        if expected.get(key) and config.get(key) != expected[key]:
            problems.append(
                f"config row {key}={config.get(key)!r}, expected {expected[key]!r}"
            )
    # The lightweight triggers: a row without them (and an arm without them) is the earlier row.
    if "max_vetoes" in expected and config.get("max_vetoes") != expected["max_vetoes"]:
        problems.append(
            f"config row max_vetoes={config.get('max_vetoes')!r}, expected {expected['max_vetoes']!r}"
        )
    if config.get("stall") != expected.get("stall"):
        problems.append(
            f"config row stall={config.get('stall')!r}, expected {expected.get('stall')!r}"
        )
    if config.get("time_replan_clock") != expected.get("time_replan_clock"):
        problems.append(
            f"config row time_replan_clock={config.get('time_replan_clock')!r}, "
            f"expected {expected.get('time_replan_clock')!r}"
        )
    want_t, got_t = expected.get("time_replan_s"), config.get("time_replan_s")
    if (want_t is None) != (got_t is None) or (
        want_t is not None and not math.isclose(float(got_t), float(want_t))
    ):
        problems.append(f"config row time_replan_s={got_t!r}, expected {want_t!r}")
    want_takeover = int(expected.get("takeover") or 0)
    got_takeover = int(config.get("takeover") or 0)
    if want_takeover == 0:
        if got_takeover:
            problems.append(f"takeover is on (K={got_takeover}); ECC runs without it")
    else:
        if got_takeover != want_takeover:
            problems.append(
                f"config row takeover={got_takeover!r}, expected {want_takeover!r}"
            )
        want_mt = int(expected.get("max_takeovers") or 4)
        if config.get("max_takeovers") != want_mt:
            problems.append(
                f"config row max_takeovers={config.get('max_takeovers')!r}, expected {want_mt!r}"
            )
    if bool(expected.get("worker_corrections")) != bool(
        config.get("worker_corrections")
    ):
        problems.append(
            f"config row worker_corrections={bool(config.get('worker_corrections'))!r}, "
            f"expected {bool(expected.get('worker_corrections'))!r}"
        )
    if bool(expected.get("worker_adaptive_think")) != bool(
        config.get("worker_adaptive_think")
    ):
        problems.append(
            f"config row worker_adaptive_think={bool(config.get('worker_adaptive_think'))!r}, "
            f"expected {bool(expected.get('worker_adaptive_think'))!r}"
        )
    if config.get("plan_memory_chars"):
        problems.append("the plan turn is memory-fed; ECC uses the plain plan turn")
    want, got = expected.get("vla_takeover"), config.get("vla_takeover")
    if want is None:
        if got:
            problems.append(f"the VLA takeover is on ({got}); this arm runs without it")
    elif not isinstance(got, Mapping):
        problems.append("the VLA takeover is off; this arm runs with it")
    else:
        for key in ("tmax", "max", "task", "trigger", "grasp", "key"):
            if key in want and got.get(key) != want.get(key):
                problems.append(
                    f"config row vla_takeover.{key}={got.get(key)!r}, expected {want.get(key)!r}"
                )
        if "p" in want:
            try:
                same = math.isclose(float(got.get("p")), float(want["p"]))
            except (TypeError, ValueError):
                same = False
            if not same:
                problems.append(
                    f"config row vla_takeover.p={got.get('p')!r}, expected {want['p']!r}"
                )
        elif "p" in got or "key" in got:
            problems.append("config row vla_takeover has random-trigger settings")
    return problems


def check_escalation(
    path: Path,
    expected: Mapping[str, Any],
    *,
    require_config_row: bool = True,
    result_valid: bool = True,
) -> dict[str, Any]:
    """Check one episode's ``escalation.jsonl`` against the rule it was launched with.

    The wrapper's routing state (planned, senior share, requests since the senior)
    is replayed from the logged requests, so every logged turn is checked against
    the expected plan switch, K and share cap: a check-in after fewer than K worker
    requests, a worker turn where a check-in was due, a plan turn with the plan
    off, no plan turn by request 6 with it on, or a control turn are mismatches.
    The config row (written by the wrapper at construction) must match exactly;
    it is the only record of N. Every senior row must carry the expected
    ``corrections_chars`` (absent when there are none). Episodes that ended
    without a valid result may have no log at all.

    With ``expected["vla_takeover"]`` the VLA takeover is replayed too: a takeover
    starts (its start row) only after the plan turn, at most ``max`` times and not
    at the request where the previous one ended; its requests all go to the
    senior with the trigger's reason (``vla_takeover``, ``random_takeover``), are
    exempt from the share cap and restart the check-in count, and it ends (its
    end row) at progress or after exactly ``tmax`` requests, or with the episode.
    With the random trigger every eligible request's draw is recomputed
    (:func:`takeover_draw` of the arm's key): a takeover must start exactly where
    it is below ``p``. Without the takeover, any takeover row or turn is a
    mismatch.

    Returns ``{"ok", "problems", "evidence", "counts"}``.
    """
    problems: list[str] = []
    vla = expected.get("vla_takeover")
    trigger = str(vla.get("trigger") or "vla_fail") if vla else None
    takeover_reason = TAKEOVER_TRIGGERS[trigger] if trigger else None
    replan_s = expected.get("time_replan_s")
    reasons = (
        SENIOR_REASONS
        + ((takeover_reason,) if vla else ())
        + ((TIME_REPLAN,) if replan_s is not None else ())
    )
    counts: dict[str, Any] = {
        "requests": 0,
        "worker_calls": 0,
        "worker_errors": 0,
        "senior_calls": 0,
        "senior_errors": 0,
        "senior_by_reason": dict.fromkeys(reasons, 0),
        "errors_trigger": 0,
        "vetoes": 0,
        "after_guidance_calls": 0,
    }
    if vla:
        counts["vla_takeover"] = {
            "trigger": trigger,
            "takeovers": 0,
            "turns": 0,
            "ends": dict.fromkeys(VLA_END_REASONS, 0),
            "end_events": {},
            "finishes": 0,
            "finish_status": {},
            "open_at_end": False,
        }
    evidence: dict[str, Any] = {"log": path.is_file(), "config_row": None}
    if not path.is_file():
        if result_valid:
            problems.append(
                "no escalation.jsonl although the episode has a valid result: the senior was off"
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
    plan, checkin = bool(expected["plan"]), int(expected["checkin"])
    max_share = float(expected["max_share"])
    want_chars = int(expected.get("corrections_chars") or 0)

    configs = [r["config"] for r in rows if isinstance(r.get("config"), dict)]
    if configs:
        evidence["config_row"] = configs[0]
        for config in configs:
            problems.extend(config_row_problems(config, expected))
    elif require_config_row:
        problems.append(
            "escalation.jsonl has no config row (core without the config log?)"
        )

    by_request: dict[int, dict[str, list[dict[str, Any]]]] = {}
    vla_marks: dict[int, dict[str, dict[str, Any]]] = {}
    expected_sv = int(expected.get("stop_verdict") or 0)
    logged_sv = [
        r["stop_verdict_from_checkin"] for r in rows if "stop_verdict_from_checkin" in r
    ]
    if expected_sv == 0 and logged_sv:
        problems.append(f"stop_verdict is on ({logged_sv[0]}), expected off")
    elif expected_sv > 0 and logged_sv != [expected_sv]:
        problems.append(
            f"stop_verdict_from_checkin={logged_sv!r}, expected [{expected_sv}]"
        )
    stop_verdict_enabled = expected_sv > 0 or bool(logged_sv)
    expected_takeover = int(expected.get("takeover") or 0)
    expected_max_takeovers = int(expected.get("max_takeovers") or 4)
    takeover_enabled = expected_takeover > 0
    takeover_reqs: set[int] = set()
    hand_back_reqs: set[int] = set()
    audit_written_reqs: set[int] = set()
    for row in rows:
        if (
            ("stop_verdict" in row or "stop_finish" in row)
            and row.get("audit_written")
            and isinstance(row.get("request"), int)
        ):
            audit_written_reqs.add(row["request"])
            continue
        if "takeover" in row or "hand_back" in row:
            if not takeover_enabled:
                problems.append(f"takeover row at request {row.get('request')}")
            elif isinstance(row.get("request"), int):
                if "takeover" in row:
                    takeover_reqs.add(row["request"])
                if "hand_back" in row:
                    hand_back_reqs.add(row["request"])
            continue
        mark = next((key for key in VLA_ROWS if key in row), None)
        if mark is not None:
            if not vla:
                problems.append(
                    f"VLA takeover row at request {row.get('request')}, but this arm runs without it"
                )
            elif isinstance(row.get("request"), int):
                vla_marks.setdefault(row["request"], {})[mark] = row
            continue
        if "veto" in row:
            counts["vetoes"] += 1
            if "max_vetoes" in expected and counts["vetoes"] > int(
                expected["max_vetoes"]
            ):
                problems.append(
                    f"veto {counts['vetoes']} at request {row.get('request')} exceeds max_vetoes="
                    f"{expected['max_vetoes']}"
                )
            continue
        role, request = row.get("role"), row.get("request")
        if role not in ("worker", "senior") or not isinstance(request, int):
            continue
        entry = by_request.setdefault(request, {"worker": [], "senior": []})
        entry[role].append(row)
        failed = "error" in row
        if role == "senior":
            counts["senior_errors" if failed else "senior_calls"] += 1
            if not failed and row.get("reason") in reasons:
                counts["senior_by_reason"][row["reason"]] += 1
            elif not failed and row.get("reason") in ("stop_finish", "control"):
                rk = str(row["reason"])
                counts["senior_by_reason"][rk] = (
                    counts["senior_by_reason"].get(rk, 0) + 1
                )
            if row.get("corrections_chars", 0) != want_chars:
                problems.append(
                    f"senior request {request}: corrections_chars "
                    f"{row.get('corrections_chars', 0)}, expected {want_chars}"
                )
            if expected.get("senior") and row.get("model") != expected["senior"]:
                problems.append(
                    f"senior request {request} went to model {row.get('model')!r}"
                )
        else:
            counts["worker_errors" if failed else "worker_calls"] += 1
            if str(row.get("reason") or "").startswith("after_"):
                counts["after_guidance_calls"] += 1
            if expected.get("worker") and row.get("model") != expected["worker"]:
                problems.append(
                    f"worker request {request} went to model {row.get('model')!r}"
                )
    counts["errors_trigger"] = counts["senior_by_reason"]["errors"]
    counts["requests"] = max(by_request) if by_request else 0

    planned, seniors, since, control_left, takeovers_seen = not plan, 0, 0, 0, 0
    k_low, k_high, plan_at = 0, None, None
    # When the last timed replanning fired (elapsed seconds).
    replan_at: float | None = None
    numbers = sorted(by_request)
    missing = sorted(set(range(1, counts["requests"] + 1)) - set(numbers))
    if missing:
        problems.append(f"requests missing from the log: {missing[:10]}")

    def worker_turn(request: int, capped: bool) -> None:
        nonlocal k_low
        if not planned:
            if plan and request >= PLAN_FALLBACK_REQUEST:
                problems.append(
                    f"no plan turn by request {request} although the plan turn is on"
                )
            return
        if capped:
            return
        if since >= checkin:
            problems.append(
                f"request {request}: {since} worker requests since the senior and below the "
                f"share cap, but no check-in (K={checkin})"
            )
        k_low = max(k_low, since + 1)

    # The VLA takeover: running, requests in the current one, takeovers started.
    active, turns, started = False, 0, 0
    tmax, most = (int(vla["tmax"]), int(vla["max"])) if vla else (0, 0)
    key, p = (
        (str(vla.get("key") or ""), float(vla.get("p") or 0.0)) if vla else ("", 0.0)
    )
    draws = {"eligible": 0, "below_p": 0}

    def vla_marks_at(request: int) -> None:
        nonlocal active, turns, started
        marks = vla_marks.get(request, {})
        end = marks.get("vla_takeover_end")
        start = marks.get("vla_takeover")
        if end is not None:
            why = end.get("why")
            if not active:
                problems.append(
                    f"VLA takeover end at request {request} without a running takeover"
                )
            elif why not in VLA_END_REASONS:
                problems.append(
                    f"VLA takeover end at request {request} with reason {why!r}"
                )
            elif why == "tmax" and turns != tmax:
                problems.append(
                    f"VLA takeover ended for tmax at request {request} after {turns} "
                    f"requests (tmax={tmax})"
                )
            if why in VLA_END_REASONS:
                counts["vla_takeover"]["ends"][why] += 1
            if why == "progress":
                events = counts["vla_takeover"]["end_events"]
                events[str(end.get("event"))] = events.get(str(end.get("event")), 0) + 1
            active = False
        if trigger == "random":
            # Where the wrapper draws: after the plan turn, outside a takeover, not
            # where one just ended, while the budget lasts.
            eligible = planned and not active and end is None and started < most
            if eligible:
                draws["eligible"] += 1
                draw = takeover_draw(key, request)
                due = draw < p
                draws["below_p"] += due
                if due and start is None:
                    problems.append(
                        f"request {request}: draw {draw:.6f} < p={p} but no random takeover started"
                    )
                if start is not None:
                    after = (
                        start.get("after")
                        if isinstance(start.get("after"), Mapping)
                        else {}
                    )
                    try:
                        logged = float(after.get("draw"))
                    except (TypeError, ValueError):
                        logged = float("nan")
                    if not due:
                        problems.append(
                            f"random takeover at request {request} with draw {draw:.6f} >= p={p}"
                        )
                    if not math.isclose(logged, draw, rel_tol=0, abs_tol=1e-12):
                        problems.append(
                            f"random takeover at request {request} logged draw {after.get('draw')!r}, "
                            f"recomputed {draw!r}"
                        )
        if start is not None:
            started += 1
            if active:
                problems.append(
                    f"VLA takeover started at request {request} while one was running"
                )
            if not planned:
                problems.append(
                    f"VLA takeover started at request {request} before the plan turn"
                )
            if end is not None:
                problems.append(
                    f"VLA takeover started at request {request}, where the previous one ended"
                )
            if started > most:
                problems.append(
                    f"VLA takeover {started} at request {request} exceeds max={most}"
                )
            active, turns = True, 0
        finish = marks.get("vla_takeover_finish")
        if finish is not None:
            counts["vla_takeover"]["finishes"] += 1
            status = counts["vla_takeover"]["finish_status"]
            status[str(finish.get("status"))] = (
                status.get(str(finish.get("status")), 0) + 1
            )

    for request in numbers:
        entry = by_request[request]
        if vla:
            vla_marks_at(request)
        capped = seniors >= max_share * request
        plain = [w for w in entry["worker"] if not w.get("reason")]
        if (
            entry["senior"]
            and vla
            and entry["senior"][0].get("reason") == takeover_reason
        ):
            if not active:
                problems.append(
                    f"VLA takeover request {request} outside a running takeover"
                )
            if "error" in entry["senior"][0]:
                break  # the senior call failed: the episode ended here
            turns += 1
            if turns > tmax:
                problems.append(
                    f"VLA takeover request {request} is the takeover's {turns}th (tmax={tmax})"
                )
            since = 0  # exempt from the share cap; the check-in count restarts
            continue
        if active:
            role = "the senior" if entry["senior"] else "the worker"
            problems.append(f"request {request} went to {role} during a VLA takeover")
        must_stop_finish = (request - 1) in audit_written_reqs
        if entry["senior"]:
            senior = entry["senior"][0]
            reason = senior.get("reason")
            if must_stop_finish and reason != "stop_finish":
                problems.append(
                    f"request {request} after a stop-verdict audit write used reason {reason!r}, expected 'stop_finish'"
                )
            elif not must_stop_finish and control_left > 0 and reason != "control":
                problems.append(
                    f"request {request} during active takeover used reason {reason!r}, expected 'control'"
                )
            if reason == "plan":
                if not plan:
                    problems.append(
                        f"plan turn at request {request} although the plan turn is off"
                    )
                elif planned:
                    problems.append(f"second plan turn at request {request}")
                plan_at = request
            elif reason == "giveup":
                worker_turn(request, capped)  # the trigger chose the worker first
            elif reason == TIME_REPLAN and replan_s is not None:
                seen = senior.get("seen") or {}
                due = (
                    float(replan_s)
                    if replan_at is None
                    else replan_at + float(replan_s)
                )
                if not planned:
                    problems.append(
                        f"time_replan turn at request {request} before the plan turn"
                    )
                try:
                    elapsed, logged_due = float(seen["elapsed_s"]), float(seen["due_s"])
                except (KeyError, TypeError, ValueError):
                    problems.append(
                        f"time_replan turn at request {request} without its times"
                    )
                else:
                    if elapsed + 1e-6 < logged_due or abs(logged_due - due) > 0.01:
                        problems.append(
                            f"time_replan at request {request}: at {elapsed} s, due {logged_due} s, "
                            f"replayed due {round(due, 3)} s (every {replan_s} s)"
                        )
                    replan_at = elapsed
                clock = expected.get("time_replan_clock")
                if seen.get("clock") != clock:
                    problems.append(
                        f"time_replan at request {request} on clock {seen.get('clock')!r}, expected {clock!r}"
                    )
                elif (
                    clock is not None
                ):  # the active clock: its wall time is logged and never behind it
                    wall = seen.get("wall_s")
                    if not isinstance(wall, (int, float)) or wall + 0.01 < float(
                        seen.get("elapsed_s") or 0
                    ):
                        problems.append(
                            f"time_replan at request {request}: wall time {wall!r} behind its active time "
                            f"{seen.get('elapsed_s')!r}"
                        )
            elif reason in ("stall", "errors", "checkin"):
                if not planned:
                    problems.append(
                        f"{reason} turn at request {request} before the plan turn"
                    )
                if capped:
                    problems.append(
                        f"{reason} turn at request {request} above the share cap {max_share}"
                    )
                if reason == "stall" and expected.get("stall") == "off":
                    problems.append(
                        f"stall turn at request {request} with the stall trigger off"
                    )
                if reason == "stall" and expected.get("stall") == "first_frame":
                    seen = senior.get("seen") or {}
                    if seen.get("frames") != STALL_WINDOW or not (
                        isinstance(seen.get("max_disp_m"), (int, float))
                        and seen["max_disp_m"] < STALL_SPAN_M
                    ):
                        problems.append(
                            f"stall turn at request {request}: its window {seen!r} is not "
                            f"{STALL_WINDOW} frames within {STALL_SPAN_M} m"
                        )
                if reason == "checkin":
                    if since < checkin:
                        problems.append(
                            f"check-in at request {request} after {since} worker requests (K={checkin})"
                        )
                    k_high = since if k_high is None else min(k_high, since)
            elif reason == "stop_finish":
                if not stop_verdict_enabled or (request - 1) not in audit_written_reqs:
                    problems.append(
                        f"stop_finish turn at request {request} without a preceding stop-verdict audit write"
                    )
            elif reason == "control":
                if not takeover_enabled or control_left <= 0:
                    problems.append(
                        f"control turn at request {request} without an active takeover"
                    )
            else:
                problems.append(
                    f"senior turn with reason {reason!r} at request {request}"
                )
            if "error" in senior:
                break  # the senior call failed: the episode ended here
            if reason == "control":
                control_left = (
                    0 if request in hand_back_reqs else max(0, control_left - 1)
                )
            else:
                seniors += 1
                if request in takeover_reqs:
                    if reason not in ("stall", "errors", "checkin", "giveup"):
                        problems.append(
                            f"takeover at request {request} after disallowed senior reason {reason!r}"
                        )
                    takeovers_seen += 1
                    if takeovers_seen > expected_max_takeovers:
                        problems.append(
                            f"takeover #{takeovers_seen} at request {request} exceeds max_takeovers={expected_max_takeovers}"
                        )
                    control_left = expected_takeover
            since = 0
            planned = True
        elif plain:
            if must_stop_finish:
                problems.append(
                    f"worker turn at request {request} after a stop-verdict audit write (expected senior 'stop_finish')"
                )
            elif control_left > 0:
                problems.append(
                    f"worker turn at request {request} during active takeover (expected senior 'control')"
                )
            worker_turn(request, capped)
            if "error" in plain[0]:
                break
            since += 1
    evidence.update(
        plan_turn_at=plan_at,
        checkin_bounds=[k_low, k_high],
        checkin_gaps_seen=k_high is not None,
    )
    if vla:
        counts["vla_takeover"].update(
            takeovers=started,
            turns=counts["senior_by_reason"][takeover_reason],
            open_at_end=active,
        )
        if trigger == "random":
            evidence["random_draws"] = draws
    return {
        "ok": not problems,
        "problems": problems,
        "evidence": evidence,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# the episode record
# ---------------------------------------------------------------------------


def transcript_summary(try_dir: Path) -> dict[str, Any]:
    """Finish status and turns from RPent's transcript (empty after a planner timeout)."""
    out: dict[str, Any] = {"finish_status": None, "turns": None}
    for path in sorted(try_dir.glob("transcript_*.json")):
        record = C.read_json(path, {}) or {}
        finish = record.get("finish") if isinstance(record.get("finish"), dict) else {}
        stats = record.get("stats") if isinstance(record.get("stats"), dict) else {}
        out["finish_status"] = finish.get("status")
        out["finish_summary"] = str(finish.get("summary") or "")[:600] or None
        out["turns"] = stats.get("turns_used")
    if out["turns"] is None:
        try:
            text = (try_dir / "run.log").read_text(errors="replace")
            out["turns"] = len(re.findall(r"=== turn \d+/\d+ ===", text)) or None
        except OSError:
            pass
    return out


def episode_record(
    try_dir: Path,
    pricing: Mapping[str, float],
    check: Mapping[str, Any],
    *,
    usage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Outcome, GPT-6 use and cost of one finished launch.

    ``usage`` replaces ``common.episode_usage`` (the final test's GPT-6-alone arms,
    which write no escalation log, pass their usage priced as the senior's).
    """
    outcome = C.read_outcome(try_dir)
    if usage is None:
        usage = C.episode_usage(try_dir, pricing) if try_dir.exists() else {}
    counts = check.get("counts") or {}
    return {
        "valid": bool(outcome.get("valid")),
        "success": bool(outcome.get("success")) if outcome.get("valid") else None,
        "termination_reason": outcome.get("termination_reason"),
        "elapsed_s": outcome.get("elapsed_s"),
        **transcript_summary(try_dir),
        "requests": counts.get("requests", 0),
        "gpt_calls": counts.get("senior_calls", 0),
        "gpt_calls_by_reason": counts.get("senior_by_reason", {}),
        "gpt_errors": counts.get("senior_errors", 0),
        "errors_trigger": counts.get("errors_trigger", 0),
        "vetoes": counts.get("vetoes", 0),
        # Only for an arm with the VLA takeover (other records keep their keys).
        **(
            {"vla_takeover": counts["vla_takeover"]} if "vla_takeover" in counts else {}
        ),
        # Only for a baseline arm (baseline_evidence.check): the method's replayed events.
        **({"baseline": counts["baseline"]} if "baseline" in counts else {}),
        "qwen": {
            "calls": usage.get("worker_calls", 0),
            "input_tokens": usage.get("worker_in", 0),
            "output_tokens": usage.get("worker_out", 0),
            "usd": round(float(usage.get("worker_usd") or 0.0), 4),
        },
        "gpt6": {
            "calls": usage.get("senior_calls", 0),
            "input_tokens": usage.get("senior_in", 0),
            "cached_input_tokens": usage.get("senior_cached", 0),
            "output_tokens": usage.get("senior_out", 0),
            "usd": round(float(usage.get("senior_usd") or 0.0), 4),
        },
        "usd": round(float(usage.get("usd") or 0.0), 4),
        "usage_source": usage.get("source"),
        "evidence": {
            "ok": check.get("ok"),
            "problems": list(check.get("problems") or [])[:20],
            **(check.get("evidence") or {}),
        },
    }


def file_tool_audit(
    try_dir: Path, *, own: Path, memory: Path, code_dir: Path, shared: Sequence[Path]
) -> dict[str, Any]:
    """File-tool paths outside the episode's own folder and the memory corpus it reads.

    Reads of the memory corpus go through RoboCasa's evaluation memory manager,
    which allows only this task's selected files; any other path in ``shared``
    (other tasks' or rungs' folders, other runs, the cloud corpus) is flagged.
    """
    from scripts.ecc_robocasa.stage1 import file_tool_paths

    own_r, memory_r, code_r = (os.path.realpath(p) for p in (own, memory, code_dir))
    shared_r = [os.path.realpath(p) for p in shared]

    def under(real: str, base: str) -> bool:
        return real == base or real.startswith(base + os.sep)

    calls = file_tool_paths(try_dir)
    found: dict[str, set[str]] = {
        "memory_reads": set(),
        "cross_reads": set(),
        "cross_writes": set(),
        "memory_writes": set(),
        "code_dir_writes": set(),
        "outside": set(),
    }
    for tool, path in calls:
        if not path:
            continue
        full = path if os.path.isabs(path) else os.path.join(code_r, path)
        real = os.path.realpath(full)
        write = tool == "write_text_file"
        if under(real, own_r):
            continue
        if under(real, memory_r):
            found["memory_writes" if write else "memory_reads"].add(real)
        elif any(under(real, base) for base in shared_r):
            found["cross_writes" if write else "cross_reads"].add(real)
        elif under(real, code_r):
            if write:
                found["code_dir_writes"].add(real)
        else:
            found["outside"].add(real)
    return {"calls": len(calls), **{k: sorted(v)[:100] for k, v in found.items()}}
