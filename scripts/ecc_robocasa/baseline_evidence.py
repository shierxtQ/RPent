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

"""The final test's baseline arms (``planner`` ``hsp_plan`` / ``brace`` / ``cope`` / ``routellm``): knobs and evidence.

A baseline arm runs RPent with ``RPENT_BASELINE`` (``hybrid_cell.sh`` exports it
from ``ECC_RC_BASELINE``): the worker executes, the senior is called only by the
method's rules (:mod:`rpent.planner.hsp_plan`, :mod:`rpent.planner.brace`,
:mod:`rpent.planner.cope`, :mod:`rpent.planner.routellm`). Its
``escalation.jsonl`` holds the method's config row, every model call (the
escalation row schema) and the method's events. :func:`check` replays the log
(COPE's through :mod:`scripts.ecc_robocasa.cope_evidence`):

- the config row names the method, its frozen parameters and prompt hashes
  (HSP-Plan also its domain's), the worker, the senior, its effort and image
  cap, and the task;
- no escalation routing appears (no check-in, plan, stall, error or give-up
  turn of the escalation wrapper, no veto, no takeover);
- every planner call: its senior requests are numbered from 0 (``planner_round``);
  a request that handed file reads to the agent (``reads`` > 0) is followed at the
  next request by the same call's next one, at most ``planner_read_rounds`` read
  rounds per planning round (HSP-Plan) or replanning call (BRACE);
- a model call that failed ends the replay there (the episode died on it; what
  came before must still agree), and so does a call that was cancelled (the
  planner timeout ended the episode during it: a ``cancelled`` row); with
  ``timed_out`` (the result is a planner timeout), a log that ends where a
  planner call or its verification was due is accepted too;
- HSP-Plan: the first senior call plans, after fewer than ``plan_fallback_request``
  executor turns; each planner call is followed by its verification; a
  revision follows a failed verification of the same round, at most
  ``verify_attempts`` per round; replans follow a failed sub-goal and number at
  most ``max_replans``; sub-goals start in order and end with a valid reason
  whose step and stagnation counts agree with the log; executor turns happen
  inside a sub-goal and number at most ``subgoal_steps`` per sub-goal except at
  requests whose latest observation showed the task done (``done_at``,
  :func:`env_done_requests`: the wrapper stops enforcing sub-goal limits then);
  the episode ends early only after the replanning budget is spent;
- BRACE: every controller decision is recomputed with the ported controller
  from its logged trigger and telemetry (mode, budgets, hazards and the next
  state must match, the state must carry over), the telemetry's latency and
  churn follow the previous planner call's latency (the sum of its senior
  requests' ``latency_s``) and the SLO, periodic
  triggers come at every multiple of the interval, and the senior is called
  exactly after the decisions whose mode calls the planner, with that mode;
- RouteLLM: one decision row per request, a fresh decision exactly when the
  previous one's ``hold`` is used up, router calls only with a fresh decision
  and as many as it counts, and one routed call per request, by the route.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

#: The final test's planner names of the baseline arms.
BASELINE_PLANNERS = ("hsp_plan", "hsp_plan_sens", "brace", "cope", "routellm")
#: The launcher switch of a baseline arm.
SWITCH = "ECC_RC_BASELINE"
#: The images a senior request keeps (``hybrid_cell.sh`` exports
#: ``RPENT_ESCALATION_SENIOR_MAX_IMAGES=40`` for every cell with the senior).
SENIOR_MAX_IMAGES = 40
#: Rows of the escalation wrapper that a baseline episode never writes.
ESCALATION_ROWS = (
    "takeover",
    "hand_back",
    "veto",
    "vla_takeover",
    "vla_takeover_end",
    "vla_takeover_finish",
)
#: Senior reasons of each method.
SENIOR_REASONS = {
    "hsp_plan": ("hsp_plan", "hsp_revise", "hsp_replan"),
    "hsp_plan_sens": ("hsp_plan", "hsp_revise", "hsp_replan"),
    "brace": ("brace_full", "brace_partial"),
    "routellm": ("routed",),
}
#: Worker reasons of each method (None: an executed action).
WORKER_REASONS = {
    "hsp_plan": (None, "hsp_observe", "hsp_report", "hsp_noaction", "hsp_giveup"),
    "hsp_plan_sens": (None, "hsp_observe", "hsp_report", "hsp_noaction", "hsp_giveup"),
    "brace": (None, "brace_observe", "brace_giveup"),
    "routellm": ("routed",),
}


def supported() -> bool:
    """Whether the code the runner imports has every baseline of the final test."""
    try:
        from rpent.planner import (  # noqa: F401
            baselines,
            brace,
            cope,
            hsp_plan,
            routellm,
        )
    except ImportError:
        return False
    return set(BASELINE_PLANNERS) <= set(baselines.BASELINES)


def method_config(
    name: str,
    *,
    slo_ms: int | None = None,
    gate_retry: str | None = None,
    router_spec_sha256: str | None = None,
    router_decision: str | None = None,
    router_tau: int | None = None,
    router_prompt_sha256: str | None = None,
) -> dict[str, Any]:
    """The frozen parameters and hashes the method's config row must show.

    ``slo_ms`` is a BRACE arm's SLO (``RPENT_BRACE_SLO_MS``; None keeps the
    default), ``gate_retry`` a COPE arm's (required), and ``router_spec_sha256``
    with ``router_decision`` a RouteLLM arm's router specification (required).
    """
    from robots.robocasa import baselines as rc

    if slo_ms is not None and name != "brace":
        raise ValueError("slo_ms applies to BRACE arms only")
    if gate_retry is not None and name != "cope":
        raise ValueError("gate_retry applies to COPE arms only")
    if (router_spec_sha256, router_decision) != (None, None) and name != "routellm":
        raise ValueError("a router specification applies to RouteLLM arms only")

    if name in ("hsp_plan", "hsp_plan_sens"):
        from rpent.planner import hsp_plan

        params = (
            hsp_plan.HspParams()
            if name == "hsp_plan"
            else hsp_plan.HspParams.sensitivity()
        )
        return {
            "params": params.config(),
            "domain_sha256": hashlib.sha256(
                rc.hsp_domain().encode("utf-8")
            ).hexdigest(),
            "prompts_sha256": hsp_plan.templates_sha256(rc.HSP_TEMPLATES),
        }
    if name == "brace":
        from rpent.planner import brace

        params = brace.BraceParams()
        if slo_ms is not None:
            params = dataclasses.replace(params, slo_ms=int(slo_ms))
        return {
            "params": params.config(),
            "prompts_sha256": brace.templates_sha256(rc.BRACE_TEMPLATES),
        }
    if name == "cope":
        from scripts.ecc_robocasa import cope_evidence as CE

        if gate_retry not in CE.GATE_RETRIES:
            raise ValueError(
                f"a COPE arm needs gate_retry in {CE.GATE_RETRIES}, got {gate_retry!r}"
            )
        return {
            "spec": CE.spec_config(CE.QG4, choice_enum="fixed", gate_retry=gate_retry),
            "gate_template_sha256": CE.gate_template_sha256(),
        }
    if name == "routellm":
        if not router_spec_sha256 or not router_decision:
            raise ValueError(
                "a RouteLLM arm needs its router specification (sha256 and decision)"
            )
        out = {
            "decision": router_decision,
            "router_spec_sha256": router_spec_sha256,
        }
        if router_decision == "llm_router_v1":
            from rpent.planner import routellm

            if (
                router_tau not in routellm.ROUTER_TAUS
                or router_prompt_sha256 != routellm.router_template_sha256()
            ):
                raise ValueError(
                    f"an llm_router_v1 arm needs tau in {routellm.ROUTER_TAUS} and this code's router "
                    f"template sha256, got {router_tau!r}, {router_prompt_sha256!r}"
                )
            out.update(tau=router_tau, prompt_sha256=router_prompt_sha256)
        return out
    raise ValueError(f"unknown baseline {name!r}")


def model_name(model_id: str) -> str:
    """``openai-chat:qwen3.6-27b`` -> ``qwen3.6-27b`` (the name escalation.jsonl logs)."""
    return model_id.split(":", 1)[1] if ":" in model_id else model_id


def expected(
    cfg: Mapping[str, Any], knobs: Mapping[str, Any], task: str
) -> dict[str, Any]:
    """What a baseline launch's config row must show (the knobs carry the method's frozen config)."""
    base = knobs["baseline"]
    out = {
        "baseline": base["name"],
        **{k: v for k, v in base.items() if k not in ("name", "router_spec")},
        "worker": model_name(str(cfg["worker"]["model"])),
        "senior": model_name(str(cfg["senior"]["model"])),
        "senior_effort": str(cfg["senior"]["reasoning_effort"]),
        "senior_max_images": SENIOR_MAX_IMAGES,
        "task": task,
    }
    # COPE with the Qwen API-wait rule on (the episode env's RPENT_QWEN_WAIT=1): its drafts are one batch.
    if (
        base["name"] == "cope"
        and str(
            ((cfg.get("episode") or {}).get("env") or {}).get("RPENT_QWEN_WAIT", "")
        )
        == "1"
    ):
        from scripts.ecc_robocasa import cope_evidence as CE

        out["qwen_wait_batch"] = CE.BATCH_RULE
    return out


def expected_for(
    name: str,
    *,
    worker: str,
    senior: str,
    task: str,
    senior_effort: str | None = None,
    senior_max_images: int | None = None,
    **method: Any,
) -> dict[str, Any]:
    """:func:`expected` from the method's name and settings (``method``: :func:`method_config`'s)."""
    return {
        "baseline": name,
        **method_config(name, **method),
        "worker": model_name(worker),
        "senior": model_name(senior),
        "senior_effort": senior_effort,
        "senior_max_images": senior_max_images,
        "task": task,
    }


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


def env_done_requests(try_dir: Path) -> set[int]:
    """The agent requests whose latest observation showed the task done, from the transcript.

    The baselines' wrappers read the episode as the agent's messages: request
    ``r`` sees the tool results of turns ``1..r-1``, and the latest one that
    shows a recorded RoboCasa step (``robots.robocasa.baselines.observe``) sets
    the wrapper's success flag. RoboCasa's ``success`` is evaluated at every
    step, so the set need not be a tail. Empty without a transcript.
    """
    from robots.robocasa import baselines as rc

    transcripts = sorted(Path(try_dir).glob("transcript_*.json"))
    try:
        doc = json.loads(transcripts[-1].read_text()) if transcripts else {}
    except (OSError, ValueError):
        return set()
    request, done, out = 0, False, set()
    for message in doc.get("messages") or []:
        if message.get("role") == "assistant":
            request += 1
            if done:
                out.add(request)
        elif message.get("role") == "tool":
            obs = rc.observe(_tool_result(message.get("content")))
            if obs is not None:
                done = obs.success
    # The request after the last assistant turn (the one a timeout or the turn cap cut off).
    if done:
        out.add(request + 1)
    return out


def _tool_result(content: Any) -> dict[str, Any]:
    """A transcript tool result's JSON object, parsed as the wrappers parse a tool return.

    The transcript stores the return as JSON text (``api_loop._serialize_tool_result``);
    decoded, it is the object itself or a list whose first object (or first
    JSON-object string) the wrappers read (``rpent.planner.baselines._parsed``).
    """
    try:
        value = json.loads(content) if isinstance(content, str) else content
    except ValueError:
        return {}
    for item in value if isinstance(value, list) else [value]:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except ValueError:
                continue
        if isinstance(item, dict):
            return item
    return {}


def config_problems(config: Mapping[str, Any], want: Mapping[str, Any]) -> list[str]:
    return [
        f"config row {key}={config.get(key)!r}, expected {value!r}"
        for key, value in want.items()
        if config.get(key) != value
    ]


def _empty_counts(name: str) -> dict[str, Any]:
    return {
        "requests": 0,
        "worker_calls": 0,
        "worker_errors": 0,
        "senior_calls": 0,
        "senior_errors": 0,
        "senior_by_reason": dict.fromkeys(SENIOR_REASONS[name], 0),
        "errors_trigger": 0,
        "vetoes": 0,
        "after_guidance_calls": 0,
        "baseline": {"name": name},
    }


def check(
    path: Path,
    want: Mapping[str, Any],
    *,
    require_config_row: bool = True,
    result_valid: bool = True,
    timed_out: bool = False,
    done_at: set[int] | None = None,
    gate_max_retries: int | None = None,
    qwen_wait: Any = None,
) -> dict[str, Any]:
    """Replay one baseline episode's ``escalation.jsonl`` against its arm (see the module docstring).

    ``done_at`` holds the requests whose latest observation showed the task done
    (:func:`env_done_requests`); ``gate_max_retries`` bounds a COPE gate's retries
    (the episode's ``RPENT_API_RETRIES``, default 8); ``qwen_wait`` is the Qwen
    API-wait rule's F when the episode runs with it (COPE's draft batches,
    ``cope_evidence.qwen_wait_rule``), else None.
    """
    name = str(want["baseline"])
    if name == "cope":
        from scripts.ecc_robocasa import cope_evidence as CE

        return CE.check(
            path,
            want,
            require_config_row=require_config_row,
            result_valid=result_valid,
            gate_max_retries=CE.API_RETRIES
            if gate_max_retries is None
            else gate_max_retries,
            qwen_wait=qwen_wait,
        )
    counts = _empty_counts(name)
    problems: list[str] = []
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
    if configs:
        evidence["config_row"] = configs[0]
        for config in configs:
            problems.extend(config_problems(config, want))
        if len(configs) > 1:
            problems.append(f"{len(configs)} config rows (one wrapper per episode)")
    elif require_config_row:
        problems.append("escalation.jsonl has no config row")
    roles = (
        ("worker", "senior", "router") if name == "routellm" else ("worker", "senior")
    )
    calls = [r for r in rows if "request" in r and r.get("role") in roles]
    for row in rows:
        if "request" in row and row.get("role") not in roles:
            problems.append(
                f"a {row.get('role')!r} row at request {row.get('request')} in a {name} episode"
            )
    for row in rows:
        if any(k in row for k in ESCALATION_ROWS):
            problems.append(
                f"escalation-wrapper row in a {name} episode: {sorted(row)[:4]}"
            )
    for row in calls:
        role, reason = row["role"], row.get("reason")
        if name == "routellm":
            allowed = (
                (ROUTELLM_ROUTER,)
                if role == "router"
                else (ROUTELLM_ROUTED, ROUTELLM_AFTER)
                if role == "worker"
                else (ROUTELLM_ROUTED,)
            )
        else:
            allowed = SENIOR_REASONS[name] if role == "senior" else WORKER_REASONS[name]
        if reason not in allowed:
            problems.append(
                f"{role} request {row.get('request')} with reason {reason!r}"
            )
        model_role = "worker" if role == "router" else role
        if want.get(model_role) and row.get("model") != want[model_role]:
            problems.append(
                f"{role} request {row.get('request')} went to model {row.get('model')!r}"
            )
        failed = "error" in row or bool(row.get("cancelled"))
        if role == "senior":
            counts["senior_errors" if failed else "senior_calls"] += 1
            if not failed and reason in counts["senior_by_reason"]:
                counts["senior_by_reason"][reason] += 1
        elif role == "router":
            key = "router_errors" if failed else "router_calls"
            counts[key] = counts.get(key, 0) + 1
        else:
            counts["worker_errors" if failed else "worker_calls"] += 1
    counts["requests"] = max(
        (r["request"] for r in calls if isinstance(r.get("request"), int)), default=0
    )
    counts["baseline"]["timed_out"] = bool(timed_out)
    if name in ("hsp_plan", "hsp_plan_sens"):
        problems.extend(_replay_hsp(rows, want, counts["baseline"], done_at))
    elif name == "brace":
        problems.extend(_replay_brace(rows, want, counts["baseline"]))
    else:
        problems.extend(_replay_routellm(rows, counts["baseline"], want))
    return {
        "ok": not problems,
        "problems": problems,
        "evidence": evidence,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# HSP-Plan
# ---------------------------------------------------------------------------


def _replay_hsp(
    rows: list[dict[str, Any]],
    want: Mapping[str, Any],
    out: dict[str, Any],
    done_at: set[int] | None = None,
) -> list[str]:
    p = want["params"]
    limit, stagnation = int(p["subgoal_steps"]), int(p["stagnation_steps"])
    max_replans, attempts = int(p["max_replans"]), int(p["verify_attempts"])
    problems: list[str] = []
    out.update(
        plans=0,
        replans=0,
        verify_failures=0,
        unverified_rounds=0,
        subgoals_started=0,
        subgoals_achieved=0,
        failures={},
        observe_turns=0,
        planner_requests=0,
        read_rounds=0,
        ended=None,
        giveup_passed=0,
        died=False,
    )
    fallback, read_rounds = (
        int(p["plan_fallback_request"]),
        int(p["planner_read_rounds"]),
    )
    round_reads = 0  # read rounds of the current planning round
    last_senior: dict[str, Any] | None = None
    planned = False
    expect: str | None = None  # the next row a previous row requires
    round_attempt = 0
    last_verify_ok: bool | None = None
    active: int | None = None  # index of the running sub-goal (1-based)
    total = 0
    steps = 0
    last_end: str | None = None
    finished: int | None = None  # the index of the last sub-goal that ended
    ended = False

    def need(kind: str, row: dict[str, Any]) -> None:
        nonlocal expect
        if expect is not None and kind != expect:
            problems.append(
                f"{expect} expected before {kind} (at {row.get('request', row.get('at'))})"
            )
        expect = None

    for row in rows:
        if "config" in row:
            continue
        if "request" in row and row.get("role") in ("worker", "senior"):
            reason, failed = row.get("reason"), "error" in row
            if ended:
                problems.append(
                    f"model call at request {row['request']} after the episode ended"
                )
            if failed:
                out["died"] = True  # the episode died on this call
                break
            if row.get("cancelled"):
                out["cancelled"] = (
                    True  # the planner timeout ended the episode during this call
                )
                break
            if row["role"] == "senior":
                rnd, reads = (
                    int(row.get("planner_round") or 0),
                    int(row.get("reads") or 0),
                )
                out["planner_requests"] += 1
                if rnd > 0:
                    prev = last_senior or {}
                    if (
                        expect != "planner_continue"
                        or reason != prev.get("reason")
                        or rnd != int(prev.get("planner_round") or 0) + 1
                        or row.get("request") != int(prev.get("request") or -9) + 1
                    ):
                        problems.append(
                            f"senior request {row['request']}: planner round {rnd} does not continue a call"
                        )
                    expect = None
                elif reason == "hsp_plan":
                    need("hsp_plan", row)
                    if planned:
                        problems.append(
                            f"a second initial plan at request {row['request']}"
                        )
                    planned, round_attempt = True, 1
                    out["plans"] += 1
                elif reason == "hsp_replan":
                    need("hsp_replan", row)
                    round_attempt = 1
                    out["plans"] += 1
                if rnd == 0 and reason in ("hsp_plan", "hsp_replan"):
                    round_reads = 0
                if rnd == 0 and reason == "hsp_revise":
                    need("hsp_revise", row)
                    round_attempt += 1
                    if round_attempt > attempts:
                        problems.append(
                            f"revision {round_attempt} exceeds verify_attempts={attempts}"
                        )
                last_senior = row
                if reads:
                    round_reads += 1
                    out["read_rounds"] += 1
                    if round_reads > read_rounds:
                        problems.append(
                            f"read round {round_reads} exceeds planner_read_rounds={read_rounds}"
                        )
                    expect = "planner_continue"
                else:
                    expect = "verify"
                continue
            if reason == "hsp_observe":
                if planned:
                    problems.append(
                        f"observation turn at request {row['request']} after the plan"
                    )
                out["observe_turns"] += 1
                if out["observe_turns"] >= fallback:
                    problems.append(
                        f"{out['observe_turns']} executor turns before the plan (plan_fallback_request={fallback})"
                    )
                continue
            if expect == "plan_exhausted_or_more":
                expect = None  # the plan is done and the task succeeded: the executor finishes
            if expect is not None:
                need("worker", row)
            if not planned:
                problems.append(
                    f"executor turn at request {row['request']} before the plan"
                )
                continue
            if reason is None:
                if active is not None:
                    steps += 1
                    # While the task shows done the wrapper enforces no sub-goal limit.
                    if steps > limit and row["request"] not in (done_at or set()):
                        problems.append(
                            f"sub-goal {active}: executor step {steps} beyond subgoal_steps={limit}"
                        )
            elif reason in ("hsp_report", "hsp_noaction"):
                if active is None:
                    problems.append(
                        f"sub-goal report at request {row['request']} outside a sub-goal"
                    )
                expect = "subgoal_end"
            elif reason == "hsp_giveup":
                expect = "giveup"
            continue
        kind = row.get("hsp_plan")
        if kind is None:
            continue
        if kind == "verify":
            need("verify", row)
            if row.get("attempt") != round_attempt:
                problems.append(
                    f"verify attempt {row.get('attempt')} logged, replayed {round_attempt}"
                )
            last_verify_ok = bool(row.get("ok"))
            if not last_verify_ok:
                out["verify_failures"] += 1
                expect = "hsp_revise" if round_attempt < attempts else "subgoals"
            else:
                expect = "subgoals"
        elif kind == "subgoals":
            need("subgoals", row)
            verified = bool(row.get("verified"))
            if verified != bool(last_verify_ok):
                problems.append(
                    "subgoals marker's verified flag disagrees with the last verification"
                )
            if not verified:
                out["unverified_rounds"] += 1
            total, active, steps, finished = (
                len(row.get("subgoals") or []),
                None,
                0,
                None,
            )
            expect = "subgoal_start"
        elif kind == "subgoal_start":
            need("subgoal_start", row)
            index = row.get("index")
            want_index = (
                1 if finished is None or last_end != "achieved" else finished + 1
            )
            if index != want_index or row.get("of") != total:
                problems.append(
                    f"sub-goal start {index}/{row.get('of')}, replayed {want_index}/{total}"
                )
            active, steps = index, 0
            out["subgoals_started"] += 1
        elif kind == "subgoal_end":
            if expect in ("subgoal_end", "giveup"):
                expect = None
            elif expect is not None:
                need("subgoal_end", row)
            why = row.get("why")
            if active is None or row.get("index") != active:
                problems.append(
                    f"sub-goal end {row.get('index')} while sub-goal {active} runs"
                )
            if row.get("steps") != steps:
                problems.append(
                    f"sub-goal {active} ended after {row.get('steps')} steps, replayed {steps}"
                )
            from rpent.planner.hsp_plan import ENDINGS

            if why not in ENDINGS or why == "plan_exhausted":
                problems.append(f"sub-goal end reason {why!r}")
            if why == "step_limit" and (
                steps < limit or (steps > limit and not done_at)
            ):
                problems.append(
                    f"step_limit after {steps} steps (subgoal_steps={limit})"
                )
            if why == "stagnation" and int(row.get("unchanged") or 0) < stagnation:
                problems.append(
                    f"stagnation after {row.get('unchanged')} unchanged steps (stagnation_steps={stagnation})"
                )
            last_end, finished = why, active
            if why == "achieved":
                out["subgoals_achieved"] += 1
                if active == total:
                    expect, active = "plan_exhausted_or_more", None
            else:
                out["failures"][why] = out["failures"].get(why, 0) + 1
                expect = "replan_or_end"
            steps = 0
        elif kind == "plan_exhausted":
            if expect == "plan_exhausted_or_more":
                expect = None
            if last_end != "achieved" or finished != total:
                problems.append("plan_exhausted before the last sub-goal was achieved")
            out["failures"]["plan_exhausted"] = (
                out["failures"].get("plan_exhausted", 0) + 1
            )
            expect = "replan_or_end"
        elif kind == "replan_start":
            if expect != "replan_or_end":
                problems.append(
                    f"replan_start at {row.get('at')} without a failed sub-goal"
                )
            expect = "hsp_replan"
            out["replans"] += 1
            if row.get("replan") != out["replans"] or out["replans"] > max_replans:
                problems.append(
                    f"replan {row.get('replan')} (replayed {out['replans']}, max_replans={max_replans})"
                )
        elif kind == "end":
            if expect != "replan_or_end":
                problems.append(f"end at {row.get('at')} without a failed sub-goal")
            if out["replans"] != max_replans:
                problems.append(
                    f"the episode ended after {out['replans']} replans (max_replans={max_replans})"
                )
            expect, ended = None, True
            out["ended"] = row.get("why")
        elif kind == "giveup_passed":
            if not ended:
                problems.append("a give-up passed although replans were left")
            out["giveup_passed"] += 1
        if expect == "plan_exhausted_or_more" and kind not in (
            "subgoal_end",
            "plan_exhausted",
        ):
            expect = None
    ended_early = out["died"] or out.get("cancelled") or out.get("timed_out")
    if expect not in (None, "plan_exhausted_or_more") and not ended_early:
        problems.append(f"the log ends where {expect} was due")
    return problems


# ---------------------------------------------------------------------------
# BRACE
# ---------------------------------------------------------------------------


def _replay_brace(
    rows: list[dict[str, Any]], want: Mapping[str, Any], out: dict[str, Any]
) -> list[str]:
    from rpent.planner import brace

    p = want["params"]
    try:
        controller = brace.BraceController(brace.BraceHyperparams(**dict(p["hparams"])))
    except TypeError as exc:
        return [f"the controller hyperparameters {p['hparams']} do not rebuild: {exc}"]
    problems: list[str] = []
    out.update(
        decisions=0,
        planner_calls=0,
        by_mode={},
        by_trigger={},
        slo_violations=0,
        giveup_replans=0,
        giveup_passed=0,
        suppressed=0,
        observe_turns=0,
        planner_requests=0,
        read_rounds=0,
        died=False,
    )
    fallback, read_rounds = (
        int(p["plan_fallback_request"]),
        int(p["planner_read_rounds"]),
    )
    continuing: dict[str, Any] | None = (
        None  # the planner call whose next request is due
    )
    call_latency_s = 0.0
    call_reads = 0
    state = brace.BraceState()
    last_latency: float | None = None
    expect_senior: str | None = None
    expect_plan = False
    clock = False
    executor_steps = (
        0  # worker action turns since the clock (the controller step t of the next one)
    )
    periodic_ts: list[int] = []
    last_t = -1
    for row in rows:
        if "config" in row:
            continue
        if "request" in row and row.get("role") in ("worker", "senior"):
            reason, failed = row.get("reason"), "error" in row
            if failed:
                out["died"] = True  # the episode died on this call
                break
            if row.get("cancelled"):
                out["cancelled"] = (
                    True  # the planner timeout ended the episode during this call
                )
                break
            if row["role"] == "senior":
                rnd, reads = (
                    int(row.get("planner_round") or 0),
                    int(row.get("reads") or 0),
                )
                out["planner_requests"] += 1
                if rnd == 0:
                    if continuing is not None:
                        problems.append(
                            f"senior request {row['request']} starts a call while one continues"
                        )
                    if expect_senior is None:
                        problems.append(
                            f"senior request {row['request']} without a planner decision"
                        )
                    elif reason != expect_senior:
                        problems.append(
                            f"senior request {row['request']} reason {reason!r}, the decision's mode needs {expect_senior!r}"
                        )
                    call_latency_s, call_reads = 0.0, 0
                elif (
                    continuing is None
                    or reason != continuing.get("reason")
                    or rnd != int(continuing.get("planner_round") or 0) + 1
                    or row.get("request") != int(continuing.get("request") or -9) + 1
                ):
                    problems.append(
                        f"senior request {row['request']}: planner round {rnd} does not continue a call"
                    )
                expect_senior = None
                call_latency_s += float(row.get("latency_s") or 0.0)
                if reads:
                    call_reads += 1
                    out["read_rounds"] += 1
                    if call_reads > read_rounds:
                        problems.append(
                            f"read round {call_reads} exceeds planner_read_rounds={read_rounds}"
                        )
                    continuing = row
                    continue
                continuing = None
                last_latency = call_latency_s * 1000.0
                expect_plan = True
                continue
            if continuing is not None:
                problems.append(
                    f"worker request {row['request']} while a planner call reads files"
                )
                continuing = None
            if expect_senior is not None:
                problems.append(
                    f"worker request {row['request']} before the planner call its decision required"
                )
                expect_senior = None
            if reason == "brace_observe":
                if clock:
                    problems.append(
                        f"observation turn at request {row['request']} after the clock started"
                    )
                out["observe_turns"] += 1
                if out["observe_turns"] >= fallback:
                    problems.append(
                        f"{out['observe_turns']} executor turns before the clock (plan_fallback_request={fallback})"
                    )
                continue
            if not clock:
                problems.append(
                    f"executor turn at request {row['request']} before the clock started"
                )
            if reason is None:
                executor_steps += 1
            continue
        kind = row.get("brace")
        if kind is None:
            continue
        if kind == "clock":
            if clock:
                problems.append("the controller clock started twice")
            clock = True
        elif kind == "decision":
            t = int(row.get("t", -1))
            if t != executor_steps:
                problems.append(
                    f"decision at t={t}, but {executor_steps} executor steps were taken"
                )
            trigger, telemetry = row.get("trigger") or {}, row.get("telemetry") or {}
            before = row.get("state_before") or {}
            if before != dataclasses.asdict(state):
                problems.append(
                    f"decision at t={t}: state_before {before} is not the replayed state {dataclasses.asdict(state)}"
                )
            want_lat = last_latency
            got_lat = telemetry.get("lat_total_ms")
            if not (
                (got_lat is None and want_lat is None)
                or (
                    got_lat is not None
                    and want_lat is not None
                    and math.isclose(float(got_lat), want_lat, abs_tol=1e-6)
                )
            ):
                problems.append(
                    f"decision at t={t}: lat_total_ms {got_lat!r}, the last call took {want_lat!r}"
                )
            want_churn = bool(want_lat is not None and want_lat > float(p["slo_ms"]))
            if bool(telemetry.get("churn")) != want_churn:
                problems.append(
                    f"decision at t={t}: churn {telemetry.get('churn')!r}, replayed {want_churn}"
                )
            if trigger.get("periodic"):
                if t % int(p["replan_interval_steps"]) != 0 or t == last_t:
                    problems.append(
                        f"periodic trigger at t={t} (interval {p['replan_interval_steps']})"
                    )
                periodic_ts.append(t)
            if not (
                trigger.get("periodic")
                or trigger.get("deadlock")
                or "failure" in (trigger.get("types") or [])
            ):
                problems.append(f"decision at t={t} without a trigger")
            decision, new_state = controller.step(
                state=brace.BraceState(**before) if before else state,
                trigger=trigger,
                telemetry=telemetry,
                remaining_budget=int(p["token_budget"]),
                num_agents=1,
            )
            logged = row.get("decision") or {}
            replayed = dataclasses.asdict(decision)
            replayed["protected_blocks"] = list(replayed["protected_blocks"])
            logged = {
                **logged,
                "protected_blocks": list(logged.get("protected_blocks") or []),
            }
            if logged != replayed:
                diff = sorted(
                    k
                    for k in set(logged) | set(replayed)
                    if logged.get(k) != replayed.get(k)
                )
                problems.append(
                    f"decision at t={t} differs from the controller's in {diff}"
                )
            if row.get("state_after") != dataclasses.asdict(new_state):
                problems.append(
                    f"decision at t={t}: state_after is not the controller's"
                )
            state = new_state
            called = decision.mode in brace.PLANNER_MODES
            if bool(row.get("planner_called")) != called:
                problems.append(
                    f"decision at t={t}: planner_called {row.get('planner_called')} for mode {decision.mode}"
                )
            out["decisions"] += 1
            out["by_mode"][decision.mode] = out["by_mode"].get(decision.mode, 0) + 1
            ttype = str(row.get("trigger_type"))
            out["by_trigger"][ttype] = out["by_trigger"].get(ttype, 0) + 1
            if row.get("giveup"):
                out["giveup_replans"] += int(called)
            if called:
                expect_senior = brace.PLANNER_MODES[decision.mode]
                out["planner_calls"] += 1
            else:
                last_latency = 0.0
            last_t = t
        elif kind == "plan":
            if not expect_plan:
                problems.append(
                    f"plan marker at t={row.get('t')} without a planner call"
                )
            expect_plan = False
            if row.get("slo_violation"):
                out["slo_violations"] += 1
        elif kind == "giveup_passed":
            out["giveup_passed"] += 1
        elif kind == "suppressed":
            out["suppressed"] += 1
    ended_early = out["died"] or out.get("cancelled") or out.get("timed_out")
    if (expect_senior is not None or continuing is not None) and not ended_early:
        problems.append(
            "the log ends before the planner call the last decision required"
        )
    if clock:
        last_step = executor_steps - 1  # the t of the last executor turn
        due = (
            list(range(0, last_step + 1, int(p["replan_interval_steps"])))
            if last_step >= 0
            else []
        )
        missing = sorted(set(due) - set(periodic_ts))
        if missing:
            problems.append(f"no periodic trigger at t={missing[:8]}")
    return problems


# ---------------------------------------------------------------------------
# RouteLLM
# ---------------------------------------------------------------------------

#: The reasons of a RouteLLM episode's routed calls and router calls (``rpent.planner.routellm``),
#: and of the worker's call after a text-only routed senior reply.
ROUTELLM_ROUTED = "routed"
ROUTELLM_ROUTER = "router"
ROUTELLM_AFTER = "after_routed"


def _replay_routellm(
    rows: list[dict[str, Any]],
    out: dict[str, Any],
    want: Mapping[str, Any] | None = None,
) -> list[str]:
    problems: list[str] = []
    out.update(
        decisions=0,
        held=0,
        by_route={},
        router_calls=0,
        died=False,
        scores={},
        unparsable=0,
        router_errors=0,
        after_routed=0,
    )
    tau = (want or {}).get("tau")
    design = (want or {}).get("decision") == "llm_router_v1"
    decisions = {r.get("at"): r for r in rows if r.get("routellm") == "decision"}
    routed: dict[Any, list[dict[str, Any]]] = {}
    routers: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        if "request" not in row:
            continue
        if row.get("role") == "router":
            routers.setdefault(row["request"], []).append(row)
            out["router_calls"] += 1
        elif row.get("role") in ("worker", "senior"):
            routed.setdefault(row["request"], []).append(row)
            if "error" in row or row.get("cancelled"):
                out["died"] = True
    left = 0
    for n in sorted(k for k in decisions if isinstance(k, int)):
        d = decisions[n]
        fresh = bool(d.get("fresh"))
        if fresh != (left == 0):
            problems.append(
                f"request {n}: a {'fresh' if fresh else 'held'} decision with {left} held requests left"
            )
        if fresh:
            left = int(d.get("hold") or 0)
            out["decisions"] += 1
        else:
            out["held"] += 1
        left -= 1
        mine = routers.get(n, [])
        if len(mine) != (int(d.get("router_calls") or 0) if fresh else 0):
            problems.append(
                f"request {n}: {len(mine)} router rows, the decision counts {d.get('router_calls')!r}"
            )
        calls = routed.get(n, [])
        route = str(d.get("route"))
        shape = [(c.get("role"), c.get("reason")) for c in calls]
        ok_shape = shape == [(route, ROUTELLM_ROUTED)] or (
            route == "senior"
            and shape == [("senior", ROUTELLM_ROUTED), ("worker", ROUTELLM_AFTER)]
            and not (calls[0].get("tools") or [])
        )
        if not ok_shape and not (
            calls and ("error" in calls[-1] or calls[-1].get("cancelled"))
        ):
            problems.append(
                f"request {n}: routed calls {shape}, the decision routes {route!r}"
            )
        out["after_routed"] += sum(
            1 for c in calls if c.get("reason") == ROUTELLM_AFTER
        )
        out["by_route"][route] = out["by_route"].get(route, 0) + 1
        if design and fresh:
            info = d.get("info") or {}
            if n == 1:
                if route != "worker" or mine:
                    problems.append(
                        "request 1 must go to the worker without a router call"
                    )
            else:
                score, parse = info.get("score"), info.get("parse")
                if len(mine) != 1:
                    problems.append(
                        f"request {n}: {len(mine)} router calls, the design makes one"
                    )
                if info.get("tau") != tau:
                    problems.append(
                        f"request {n}: the decision's tau {info.get('tau')!r}, the arm's {tau!r}"
                    )
                if not isinstance(score, int) or not 1 <= score <= 5:
                    problems.append(f"request {n}: router score {score!r}")
                elif route != ("senior" if score >= int(tau or 99) else "worker"):
                    problems.append(
                        f"request {n}: score {score} with tau {tau} routes {route!r}"
                    )
                if parse == "error":
                    out["router_errors"] += 1
                    if score != 1 or not (mine and "error" in mine[0]):
                        problems.append(
                            f"request {n}: a router error must count as score 1 and log the error"
                        )
                elif parse == "unparsable":
                    out["unparsable"] += 1
                    if score != 1:
                        problems.append(
                            f"request {n}: an unparsable reply must count as score 1"
                        )
                elif parse == "ok":
                    if mine and mine[0].get("score") != score:
                        problems.append(
                            f"request {n}: the router row's score {mine[0].get('score')!r} != {score}"
                        )
                else:
                    problems.append(f"request {n}: router parse {parse!r}")
                key = str(score)
                out["scores"][key] = out["scores"].get(key, 0) + 1
    if stray := sorted(set(routed) - set(decisions), key=str):
        problems.append(f"routed calls at requests {stray[:8]} without a decision row")
    return problems
