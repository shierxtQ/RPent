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

"""RouteLLM's threshold calibration (``llm_router_v1``, ROUTELLM_DESIGN.md): router scores on non-test turns.

Three subcommands, run in order:

``contexts``
    The router's input at every routable turn (request 2 onward: request 1 always
    goes to the worker) of a Stage-2 search run's episode transcripts, built by
    the router's own code (:func:`rpent.planner.routellm.router_view` and
    :func:`~rpent.planner.routellm.router_message`) on the transcript turned back
    into the conversation, and a sample of at most 400 of them, uniform over
    episodes (seeded round robin: every episode gives one turn per round, its
    turns in a seeded random order, until the sample is full). Refuses the test
    seeds 1-3 and checks every transcript's own seed. Also records each
    episode's request count from its ``escalation.jsonl`` (the calibration logs'
    requests per episode; a timed-out episode's transcript holds only its first
    message, so it gives no turn but still counts here).
``score``
    One router call per sampled turn, through the router's own call
    (:func:`~rpent.planner.routellm.router_score`) on a router wrapper built from
    the harness's worker construction (``build_api_model`` with
    ``prompt_cache_from_env`` and ``retry_from_env``, as ``build_planner``) and
    the escalation's worker settings (Qwen's thinking off at effort ``none``),
    so the request is the live router's: the message, ``max_tokens`` 4, thinking
    off, no tools. Every HTTP exchange is recorded (request body without
    headers, status, usage, reasoning fields); a reply with reasoning stops the
    calibration, as does an HTTP 401/402/403 or a quota error, or the next call
    passing ``--max-usd`` at list price. Resumable: scored turns are skipped.
``summary``
    The score histogram (the unparsable replies and errors counted as 1, and
    separately) and, for every tau in 2..5, the GPT-6 share of the calibration
    turns (score >= tau) and the implied GPT-6 calls per episode, with the
    arithmetic. It chooses no tau: the design's target (the final Ours row's
    GPT-6 calls per episode) is not final.

The credential is read only from the environment (the caller sources the
credentials file by path) and never written.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pydantic_ai.messages import (  # noqa: E402
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from rpent.planner import routellm as R  # noqa: E402

#: Seeds the final test scores: never read here.
TEST_SEEDS = (1, 2, 3)
#: Runs this calibration must never read (Run B).
FORBIDDEN = ("ft_spec_runB",)
#: The design's sample cap.
MAX_TURNS = 400
#: List price, USD per million tokens (``common.DEFAULTS["pricing"]``, the worker's).
WORKER_INPUT_PER_MTOK = 3 / 7.1
WORKER_OUTPUT_PER_MTOK = 18 / 7.1
#: Errors that stop the calibration at once (credentials or quota).
STOP_ERROR = re.compile(r"status_code: 40[123]|\b40[123]\b|insufficient_quota", re.I)
TRANSCRIPT = re.compile(
    r"^transcript_(?P<task>[A-Za-z0-9]+)_(?P<split>[a-z_]+)_s(?P<seed>\d+)\.json$"
)


# -- contexts -----------------------------------------------------------------------------------


def transcript_messages(messages: Sequence[Mapping[str, Any]]) -> list[ModelMessage]:
    """An episode transcript (``api_loop``'s messages) as the conversation's model messages.

    A ``user`` message is a request with its text, an ``assistant`` message a
    response with its text and tool calls, a ``tool`` message a request with
    one tool return (the transcript's text, which is the return's content as
    :func:`rpent.planner.routellm.result_text` renders it). Images and thinking
    are not in the transcript, and the router does not see them.
    """
    out: list[ModelMessage] = []
    for message in messages:
        role = message.get("role")
        if role == "user":
            out.append(
                ModelRequest(parts=[UserPromptPart(str(message.get("content") or ""))])
            )
        elif role == "assistant":
            parts: list[Any] = []
            for block in message.get("content") or []:
                if block.get("type") == "text":
                    parts.append(TextPart(block.get("text") or ""))
                elif block.get("type") == "tool_use":
                    parts.append(
                        ToolCallPart(
                            tool_name=block.get("name") or "",
                            args=block.get("input") or {},
                            tool_call_id=block.get("id") or "",
                        )
                    )
            out.append(ModelResponse(parts=parts))
        elif role == "tool":
            out.append(
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name=message.get("name") or "",
                            content=message.get("content") or "",
                            tool_call_id=message.get("tool_call_id") or "",
                        )
                    ]
                )
            )
        else:
            raise ValueError(f"unknown transcript role {role!r}")
    return out


def episode_contexts(
    messages: Sequence[Mapping[str, Any]], fallback_task: str
) -> list[dict[str, Any]]:
    """The router's view and message before every assistant turn after the first.

    Before the agent's request ``r`` (r >= 2) the conversation holds everything
    before the transcript's ``r``-th assistant message, and ``r - 1`` turns
    have been made: the live router's ``turns``.
    """
    converted = transcript_messages(messages)
    starts = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    out = []
    for turn, index in enumerate(starts):
        if turn == 0:
            continue  # request 1: no router call
        view = R.router_view(converted[:index], fallback_task)
        text = R.router_message(turns=turn, **view)
        out.append(
            {
                "turn": turn,
                "request": turn + 1,
                "message": text,
                "message_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "view": {
                    "task": view["task"],
                    "task_from": "task_language"
                    if view["task"] != fallback_task
                    else "task_name",
                    "action": view["action"],
                    "result_chars": len(view["result"]),
                    "result_cut": len(view["result"]) > R.ROUTER_RESULT_CHARS,
                },
            }
        )
    return out


def episode_requests(escalation: Path) -> int | None:
    """The agent's request count in an ``escalation.jsonl``: its highest worker or senior ``request``."""
    try:
        lines = escalation.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    best = None
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row.get("request"), int) and row.get("role") in (
            "worker",
            "senior",
        ):
            best = row["request"] if best is None else max(best, row["request"])
    return best


def round_robin(counts: Mapping[str, int], n: int, seed: str) -> list[tuple[str, int]]:
    """``n`` (episode, turn index) picks, uniform over episodes: one per episode per round.

    The episode order and each episode's turn order are shuffled with one
    ``random.Random(seed)``; a round visits the episodes in that order and takes
    each one's next turn, skipping exhausted episodes, until ``n`` are taken.
    """
    rng = random.Random(seed)
    episodes = sorted(k for k, c in counts.items() if c > 0)
    rng.shuffle(episodes)
    orders = {}
    for key in episodes:
        order = list(range(counts[key]))
        rng.shuffle(order)
        orders[key] = order
    picks: list[tuple[str, int]] = []
    depth = 0
    while len(picks) < n and any(len(orders[k]) > depth for k in episodes):
        for key in episodes:
            if len(picks) >= n:
                break
            if len(orders[key]) > depth:
                picks.append((key, orders[key][depth]))
        depth += 1
    return picks


def cmd_contexts(args: argparse.Namespace) -> int:
    run = Path(args.run).resolve()
    if args.seed in TEST_SEEDS:
        raise SystemExit(
            f"seed {args.seed} is a test seed: the calibration reads non-test seeds only"
        )
    if any(part in str(run) for part in FORBIDDEN):
        raise SystemExit(f"{run} is a run this calibration must never read")
    if not 1 <= args.n <= MAX_TURNS:
        raise SystemExit(f"--n must be 1..{MAX_TURNS} (the design's cap)")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: the sample is written once")
    files = sorted((run / "tasks").glob(f"*/*/try*/transcript_*_s{args.seed}.json"))
    if not files:
        raise SystemExit(f"no seed-{args.seed} transcripts under {run}/tasks")
    episodes: dict[str, dict[str, Any]] = {}
    requests_all: list[int] = []
    for path in files:
        match = TRANSCRIPT.match(path.name)
        if match is None or int(match["seed"]) != args.seed:
            raise SystemExit(f"{path.name}: not a seed-{args.seed} transcript name")
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("seed") != args.seed or doc.get("task_name") != match["task"]:
            raise SystemExit(
                f"{path}: the transcript says seed {doc.get('seed')!r}, task {doc.get('task_name')!r}"
            )
        rel = path.relative_to(run).as_posix()
        requests = episode_requests(path.parent / "escalation.jsonl")
        if requests is None:
            raise SystemExit(
                f"{path.parent}: no escalation.jsonl requests (the calibration logs' requests per episode)"
            )
        requests_all.append(requests)
        contexts = episode_contexts(doc["messages"], doc["task_name"])
        episodes[rel] = {
            "task": doc["task_name"],
            "split": doc.get("split"),
            "model": doc.get("model"),
            "requests": requests,
            "assistant_turns": sum(
                1 for m in doc["messages"] if m.get("role") == "assistant"
            ),
            "contexts": contexts,
        }
    picks = round_robin(
        {k: len(v["contexts"]) for k, v in episodes.items()},
        args.n,
        f"routellm-calibration:{args.sample_seed}",
    )
    rows = []
    for k, (episode, index) in enumerate(picks, start=1):
        ep = episodes[episode]
        ctx = ep["contexts"][index]
        rows.append(
            {
                "id": k,
                "episode": episode,
                "task": ep["task"],
                "split": ep["split"],
                "episode_requests": ep["requests"],
                **ctx,
            }
        )
    with_turns = [e for e in episodes.values() if e["contexts"]]
    meta = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": str(run),
        "seed": args.seed,
        "sample_seed": args.sample_seed,
        "n": len(rows),
        "router_template_sha256": R.router_template_sha256(),
        "code": str(REPO_ROOT),
        "episodes": len(episodes),
        "episodes_with_turns": len(with_turns),
        "episodes_without_turns": len(episodes) - len(with_turns),
        "routable_turns": sum(len(e["contexts"]) for e in episodes.values()),
        "turns_per_episode_in_sample": dict(
            sorted(Counter(Counter(e for e, _ in picks).values()).items())
        ),
        "worker_models": dict(Counter(e["model"] for e in episodes.values())),
        "requests_per_episode": {
            "all_episodes": _stats(requests_all),
            "episodes_with_turns": _stats([e["requests"] for e in with_turns]),
        },
        "per_episode": {
            k: {kk: v[kk] for kk in ("task", "split", "requests", "assistant_turns")}
            | {"turns": len(v["contexts"])}
            for k, v in sorted(episodes.items())
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    Path(f"{out}.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"{len(rows)} turns from {len(with_turns)} of {len(episodes)} seed-{args.seed} episodes "
        f"({meta['routable_turns']} routable turns); requests/episode {meta['requests_per_episode']['all_episodes']['mean']:.2f} "
        f"over all {len(episodes)}; {out}"
    )
    return 0


def _stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "sum": sum(values),
    }


# -- score --------------------------------------------------------------------------------------

EXCHANGES: list[dict[str, Any]] = []


def install_capture() -> list[str]:
    """Record every HTTP exchange of the SDK's client (``httpx2`` and ``httpx``), unchanged."""
    patched = []
    for name in ("httpx2", "httpx"):
        try:
            module = __import__(name)
        except ImportError:
            continue
        cls = module.AsyncClient
        original = cls.send
        if getattr(original, "_routellm_capture", False):
            patched.append(name)  # already recording
            continue

        async def send(self, request, *a, _original=original, **kw):
            rec: dict[str, Any] = {"url": str(request.url)}
            try:
                rec["body"] = json.loads(request.content or b"null")
            except ValueError as exc:
                rec["body_error"] = repr(exc)
            started = time.monotonic()
            try:
                response = await _original(self, request, *a, **kw)
            except BaseException as exc:
                rec.update(
                    latency_s=round(time.monotonic() - started, 3),
                    transport_error=f"{type(exc).__name__}: {exc}"[:600],
                )
                EXCHANGES.append(rec)
                raise
            await response.aread()
            rec.update(
                latency_s=round(time.monotonic() - started, 3),
                status=response.status_code,
            )
            try:
                rec["response"] = response.json()
            except ValueError:
                rec["response_text"] = response.text[:2000]
            EXCHANGES.append(rec)
            return response

        send._routellm_capture = True  # type: ignore[attr-defined]
        cls.send = send
        patched.append(name)
    return patched


def exchange_verdict(rec: Mapping[str, Any]) -> dict[str, Any]:
    """What one exchange shows about thinking: the request's switch and cap, the reply's reasoning."""
    body = rec.get("body") if isinstance(rec.get("body"), dict) else {}
    resp = rec.get("response") if isinstance(rec.get("response"), dict) else {}
    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
    details = (
        usage.get("completion_tokens_details")
        if isinstance(usage.get("completion_tokens_details"), dict)
        else {}
    )
    choice = (
        (resp.get("choices") or [{}])[0]
        if isinstance(resp.get("choices"), list)
        else {}
    )
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    fields = {}
    for name in ("reasoning_content", "reasoning"):
        if name in message:
            value = message[name]
            fields[name] = (
                "empty" if value in (None, "") else f"{len(str(value))} chars"
            )
    reasoning = details.get("reasoning_tokens", "absent") if details else "absent"
    content = str(message.get("content") or "")
    return {
        "status": rec.get("status"),
        "model": body.get("model"),
        "max_tokens": body.get("max_tokens", body.get("max_completion_tokens")),
        "enable_thinking": body.get("enable_thinking"),
        "tools_sent": len(body.get("tools") or []),
        "messages_sent": len(body.get("messages") or []),
        "reasoning_tokens": reasoning,
        "reasoning_fields": fields or "absent",
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "thinking_off": rec.get("status") == 200
        and body.get("enable_thinking") is False
        and reasoning in (0, "absent")
        and all(v == "empty" for v in fields.values())
        and "<think>" not in content,
    }


class _NoSenior:
    """The calibration's senior: never called (only router calls are made)."""

    model_name = "none (calibration: router calls only)"

    async def request(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the calibration makes router calls only")


def build_router(model_id: str, base_url: str, key_var: str) -> Any:
    """A router wrapper on the harness's worker (as ``build_planner`` and ``escalation_from_env`` build it)."""
    key = os.environ.get(key_var)
    if not key:
        raise SystemExit(
            f"{key_var} is not set (source the credentials file by path first)"
        )
    os.environ["OPENAI_API_KEY"] = key
    os.environ["OPENAI_BASE_URL"] = base_url
    import rpent
    from rpent.planner.base import build_api_model
    from rpent.planner.escalation import worker_settings_for
    from rpent.planner.prompt_cache import prompt_cache_from_env
    from rpent.planner.retry import retry_from_env

    origin = os.path.realpath(rpent.__file__)
    if not origin.startswith(str(REPO_ROOT) + os.sep):
        raise SystemExit(f"rpent resolves to {origin}, not this code copy {REPO_ROOT}")
    worker = retry_from_env(prompt_cache_from_env(build_api_model(model_id, None)))
    return _CalibrationRouter(
        worker,
        _NoSenior(),  # type: ignore[arg-type]
        decide=R.placeholder_decision,
        decision="calibration",
        spec_sha256=None,
        worker_settings=worker_settings_for(worker, "none"),
        log_path=None,
        decision_config={"prompt_sha256": R.router_template_sha256()},
    )


class _CalibrationRouter(R.RouterModel):
    """The router wrapper, with its rows kept in memory (the calibration writes them with the turn)."""

    rows: list[dict[str, Any]]

    def _log(self, row: dict[str, Any]) -> None:
        self.__dict__.setdefault("rows", []).append(row)


def _cost(row: Mapping[str, Any]) -> float:
    return (
        (row.get("input_tokens") or 0) * WORKER_INPUT_PER_MTOK
        + (row.get("output_tokens") or 0) * WORKER_OUTPUT_PER_MTOK
    ) / 1e6


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def _score(args: argparse.Namespace) -> int:
    contexts = _read_jsonl(Path(args.contexts))
    if not contexts or len(contexts) > MAX_TURNS:
        raise SystemExit(f"{args.contexts}: {len(contexts)} turns (1..{MAX_TURNS})")
    out = Path(args.out)
    done = {r["id"]: r for r in _read_jsonl(out)}
    spent = sum(_cost(r.get("row") or {}) for r in done.values())
    todo = [c for c in contexts if c["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    patched = install_capture()
    if not patched:
        raise SystemExit("no HTTP client to record (httpx2 / httpx)")
    router = build_router(args.model, args.base_url, args.key_var)
    config = router.rows.pop(0)["config"]
    if config["prompt_sha256"] != R.router_template_sha256():
        raise SystemExit("the router template changed under the calibration")
    print(
        f"scoring {len(todo)} of {len(contexts)} turns ({len(done)} done, ${spent:.4f} so far); worker "
        f"{config['worker']}; settings {router.worker_settings}; capture {patched}",
        flush=True,
    )
    status = 0
    for ctx in todo:
        bound = (
            len(ctx["message"]) * WORKER_INPUT_PER_MTOK
            + R.ROUTER_MAX_TOKENS * WORKER_OUTPUT_PER_MTOK
        ) / 1e6
        if spent + bound > args.max_usd:
            print(
                f"stop: the next call could pass --max-usd {args.max_usd} (${spent:.4f} spent)",
                flush=True,
            )
            status = 5
            break
        router.task = ctx["task"]
        before = len(EXCHANGES)
        rc = R.RouterContext(
            router,
            [],
            None,
            R.ModelRequestParameters(allow_text_output=True),
            ctx["request"],
        )
        info = await R.router_score(rc, ctx["message"])
        rows = router.rows
        router.rows = []
        exchanges = EXCHANGES[before:]
        verdicts = [exchange_verdict(e) for e in exchanges]
        row = rows[-1] if rows else {}
        spent += _cost(row)
        record = {
            "id": ctx["id"],
            "episode": ctx["episode"],
            "turn": ctx["turn"],
            "message_sha256": ctx["message_sha256"],
            "score": info["score"],
            "parse": info["parse"],
            "reply": info["reply"],
            "error": info.get("error"),
            "row": row,
            "http": verdicts,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if args.exchanges:
            with open(args.exchanges, "a", encoding="utf-8") as fh:
                for e in exchanges:
                    fh.write(
                        json.dumps({"id": ctx["id"], **e}, ensure_ascii=False) + "\n"
                    )
        last = verdicts[-1] if verdicts else {}
        print(
            f"#{ctx['id']} {ctx['episode'].split('/')[1]} turn {ctx['turn']}: score {info['score']} ({info['parse']}) "
            f"reply {info['reply']!r} http {[v.get('status') for v in verdicts]} reasoning {last.get('reasoning_tokens')} "
            f"{row.get('latency_s')} s ${spent:.4f}",
            flush=True,
        )
        if info["parse"] == R.ROUTER_ERROR and STOP_ERROR.search(
            info.get("error") or ""
        ):
            print(
                f"stop: a credentials or quota error: {info['error'][:300]}", flush=True
            )
            status = 3
            break
        if not verdicts or not all(
            v["thinking_off"] or v["status"] != 200 for v in verdicts
        ):
            print(
                f"stop: thinking is not off on turn #{ctx['id']} (or no exchange was recorded): {verdicts}",
                flush=True,
            )
            status = 4
            break
    print(
        f"spent ${spent:.4f} at list price; {len(_read_jsonl(out))} of {len(contexts)} turns scored",
        flush=True,
    )
    return status


def cmd_score(args: argparse.Namespace) -> int:
    return asyncio.run(_score(args))


# -- summary ------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """The 95% Wilson interval of a proportion ``k / n``."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(
    contexts: Sequence[Mapping[str, Any]],
    scores: Iterable[Mapping[str, Any]],
    meta: Mapping[str, Any],
    targets: Sequence[float],
) -> dict[str, Any]:
    """The histogram and the per-tau shares and implied calls (no tau chosen)."""
    by_id = {s["id"]: s for s in scores}
    rows = [by_id[c["id"]] for c in contexts if c["id"] in by_id]
    n = len(rows)
    hist = Counter(r["score"] for r in rows)
    parse = Counter(r["parse"] for r in rows)
    requests = meta["requests_per_episode"]["all_episodes"]["mean"]
    routable = requests - 1  # request 1 always goes to the worker
    by_episode: dict[str, list[int]] = {}
    for c in contexts:
        if c["id"] in by_id:
            by_episode.setdefault(c["episode"], []).append(by_id[c["id"]]["score"])
    ep_requests = {k: v["requests"] for k, v in meta["per_episode"].items()}
    taus = []
    for tau in R.ROUTER_TAUS:
        k = sum(1 for r in rows if r["score"] >= tau)
        share = k / n if n else math.nan
        low, high = wilson(k, n)
        # Per episode: its sampled share times its own routable requests (episodes with turns only).
        per_ep = [
            sum(s >= tau for s in v) / len(v) * (ep_requests[e] - 1)
            for e, v in by_episode.items()
        ]
        taus.append(
            {
                "tau": tau,
                "routed": k,
                "share": share,
                "share_ci95": [low, high],
                "implied_gpt6_calls_per_episode": share * routable,
                "implied_ci95": [low * routable, high * routable],
                "implied_episode_weighted": statistics.mean(per_ep)
                if per_ep
                else math.nan,
                "arithmetic": f"{k}/{n} = {share:.4f}; x ({requests:.3f} - 1) = {share * routable:.3f} calls/ep",
            }
        )
    rows_tokens = [r.get("row") or {} for r in rows]
    latencies = [
        x["latency_s"]
        for x in rows_tokens
        if isinstance(x.get("latency_s"), (int, float))
    ]
    verdicts = [v for r in rows for v in r.get("http") or []]
    return {
        "n": n,
        "of": len(contexts),
        "histogram": {str(s): hist.get(s, 0) for s in range(1, 6)},
        "parse": dict(parse),
        "counted_as_1": {
            "unparsable": parse.get(R.UNPARSABLE, 0),
            "error": parse.get(R.ROUTER_ERROR, 0),
        },
        "requests_per_episode": requests,
        "routable_requests_per_episode": routable,
        "taus": taus,
        "targets": [
            {
                "gpt6_calls_per_episode": t,
                "share_of_routable": t / routable,
                "share_of_all_requests": t / requests,
            }
            for t in targets
        ],
        "router_latency_s": _stats(latencies)
        | (
            {"p95": sorted(latencies)[int(0.95 * (len(latencies) - 1))]}
            if latencies
            else {}
        ),
        "tokens": {
            "input": _stats([x.get("input_tokens") or 0 for x in rows_tokens]),
            "output": _stats([x.get("output_tokens") or 0 for x in rows_tokens]),
        },
        "usd_list_price": sum(_cost(x) for x in rows_tokens),
        "http": {
            "exchanges": len(verdicts),
            "status": dict(Counter(str(v.get("status")) for v in verdicts)),
            "thinking_off": sum(1 for v in verdicts if v.get("thinking_off")),
            "reasoning_tokens": dict(
                Counter(str(v.get("reasoning_tokens")) for v in verdicts)
            ),
            "max_tokens": dict(Counter(str(v.get("max_tokens")) for v in verdicts)),
            "enable_thinking": dict(
                Counter(str(v.get("enable_thinking")) for v in verdicts)
            ),
            "tools_sent": dict(Counter(str(v.get("tools_sent")) for v in verdicts)),
            "finish_reason": dict(
                Counter(str(v.get("finish_reason")) for v in verdicts)
            ),
        },
        "tau_chosen": None,
        "router_template_sha256": meta.get("router_template_sha256"),
        "contexts": {
            k: meta[k]
            for k in (
                "run",
                "seed",
                "sample_seed",
                "episodes",
                "episodes_with_turns",
                "routable_turns",
                "turns_per_episode_in_sample",
                "worker_models",
            )
        },
    }


def cmd_summary(args: argparse.Namespace) -> int:
    contexts = _read_jsonl(Path(args.contexts))
    meta = json.loads(Path(f"{args.contexts}.meta.json").read_text(encoding="utf-8"))
    doc = summarize(
        contexts,
        _read_jsonl(Path(args.scores)),
        meta,
        [float(t) for t in args.targets.split(",") if t],
    )
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(
        f"{doc['n']} of {doc['of']} turns scored; histogram {doc['histogram']}; counted as 1 {doc['counted_as_1']}; "
        f"requests/ep {doc['requests_per_episode']:.3f}"
    )
    for t in doc["taus"]:
        print(
            f"  tau {t['tau']}: share {t['share']:.4f} [{t['share_ci95'][0]:.3f}, {t['share_ci95'][1]:.3f}], "
            f"implied {t['implied_gpt6_calls_per_episode']:.2f} GPT-6 calls/ep (episode-weighted "
            f"{t['implied_episode_weighted']:.2f})"
        )
    for t in doc["targets"]:
        print(
            f"  target {t['gpt6_calls_per_episode']} calls/ep = share {t['share_of_routable']:.4f} of routable requests"
        )
    print(
        f"  ${doc['usd_list_price']:.4f}; thinking off on {doc['http']['thinking_off']} of {doc['http']['exchanges']} exchanges; "
        f"no tau chosen; {args.out}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("contexts", help="build and sample the router's inputs")
    c.add_argument(
        "--run", required=True, help="a Stage-2 search run root (its tasks/ folder)"
    )
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--n", type=int, default=MAX_TURNS)
    c.add_argument("--sample-seed", type=int, default=0)
    c.add_argument("--out", required=True)
    s = sub.add_parser("score", help="one router call per sampled turn")
    s.add_argument("--contexts", required=True)
    s.add_argument("--out", required=True)
    s.add_argument(
        "--exchanges",
        default="",
        help="also write every HTTP exchange (bodies, no headers) here",
    )
    s.add_argument("--model", required=True)
    s.add_argument("--base-url", required=True)
    s.add_argument("--key-var", default="INFINI_API_KEY")
    s.add_argument("--max-usd", type=float, default=10.0)
    s.add_argument(
        "--limit",
        type=int,
        default=0,
        help="score at most this many of the unscored turns",
    )
    m = sub.add_parser("summary", help="the histogram and the per-tau table")
    m.add_argument("--contexts", required=True)
    m.add_argument("--scores", required=True)
    m.add_argument("--targets", default="3.96,9.4")
    m.add_argument("--out", required=True)
    args = p.parse_args(argv)
    return {"contexts": cmd_contexts, "score": cmd_score, "summary": cmd_summary}[
        args.cmd
    ](args)


if __name__ == "__main__":
    sys.exit(main())
