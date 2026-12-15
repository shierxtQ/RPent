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

"""RouteLLM's calibration: the router inputs it rebuilds from transcripts are the live router's."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolReturnPart,
    UserPromptPart,
)

from rpent.planner import routellm
from rpent.planner.api_loop import _serialize_response, _serialize_tool_result
from scripts.ecc_robocasa import routellm_calibrate as CAL
from tests.unit_tests.rpent.planner.baselines.world import (
    AGENT_TOOLS,
    START,
    TASK,
    Scripted,
    World,
    drive,
    note_of,
    rows,
    tool_defs,
)


def transcript(messages):
    """The conversation as ``api_loop`` records it (user text, assistant turns, tool results)."""
    out = []
    for message in messages:
        if isinstance(message, ModelResponse):
            out.append(_serialize_response(message))
        elif isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    out.append(_serialize_tool_result(SimpleNamespace(part=part)))
                elif isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    out.append({"role": "user", "content": part.content})
    return out


def test_rebuilt_inputs_are_the_live_routers(tmp_path, monkeypatch):
    spec = tmp_path / "router.json"
    spec.write_text(
        json.dumps(
            {
                "decision": "llm_router_v1",
                "tau": 5,
                "prompt_sha256": routellm.router_template_sha256(),
            }
        )
    )
    monkeypatch.setenv(routellm.SPEC_ENV, str(spec))
    worker = Scripted(
        [
            START,
            "text:1",
            ("navigate_to", {"target": "counter"}),
            "text:2",
            [("move_to", {"xyz": [0.6, -0.9, 0.95]}), "view_env_state"],
            "text:1",
            ("rldx_skill", {"prompt": "pick the cucumber"}),
        ],
        name="qwen3.8-27b",
    )
    model = routellm.router_model(
        worker.model,
        Scripted([], name="gpt-6-astra").model,
        worker_settings={},
        senior_settings={},
        log_path=tmp_path / "escalation.jsonl",
        task=TASK,
    )
    messages, _ = drive(model, World(), 4, params=tool_defs(*AGENT_TOOLS))
    live = [
        note_of(seen)
        for seen in worker.seen
        if note_of(seen).startswith(routellm.ROUTER_PROMPT)
    ]
    assert len(live) == 3
    rebuilt = CAL.episode_contexts(transcript(messages), TASK)
    assert [c["message"] for c in rebuilt] == live
    assert [c["request"] for c in rebuilt] == [2, 3, 4]
    assert rebuilt[2]["view"]["action"].startswith('move_to({"xyz":[0.6,-0.9,0.95]})')
    assert rebuilt[0]["view"]["task_from"] == "task_language"


def test_round_robin_is_uniform_over_episodes_and_seeded():
    counts = {"a": 5, "b": 1, "c": 3, "d": 0}
    picks = CAL.round_robin(counts, 6, "s")
    assert picks == CAL.round_robin(counts, 6, "s")
    assert len(set(picks)) == 6
    per = {k: sum(1 for e, _ in picks if e == k) for k in counts}
    assert per["b"] == 1 and per["d"] == 0 and {per["a"], per["c"]} <= {2, 3}
    assert all(0 <= i < counts[e] for e, i in picks)
    assert len(CAL.round_robin(counts, 400, "s")) == 9


def _episode(root, task, rung, seed, *, assistant_turns, requests):
    try_dir = root / "tasks" / task / rung / "try1"
    try_dir.mkdir(parents=True)
    messages = [{"role": "user", "content": "start"}]
    for k in range(assistant_turns):
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"c{k}",
                        "name": "move_to",
                        "input": {"k": k},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "name": "move_to",
                "tool_call_id": f"c{k}",
                "content": json.dumps({"step": k + 1, "task_language": f"do {task}"}),
            }
        )
    doc = {
        "task_name": task,
        "split": "target",
        "seed": seed,
        "model": "openai-chat:qwen3.6-27b",
        "messages": messages,
    }
    (try_dir / f"transcript_{task}_target_s{seed}.json").write_text(json.dumps(doc))
    log = [{"config": {}}] + [
        {"request": r, "role": "worker"} for r in range(1, requests + 1)
    ]
    (try_dir / "escalation.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in log)
    )
    return try_dir


def test_contexts_sample_non_test_seeds_and_count_requests(tmp_path):
    run = tmp_path / "s2full_high"
    _episode(run, "OpenDrawer", "r1", 11, assistant_turns=4, requests=4)
    _episode(run, "OpenDrawer", "r2", 11, assistant_turns=0, requests=30)  # timed out
    _episode(run, "CloseFridge", "r1", 11, assistant_turns=3, requests=5)
    out = tmp_path / "contexts.jsonl"
    assert (
        CAL.main(
            [
                "contexts",
                "--run",
                str(run),
                "--seed",
                "11",
                "--n",
                "4",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    sampled = [json.loads(line) for line in out.read_text().splitlines()]
    meta = json.loads((tmp_path / "contexts.jsonl.meta.json").read_text())
    assert len(sampled) == 4 and {s["request"] for s in sampled} <= {2, 3, 4}
    assert {s["episode"].split("/")[1] for s in sampled} == {
        "OpenDrawer",
        "CloseFridge",
    }
    assert (meta["episodes"], meta["episodes_with_turns"], meta["routable_turns"]) == (
        3,
        2,
        5,
    )
    assert meta["requests_per_episode"]["all_episodes"]["mean"] == pytest.approx(13.0)
    assert meta["turns_per_episode_in_sample"] == {"2": 2}
    assert "do OpenDrawer" in next(
        s["message"] for s in sampled if "OpenDrawer" in s["episode"]
    )
    with pytest.raises(SystemExit, match="exists"):
        CAL.main(["contexts", "--run", str(run), "--seed", "11", "--out", str(out)])
    with pytest.raises(SystemExit, match="test seed"):
        CAL.main(
            [
                "contexts",
                "--run",
                str(run),
                "--seed",
                "2",
                "--out",
                str(tmp_path / "x.jsonl"),
            ]
        )
    with pytest.raises(SystemExit, match="the design's cap"):
        CAL.main(
            [
                "contexts",
                "--run",
                str(run),
                "--seed",
                "11",
                "--n",
                "401",
                "--out",
                str(tmp_path / "y.jsonl"),
            ]
        )
    liar = _episode(run, "CloseFridge", "r2", 11, assistant_turns=2, requests=2)
    doc = json.loads((liar / "transcript_CloseFridge_target_s11.json").read_text())
    doc["seed"] = 1
    (liar / "transcript_CloseFridge_target_s11.json").write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="seed 1"):
        CAL.main(
            [
                "contexts",
                "--run",
                str(run),
                "--seed",
                "11",
                "--out",
                str(tmp_path / "z.jsonl"),
            ]
        )


def test_summary_reports_every_tau_without_choosing_one():
    contexts = [
        {"id": i, "episode": f"tasks/T{i % 2}/r1/try1/t.json"} for i in range(1, 11)
    ]
    scores = [
        {
            "id": i,
            "score": s,
            "parse": p,
            "row": {"input_tokens": 1000, "output_tokens": 1, "latency_s": 0.5},
        }
        for i, s, p in zip(
            range(1, 11),
            [1, 1, 1, 1, 2, 2, 3, 4, 5, 1],
            ["ok"] * 8 + ["ok", "unparsable"],
        )
    ]
    meta = {
        "requests_per_episode": {"all_episodes": {"mean": 21.0}},
        "per_episode": {
            "tasks/T0/r1/try1/t.json": {"requests": 21},
            "tasks/T1/r1/try1/t.json": {"requests": 21},
        },
        "router_template_sha256": routellm.router_template_sha256(),
        **dict.fromkeys(
            (
                "run",
                "seed",
                "sample_seed",
                "episodes",
                "episodes_with_turns",
                "routable_turns",
                "turns_per_episode_in_sample",
                "worker_models",
            )
        ),
    }
    doc = CAL.summarize(contexts, scores, meta, [4.0])
    assert doc["histogram"] == {"1": 5, "2": 2, "3": 1, "4": 1, "5": 1}
    assert doc["counted_as_1"] == {"unparsable": 1, "error": 0}
    by_tau = {t["tau"]: t for t in doc["taus"]}
    assert [by_tau[t]["routed"] for t in (2, 3, 4, 5)] == [5, 3, 2, 1]
    assert by_tau[3]["share"] == pytest.approx(0.3)
    assert by_tau[3]["implied_gpt6_calls_per_episode"] == pytest.approx(0.3 * 20)
    assert doc["targets"][0]["share_of_routable"] == pytest.approx(4.0 / 20)
    assert doc["tau_chosen"] is None
    assert doc["usd_list_price"] == pytest.approx(
        10 * (1000 * 3 / 7.1 + 18 / 7.1) / 1e6
    )


class _FakeQwen(BaseHTTPRequestHandler):
    bodies: list = []

    def do_POST(self):  # noqa: N802 - http.server API
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)))
        _FakeQwen.bodies.append(body)
        reply = json.dumps(
            {
                "id": "x",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "3"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 1,
                    "total_tokens": 121,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            }
        ).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


def test_score_sends_the_live_router_request(tmp_path, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeQwen)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _FakeQwen.bodies = []
    message = routellm.router_message(
        task="Open the drawer.", turns=3, action="move_to({})", result="{}"
    )
    contexts = tmp_path / "contexts.jsonl"
    contexts.write_text(
        json.dumps(
            {
                "id": 1,
                "episode": "tasks/OpenDrawer/r1/try1/t.json",
                "task": "OpenDrawer",
                "turn": 3,
                "request": 4,
                "message": message,
                "message_sha256": "s",
            }
        )
        + "\n"
    )
    monkeypatch.setenv("FAKE_QWEN_KEY", "sk-test")
    monkeypatch.setenv("RPENT_API_RETRIES", "0")
    # build_router sets these and install_capture wraps the clients' send: restored after the test.
    monkeypatch.setenv("OPENAI_API_KEY", "unset")
    monkeypatch.setenv("OPENAI_BASE_URL", "unset")
    for name in ("httpx2", "httpx"):
        module = pytest.importorskip(name) if name == "httpx" else _optional(name)
        if module is not None:
            monkeypatch.setattr(module.AsyncClient, "send", module.AsyncClient.send)
    scores = tmp_path / "scores.jsonl"
    try:
        status = asyncio.run(
            CAL._score(
                SimpleNamespace(
                    contexts=str(contexts),
                    out=str(scores),
                    exchanges=str(tmp_path / "exchanges.jsonl"),
                    model="openai-chat:qwen3.8-27b",
                    base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                    key_var="FAKE_QWEN_KEY",
                    max_usd=10.0,
                    limit=0,
                )
            )
        )
    finally:
        server.shutdown()
    assert status == 0
    (body,) = _FakeQwen.bodies
    assert body["model"] == "qwen3.8-27b"
    assert body.get("max_tokens", body.get("max_completion_tokens")) == 4
    assert body["enable_thinking"] is False
    assert "tools" not in body
    assert body["messages"] == [{"role": "user", "content": message}]
    (record,) = rows(scores)
    assert (record["score"], record["parse"]) == (3, "ok")
    assert record["row"]["role"] == "router" and record["row"]["input_tokens"] == 120
    assert record["http"][0]["thinking_off"] is True
    # A second run skips the scored turn.
    assert (
        asyncio.run(
            CAL._score(
                SimpleNamespace(
                    **{
                        **vars(_ns(contexts, scores)),
                        "base_url": "http://127.0.0.1:9/v1",
                    }
                )
            )
        )
        == 0
    )
    assert len(rows(scores)) == 1


def _optional(name):
    try:
        return __import__(name)
    except ImportError:
        return None


def _ns(contexts, scores):
    return SimpleNamespace(
        contexts=str(contexts),
        out=str(scores),
        exchanges="",
        model="openai-chat:qwen3.8-27b",
        base_url="",
        key_var="FAKE_QWEN_KEY",
        max_usd=10.0,
        limit=0,
    )
