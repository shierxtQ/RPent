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

"""The Qwen API-wait rule (``RPENT_QWEN_WAIT=1``): off by default, and with it on a long Qwen
wait no longer ends a run while a long GPT-6 call still counts. Fake models only, no network."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from rpent.planner import timing
from rpent.planner.retry import RetryingModel
from rpent.planner.timing import (
    QWEN_WAIT_SUPPRESSED,
    WALL_CAP_MARKER,
    ActiveClock,
    WallCapReached,
    exclude_qwen_wait,
    instrument_qwen_model,
    qwen_wait_batch,
    run_with_active_timeout,
)
from tests.unit_tests.rpent.planner.test_api_contracts import FakeToolkit, RecordingSink

MESSAGES = [ModelRequest.user_text_prompt("hi")]
OLD_STATS_KEYS = {
    "elapsed_s",
    "active_elapsed_s",
    "excluded_wait_s",
    "perception_wait_s",
    "api_retry_wait_s",
    "resource_timing",
}
USAGE = RequestUsage(input_tokens=2000, cache_read_tokens=1000, output_tokens=50)
#: F = a + b*U + c*C + d*O/100 for USAGE (U = 1 k uncached, C = 1 k cached, O = 50): 0.01 + 0.02 + 0.01 + 0.005 = 0.045 s
COEF = "0.01,0.02,0.01,0.01"
F_USAGE = 0.045


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    for name in (
        timing.QWEN_WAIT_ENV,
        timing.QWEN_WAIT_F_ENV,
        timing.QWEN_WAIT_WALL_FACTOR_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    timing.reset_qwen_wait()
    yield
    timing.reset_qwen_wait()


def _on(
    monkeypatch: pytest.MonkeyPatch, coef: str = COEF, factor: str | None = None
) -> None:
    monkeypatch.setenv(timing.QWEN_WAIT_ENV, "1")
    monkeypatch.setenv(timing.QWEN_WAIT_F_ENV, coef)
    if factor is not None:
        monkeypatch.setenv(timing.QWEN_WAIT_WALL_FACTOR_ENV, factor)


def _slow(name: str, delay_s: float, *, fail_first: int = 0, tool: bool = False):
    """A FunctionModel named ``name`` whose every request takes ``delay_s`` (the first ``fail_first`` raise 429)."""
    calls = {"n": 0}

    async def function(messages: list[Any], info: Any) -> ModelResponse:
        del info
        calls["n"] += 1
        await asyncio.sleep(delay_s)
        if calls["n"] <= fail_first:
            raise ModelHTTPError(429, name, {"message": "quota"})
        done = any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts)
        if tool and not done:
            return ModelResponse(
                parts=[ToolCallPart("ping", {}, f"call-{calls['n']}")], usage=USAGE
            )
        return ModelResponse(parts=[TextPart("done")], usage=USAGE)

    return FunctionModel(function, model_name=name), calls


def _rows(path, kind: str = "qwen") -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    return [r for r in rows if kind is None or r["kind"] == kind]


def _agent(model: Any) -> Agent:
    agent = Agent(model)

    @agent.tool_plain
    def ping() -> str:
        return "pong"

    return agent


# -- off by default -------------------------------------------------------------------------------


def test_off_by_default_nothing_changes() -> None:
    model, _ = _slow("qwen3.8-27b", 0.0)
    assert instrument_qwen_model(model) is model
    assert "request" not in vars(model) and not hasattr(model, "_rpent_qwen_wait")
    assert not timing.qwen_wait_enabled() and timing.qwen_wall_cap_s(10) is None
    assert set(ActiveClock(toolkit=object()).stats()) == OLD_STATS_KEYS


def test_off_by_default_a_long_qwen_call_still_times_out() -> None:
    model, _ = _slow("qwen3.8-27b", 0.6, tool=True)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(
            run_with_active_timeout(
                _agent(RetryingModel(instrument_qwen_model(model))).run("go"),
                timeout_s=0.3,
                toolkit=object(),
            )
        )


def test_build_api_model_is_untouched_when_off(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ALL_PROXY",
        "all_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    from rpent.planner.base import build_api_model

    model = build_api_model(
        "openai-chat:qwen3.8-27b", "http://localhost:1/v1", api_key="test"
    )
    assert "request" not in vars(model) and not hasattr(model, "_rpent_qwen_wait")


# -- on: who is timed ---------------------------------------------------------------------------------


def test_only_qwen_models_are_instrumented_and_their_type_and_settings_stay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "ALL_PROXY",
        "all_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    _on(monkeypatch)
    from pydantic_ai.models.openai import OpenAIChatModel

    from rpent.planner.api_loop import _build_model_settings
    from rpent.planner.base import build_api_model

    gpt6 = build_api_model(
        "openai:gpt-6-astra", "http://localhost:1/v1", api_key="test"
    )  # GPT-6 alone: untouched
    assert (
        "request" not in vars(gpt6)
        and not hasattr(gpt6, "_rpent_qwen_wait")
        and not timing.qwen_wait_enabled()
    )
    qwen = build_api_model(
        "openai-chat:qwen3.8-27b", "http://localhost:1/v1", api_key="test"
    )
    senior = build_api_model(
        "openai:gpt-6-astra", "http://localhost:1/v1", api_key="test"
    )  # a hybrid's senior: logged only
    assert type(qwen) is OpenAIChatModel and getattr(qwen, "_rpent_qwen_wait", False)
    assert getattr(senior, "_rpent_request_clock", False) and not hasattr(
        senior, "_rpent_qwen_wait"
    )
    # the thinking switch still reaches the hooked model through the retry wrapper
    assert _build_model_settings(RetryingModel(qwen), 64, "none")["extra_body"] == {
        "enable_thinking": False
    }
    assert instrument_qwen_model(qwen) is qwen  # once


def test_a_bad_f_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    model, _ = _slow("qwen3.8-27b", 0.0)
    for coef in ("", "1,2,3", "1,2,3,x", "1,2,3,-1"):
        _on(monkeypatch, coef)
        with pytest.raises(ValueError, match=timing.QWEN_WAIT_F_ENV):
            instrument_qwen_model(model)


# -- on: the scripted episodes ----------------------------------------------------------------------------


def test_a_long_qwen_wait_no_longer_times_out_the_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _on(monkeypatch, factor="10")  # the wall cap (3 s) stays out of the way
    timing.set_qwen_wait_log(tmp_path / "qwen_wait.jsonl")
    model, calls = _slow("qwen3.8-27b", 0.6, tool=True)
    clock = ActiveClock(toolkit=object())
    result = asyncio.run(
        run_with_active_timeout(
            _agent(RetryingModel(instrument_qwen_model(model))).run("go"),
            timeout_s=0.3,
            toolkit=object(),
        )
    )
    assert (
        result.output == "done" and calls["n"] == 2
    )  # two Qwen requests of 0.6 s on a 0.3 s budget
    rows = _rows(tmp_path / "qwen_wait.jsonl")
    assert [r["status"] for r in rows] == ["ok", "ok"]
    budget = _rows(tmp_path / "qwen_wait.jsonl", "budget")
    assert [(b["event"], b.get("outcome")) for b in budget] == [
        ("start", None),
        ("end", "done"),
    ] and budget[0]["budget_s"] == 0.3
    for r in rows:
        assert r["t_end"] - r["t_start"] == pytest.approx(r["latency_s"], abs=0.01)
        assert r["end_active_old_s"] - r["start_active_old_s"] == pytest.approx(
            r["latency_s"], abs=0.02
        )  # the old clock counts it
        assert r["end_active_new_s"] - r["start_active_new_s"] == pytest.approx(
            r["F_s"], abs=0.02
        )  # the new one only F
        assert r["F_s"] == pytest.approx(F_USAGE) and r["latency_s"] >= 0.6
        assert r["excluded_s"] == pytest.approx(r["latency_s"] - r["F_s"], abs=0.002)
        assert (r["input_tokens"], r["cached_input_tokens"], r["output_tokens"]) == (
            2000,
            1000,
            50,
        )
    stats = clock.stats()
    assert (
        stats["qwen_wait_excluded_s"] >= 1.1
        and stats["qwen_calls"] == 2
        and stats["active_elapsed_s"] < 0.3
    )
    assert stats["excluded_wait_s"] == pytest.approx(
        stats["qwen_wait_excluded_s"]
        + stats["perception_wait_s"]
        + stats["api_retry_wait_s"],
        abs=0.002,
    )


def test_a_long_gpt6_call_still_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, factor="10")
    qwen, _ = _slow("qwen3.8-27b", 0.6)
    gpt6, _ = _slow("gpt-6-astra", 0.6)
    qwen, gpt6 = instrument_qwen_model(qwen), instrument_qwen_model(gpt6)
    assert not hasattr(gpt6, "_rpent_qwen_wait")
    order: list[str] = []

    async def episode() -> None:
        await RetryingModel(qwen).request(
            MESSAGES, None, ModelRequestParameters()
        )  # 0.6 s, excluded
        order.append("qwen returned")
        await RetryingModel(gpt6).request(
            MESSAGES, None, ModelRequestParameters()
        )  # 0.6 s, counted
        order.append("gpt6 returned")

    started = time.perf_counter()
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(run_with_active_timeout(episode(), timeout_s=0.4, toolkit=object()))
    assert order == ["qwen returned"]  # the budget fired during the GPT-6 call
    # the Qwen call counts only F (0.045 s): the budget fires 0.4 - 0.045 s into the GPT-6 call
    assert 0.9 <= time.perf_counter() - started < 1.1


def test_the_budget_never_fires_while_a_qwen_call_is_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(
        monkeypatch, "0.9,0,0,0", factor="10"
    )  # F = 0.9 s: only 0.1 s of a 1.0 s call is excluded
    qwen, _ = _slow("qwen3.8-27b", 1.0)
    qwen = instrument_qwen_model(qwen)
    order: list[str] = []

    async def episode() -> None:
        await qwen.request(MESSAGES, None, ModelRequestParameters())
        order.append("returned")
        await asyncio.sleep(5)

    started = time.perf_counter()
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(run_with_active_timeout(episode(), timeout_s=0.3, toolkit=object()))
    assert order == ["returned"]  # active 0.9 s > 0.3 s at return: it fired only then
    assert 1.0 <= time.perf_counter() - started < 1.2


def test_a_failed_attempt_is_excluded_in_full_and_backoff_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _on(monkeypatch)
    timing.set_qwen_wait_log(tmp_path / "qwen_wait.jsonl")
    qwen, calls = _slow("qwen3.8-27b", 0.3, fail_first=1)
    model = RetryingModel(instrument_qwen_model(qwen), retries=2, base_s=0.2, max_s=0.2)
    clock = ActiveClock(toolkit=object())
    asyncio.run(model.request(MESSAGES, None, ModelRequestParameters()))
    rows = _rows(tmp_path / "qwen_wait.jsonl")
    assert calls["n"] == 2 and [r["status"] for r in rows] == ["failed", "ok"]
    assert (
        rows[0]["excluded_s"] == rows[0]["latency_s"] >= 0.3
        and rows[0]["error"] == "ModelHTTPError"
    )
    assert clock.qwen_wait_excluded_s() == pytest.approx(
        rows[0]["excluded_s"] + rows[1]["excluded_s"], abs=0.002
    )
    assert 0.15 <= clock.retry_wait_s() <= 0.3  # the backoff, in the retry wait only
    assert clock.active_s() < 0.1


def test_the_wall_cap_is_its_own_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _on(monkeypatch, "0,0,0,0", factor="3")
    timing.set_qwen_wait_log(tmp_path / "qwen_wait.jsonl")
    qwen, _ = _slow("qwen3.8-27b", 5.0)
    qwen = instrument_qwen_model(qwen)
    started = time.perf_counter()
    with pytest.raises(WallCapReached, match=WALL_CAP_MARKER) as err:
        asyncio.run(
            run_with_active_timeout(
                qwen.request(MESSAGES, None, ModelRequestParameters()),
                timeout_s=0.2,
                toolkit=object(),
            )
        )
    assert 0.6 <= time.perf_counter() - started < 0.8  # 3 x 0.2 s of wall time
    assert not isinstance(err.value, asyncio.TimeoutError) and "timed out" not in str(
        err.value
    )
    rows = _rows(tmp_path / "qwen_wait.jsonl")
    assert [r["status"] for r in rows] == ["cancelled"] and rows[0]["excluded_s"] == 0
    assert [
        b.get("outcome") for b in _rows(tmp_path / "qwen_wait.jsonl", "budget")
    ] == [None, "wall_cap"]
    assert timing.qwen_calls_in_flight() == 0


def test_the_planner_reports_the_wall_cap_as_its_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, "0,0,0,0", factor="2")
    from rpent.planner.api_loop import ApiAgentLoop

    async def function(messages: list[Any], info: Any) -> ModelResponse:
        await asyncio.sleep(5)
        return ModelResponse(parts=[TextPart("late")], usage=USAGE)

    planner = ApiAgentLoop(
        instrument_qwen_model(FunctionModel(function, model_name="qwen3.8-27b")),
        max_tokens=64,
        dashboard_events=RecordingSink(),
        timeout_s=0.25,
    )
    toolkit = FakeToolkit()
    result = planner.solve(
        system_prompt="s", user_message="u", toolkit=toolkit, max_turns=3
    )
    assert WALL_CAP_MARKER in (result.error or "") and "timed out" not in result.error
    assert toolkit.cancel_calls == 1 and "qwen_wait_excluded_s" in result.stats


# -- batches: the suppression flag ---------------------------------------------------------------------


def test_suppression_reaches_gathered_calls_and_only_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _on(monkeypatch)
    timing.set_qwen_wait_log(tmp_path / "qwen_wait.jsonl")
    qwen, _ = _slow("qwen3.8-27b", 0.3)
    qwen = instrument_qwen_model(qwen)

    async def one() -> None:
        await qwen.request(MESSAGES, None, ModelRequestParameters())

    async def batch() -> None:
        token = QWEN_WAIT_SUPPRESSED.set(True)
        try:
            await asyncio.gather(
                one(), one(), one()
            )  # tasks copy the context: all three suppressed
        finally:
            QWEN_WAIT_SUPPRESSED.reset(token)

    async def both() -> None:
        await asyncio.gather(
            batch(), one()
        )  # the outside call runs concurrently, unsuppressed

    asyncio.run(both())
    rows = _rows(tmp_path / "qwen_wait.jsonl")
    assert sorted(r["suppressed"] for r in rows) == [False, True, True, True]
    assert all(r["excluded_s"] == 0 for r in rows if r["suppressed"])
    assert [r["excluded_s"] > 0.2 for r in rows if not r["suppressed"]] == [True]
    assert timing.qwen_wait_s() == pytest.approx(
        sum(r["excluded_s"] for r in rows), abs=0.002
    )


def test_a_batch_holds_the_budget_and_adds_its_own_exclusion(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _on(monkeypatch, factor="10")
    timing.set_qwen_wait_log(tmp_path / "qwen_wait.jsonl")
    qwen, _ = _slow("qwen3.8-27b", 0.5)
    qwen = instrument_qwen_model(qwen)

    async def episode() -> str:
        with qwen_wait_batch():
            started = time.perf_counter()
            responses = await asyncio.gather(
                *(
                    qwen.request(MESSAGES, None, ModelRequestParameters())
                    for _ in range(4)
                )
            )
            f_max = max(
                timing.qwen_f_s(
                    r.usage.input_tokens,
                    r.usage.cache_read_tokens,
                    r.usage.output_tokens,
                )
                for r in responses
            )
            exclude_qwen_wait(
                max(0.0, time.perf_counter() - started - f_max),
                parallel=4,
                F_max_s=round(f_max, 3),
            )
        return "ok"

    assert (
        asyncio.run(run_with_active_timeout(episode(), timeout_s=0.3, toolkit=object()))
        == "ok"
    )
    rows = _rows(tmp_path / "qwen_wait.jsonl", None)
    assert sorted(r["kind"] for r in rows) == [
        "budget",
        "budget",
        "qwen",
        "qwen",
        "qwen",
        "qwen",
        "qwen_batch",
    ]
    batch = next(r for r in rows if r["kind"] == "qwen_batch")
    assert (
        batch["parallel"] == 4
        and batch["F_max_s"] == pytest.approx(F_USAGE)
        and batch["excluded_s"] >= 0.45
    )
    assert timing.qwen_calls() == 4 and timing.qwen_calls_in_flight() == 0


def test_a_streamed_qwen_request_is_timed(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _on(monkeypatch)
    timing.set_qwen_wait_log(tmp_path / "qwen_wait.jsonl")

    async def stream(messages: list[Any], info: Any):
        await asyncio.sleep(0.3)
        yield "do"
        yield "ne"

    qwen = instrument_qwen_model(
        FunctionModel(stream_function=stream, model_name="qwen3.8-27b")
    )

    async def run() -> None:
        async with qwen.request_stream(
            MESSAGES, None, ModelRequestParameters()
        ) as response:
            async for _ in response:
                pass

    asyncio.run(run())
    rows = _rows(tmp_path / "qwen_wait.jsonl")
    assert (
        [r["status"] for r in rows] == ["ok"]
        and rows[0]["latency_s"] >= 0.3
        and rows[0]["excluded_s"] > 0
    )


def test_a_gpt6_model_of_a_qwen_run_is_logged_with_both_clocks_but_never_excluded(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _on(monkeypatch, factor="10")
    timing.set_qwen_wait_log(tmp_path / "qwen_wait.jsonl")
    gpt6_before, _ = _slow("gpt-6-astra", 0.0)
    assert instrument_qwen_model(gpt6_before) is gpt6_before and "request" not in vars(
        gpt6_before
    )  # no Qwen model yet
    qwen, _ = _slow("qwen3.8-27b", 0.4)
    gpt6, _ = _slow("gpt-6-astra", 0.4)
    qwen, gpt6 = instrument_qwen_model(qwen), instrument_qwen_model(gpt6)
    assert getattr(gpt6, "_rpent_request_clock", False) and not hasattr(
        gpt6, "_rpent_qwen_wait"
    )

    async def episode() -> None:
        await RetryingModel(qwen).request(MESSAGES, None, ModelRequestParameters())
        await RetryingModel(gpt6).request(MESSAGES, None, ModelRequestParameters())

    asyncio.run(run_with_active_timeout(episode(), timeout_s=5, toolkit=object()))
    q, g = (
        _rows(tmp_path / "qwen_wait.jsonl"),
        _rows(tmp_path / "qwen_wait.jsonl", "model"),
    )
    assert (
        len(q) == 1 and len(g) == 1 and "excluded_s" not in g[0] and "F_s" not in g[0]
    )
    assert g[0]["model"] == "gpt-6-astra" and g[0]["status"] == "ok"
    # at the GPT-6 request's start the old clock is ahead of the new one by the Qwen request's excluded wait
    assert g[0]["start_active_old_s"] - g[0]["start_active_new_s"] == pytest.approx(
        q[0]["excluded_s"], abs=0.02
    )
    # during it both clocks advance by its whole latency
    for clock in ("active_old_s", "active_new_s"):
        assert g[0][f"end_{clock}"] - g[0][f"start_{clock}"] == pytest.approx(
            g[0]["latency_s"], abs=0.02
        )
    end = _rows(tmp_path / "qwen_wait.jsonl", "budget")[-1]
    assert end["outcome"] == "done" and end["qwen_wait_excluded_s"] == pytest.approx(
        q[0]["excluded_s"], abs=0.002
    )
    assert {
        "perception_wait_s",
        "api_retry_wait_s",
        "active_old_s",
        "active_new_s",
        "elapsed_s",
    } <= set(end)
