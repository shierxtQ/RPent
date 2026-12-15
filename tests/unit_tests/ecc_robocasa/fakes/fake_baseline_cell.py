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

"""Fake final-test cell for the baseline arms (a script; pytest collects nothing here).

Called like ``hybrid_cell.sh SPLIT TASK SEED OUT_DIR MEMORY_DIR`` with the runner's
``ECC_RC_*`` inputs. With ``ECC_RC_BASELINE`` set, the requests go through RPent's
real wrapper (``rpent.planner.baselines.baseline_model``, the method's frozen
prompts and parameters, ``ECC_RC_BRACE_SLO_MS`` / ``ECC_RC_COPE_GATE_RETRY`` as
the launcher maps them) with scripted worker and senior models in a scripted
RoboCasa world, so ``escalation.jsonl`` is what the wrapper writes. Without it
(a hybrid arm such as ``s2_rules``) the requests go through the real escalation
wrapper with the launch's routing, its cloud corrections (``ECC_RC_CORRECTIONS``)
and lightweight triggers (``ECC_RC_MAX_VETOES``, ``ECC_RC_STALL``,
``ECC_RC_TIME_REPLAN_S``, mapped as the launcher maps them); with the episode env's
``RPENT_QWEN_WAIT=1`` the worker is timed by the Qwen API-wait rule. ``result.json`` and
a transcript are written as RPent writes them. ``ECC_RC_FAKE_SCENARIO`` (JSON)
maps the arm, then ``default``, to ``{"kind": "solve" | "fail" | "timeout",
"bug": {...}, "still_from": N}``; ``bug`` entries overwrite the config row (an
evidence mismatch), ``still_from`` is the act from which the arm stops moving.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    task, seed, out = sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
    repo = Path(__file__).resolve().parents[4]
    code = os.environ.get("ECC_RC_CODE_DIR") or str(repo)
    sys.path[:0] = [code, str(repo)]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fake_cell import write_result
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

    from rpent.planner.baselines import baseline_model
    from tests.unit_tests.rpent.planner.baselines.world import (
        AGENT_TOOLS,
        PLAN_JSON,
        START,
        VALID_PROBLEM,
        Scripted,
        World,
        drive,
        tool_defs,
    )

    out.mkdir(parents=True, exist_ok=True)
    arm = out.parent.name.split("__", 1)[0]
    scenario = json.loads(Path(os.environ["ECC_RC_FAKE_SCENARIO"]).read_text())
    spec = dict(scenario.get(arm) or scenario.get("default") or {"kind": "fail"})
    kind = spec.get("kind", "fail")
    solve = kind == "solve"
    world = World(success_at=3 if solve else None, still_from=spec.get("still_from"))
    finish = {"status": "success" if solve else "stuck", "summary": "fake"}
    mode = os.environ.get("ECC_RC_BASELINE", "")
    worker_name = os.environ["ECC_RC_WORKER_MODEL"].split(":", 1)[-1]
    senior_name = os.environ["ECC_RC_SENIOR_MODEL"].split(":", 1)[-1]
    senior_settings = {
        "openai_reasoning_effort": os.environ["ECC_RC_SENIOR_EFFORT"],
        "openai_send_reasoning_ids": False,
    }
    if mode == "cope":
        from pydantic_ai.models.function import FunctionModel

        from tests.unit_tests.rpent.planner.baselines.world import note_of

        steps = [*START, "navigate_to", "rldx_skill", "rldx_skill", "rldx_skill"]
        samples = {"n": 0}

        def worker_reply(messages, info):
            if note_of(messages).startswith("[gate]"):  # the gate picks candidate 1
                return ModelResponse(
                    parts=[TextPart('{"selection": 1, "reason": "ok"}')]
                )
            step = samples["n"] // 4  # 4 samples per step, in launch order
            samples["n"] += 1
            item = steps[step] if step < len(steps) else ("finish", finish)
            name, args = item if isinstance(item, tuple) else (item, {})
            return ModelResponse(
                parts=[TextPart("rationale"), ToolCallPart(name, dict(args))]
            )

        worker_model = FunctionModel(worker_reply, model_name=worker_name)
        senior_model = Scripted(
            [], name=senior_name, default=("choose_draft", {"code": "A"})
        ).model
        os.environ["RPENT_COPE_GATE_RETRY"] = os.environ["ECC_RC_COPE_GATE_RETRY"]
    else:
        items = [
            *START,
            "rldx_skill",
            "text:[SUBGOAL DONE] lifted",
            "navigate_to",
            "rldx_skill",
        ]
        if mode == "brace":
            items = [*START, "rldx_skill", "navigate_to", "rldx_skill"]
        if (
            os.environ.get("ECC_RC_STALL") == "first_frame"
        ):  # enough act frames to stall
            items = [*START, *["rldx_skill"] * 8]
        worker_model = Scripted(
            [*items, ("finish", finish)], name=worker_name, default=("finish", finish)
        ).model
        reply = f"text:{VALID_PROBLEM}" if mode == "hsp_plan" else f"text:{PLAN_JSON}"
        if not mode:
            reply = "rldx_skill"
        senior_model = Scripted([], name=senior_name, default=reply).model
    if os.environ.get("ECC_RC_BRACE_SLO_MS"):
        os.environ["RPENT_BRACE_SLO_MS"] = os.environ["ECC_RC_BRACE_SLO_MS"]
    log_path = out / "escalation.jsonl"
    if os.environ.get("RPENT_QWEN_WAIT") == "1":
        # The Qwen API-wait rule, as build_planner sets it up: the worker timed (rpent.planner.timing),
        # the request log, and a running budget's clock (run_with_active_timeout registers the real one).
        from rpent.planner import timing

        worker_model = timing.instrument_qwen_model(worker_model)
        timing.set_qwen_wait_log(out / "request_clock.jsonl")
        timing._qwen.clock = timing.ActiveClock(toolkit=None)
    if mode:
        model = baseline_model(
            mode,
            worker_model,
            senior_model,
            worker_settings={"extra_body": {"enable_thinking": False}},
            senior_settings=senior_settings,
            log_path=log_path,
            task=task,
            senior_max_images=40,
        )
    else:
        from rpent.planner import escalation as E

        # hybrid_cell.sh's mapping of the lightweight triggers.
        for name in ("MAX_VETOES", "STALL", "TIME_REPLAN_S"):
            os.environ.pop(f"RPENT_ESCALATION_{name}", None)
            if os.environ.get(f"ECC_RC_{name}"):
                os.environ[f"RPENT_ESCALATION_{name}"] = os.environ[f"ECC_RC_{name}"]
        model = E.EscalationModel(
            worker_model,
            senior_model,
            worker_settings={"extra_body": {"enable_thinking": False}},
            senior_settings=senior_settings,
            checkin=int(os.environ["ECC_RC_CHECKIN"]),
            max_share=float(os.environ["ECC_RC_MAX_SHARE"]),
            plan=os.environ["ECC_RC_PLAN"] == "1",
            errors=int(os.environ["ECC_RC_ERRORS"]),
            corrections=E._read_corrections(os.environ.get("ECC_RC_CORRECTIONS")),
            log_path=log_path,
            senior_max_images=40,
            **E._lite_triggers(),
        )
    if spec.get("bug"):
        rows = [json.loads(line) for line in log_path.read_text().splitlines()]
        rows[0]["config"].update(spec["bug"])
        log_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    messages, responses = drive(model, world, 14, params=tool_defs(*AGENT_TOOLS))
    transcript = []
    for message in messages[1:]:
        from pydantic_ai.messages import ModelRequest, ToolReturnPart

        if isinstance(message, ModelResponse):
            transcript.append({"role": "assistant", "content": []})
        elif isinstance(message, ModelRequest):
            transcript += [
                {"role": "tool", "name": p.tool_name, "content": json.dumps(p.content)}
                for p in message.parts
                if isinstance(p, ToolReturnPart)
            ]
    (out / f"transcript_{task}_target_s{seed}.json").write_text(
        json.dumps(
            {
                "finish": finish,
                "elapsed_s": 1.0,
                "stats": {"turns_used": len(responses)},
                "messages": [{"role": "user", "content": "task"}, *transcript],
            }
        )
    )
    with (out / "run.log").open("w") as log:
        for i in range(1, len(responses) + 1):
            log.write(f"2026-11-10 00:00:00 I [api_loop] === turn {i}/100 ===\n")
    reason = "planner_timeout" if kind == "timeout" else "completed"
    write_result(
        out,
        task,
        seed,
        valid=True,
        success=solve and kind != "timeout",
        reason=reason,
        elapsed=1.0,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
