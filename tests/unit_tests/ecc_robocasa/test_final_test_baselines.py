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

"""The final test's baseline arms (HSP-Plan, BRACE, COPE, RouteLLM): arm keys, launch, run.

The launcher is the real ``hybrid_cell.sh`` with ``rpent`` replaced by a dumper; the
end-to-end run drives RPent's real baseline wrappers in fake cells next to a
``s2_rules`` arm on the real escalation wrapper. With ``ECC_RC_OLD_HYBRID_CELLS``
(``os.pathsep``-separated launchers of earlier commits, e.g. be214fb's and
25a6a7c's ``hybrid_cell.sh``) every non-baseline launch must be byte-identical to
theirs; with ``ECC_RC_FT_METRICS_PAPER`` (the paper session's metric script) the
run's records must be readable by it. No model request, simulator or GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ecc_robocasa import baseline_evidence as BE
from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import final_test as FT
from scripts.ecc_robocasa import hybrid_episode as HE
from tests.unit_tests.ecc_robocasa.test_final_test_runner import ARMS, THREE, FinalEnv
from tests.unit_tests.ecc_robocasa.test_gpt6_launcher import (  # noqa: F401
    _knobs,
    launch,
)
from tests.unit_tests.rpent.planner.baselines.world import rows

pytest.importorskip("pydantic_ai")

FAKE_BASELINE_CELL = Path(__file__).resolve().parent / "fakes" / "fake_baseline_cell.py"
BASELINE_ARMS = {
    "hsp_plan": {"planner": "hsp_plan", "memory": "s1"},
    "brace": {"planner": "brace", "memory": "s1", "slo_ms": 33542},
    "cope": {"planner": "cope", "memory": "s1", "gate_retry": "wrapper"},
}
#: What a baseline launch may add to the hybrid launch of the same cell.
BASELINE_ENV = {
    "RPENT_BASELINE",
    "RPENT_BASELINE_TASK",
    "RPENT_BRACE_SLO_MS",
    "RPENT_COPE_GATE_RETRY",
    "RPENT_ROUTER_SPEC",
}


# -- the arms --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arm",
    [
        *BASELINE_ARMS.values(),
        {"planner": "brace", "memory": "s1"},
        {"planner": "cope", "memory": "cloud", "gate_retry": "none"},
        {
            "planner": "routellm",
            "memory": "s1",
            "router_spec": "/x/router.json",
            "router_spec_sha256": "",
        },
        {
            "planner": "routellm",
            "memory": "s1",
            "router_spec": "/x/router.json",
            "router_spec_sha256": "a" * 64,
        },
    ],
)
def test_valid_baseline_arms(arm):
    FT.validate_arm("arm_1", arm)


@pytest.mark.parametrize(
    "arm, message",
    [
        ({"planner": "hsp_plan", "memory": "s1", "slo_ms": 100}, "no \\['slo_ms'\\]"),
        ({"planner": "brace", "memory": "s1", "slo_ms": 0}, "slo_ms must be"),
        ({"planner": "brace", "memory": "s1", "slo_ms": 2.5}, "slo_ms must be"),
        ({"planner": "cope", "memory": "s1"}, "gate_retry 'wrapper' or 'none'"),
        (
            {"planner": "cope", "memory": "s1", "gate_retry": "wrapper", "rule": "s2"},
            "no \\['rule'\\]",
        ),
        ({"planner": "routellm", "memory": "s1"}, "router_spec, an absolute path"),
        (
            {
                "planner": "routellm",
                "memory": "s1",
                "router_spec": "rel.json",
                "router_spec_sha256": "",
            },
            "absolute",
        ),
        (
            {
                "planner": "routellm",
                "memory": "s1",
                "router_spec": "/x.json",
                "router_spec_sha256": "xyz",
            },
            "sha256",
        ),
        (
            {"planner": "hsp_plan", "memory": "s1", "corrections": "s3"},
            "routes by its own method",
        ),
        (
            {"planner": "brace", "memory": "s1", "vla_takeover": True},
            "routes by its own method",
        ),
    ],
)
def test_invalid_baseline_arms(arm, message):
    with pytest.raises(ValueError, match=message):
        FT.validate_arm("arm_1", arm)


def test_knobs_carry_each_methods_frozen_config(tmp_path):
    hsp = FT.baseline_knobs(BASELINE_ARMS["hsp_plan"])
    assert hsp == {"name": "hsp_plan", **BE.method_config("hsp_plan")}
    brace = FT.baseline_knobs(BASELINE_ARMS["brace"])
    assert (
        brace["params"]["slo_ms"] == 33542
        and brace["params"]["hparams"]["slo_ms"] == 33542
    )
    cope = FT.baseline_knobs(BASELINE_ARMS["cope"])
    assert cope["spec"]["mode"] == "qg4" and cope["spec"]["gate_retry"] == "wrapper"
    assert cope["gate_template_sha256"] == (
        "d0a5e4555a1caa4169c496f860646cad20c6888ba62ca86bc4ea30c213d125f5"
    )
    spec = tmp_path / "router.json"
    arm = {
        "planner": "routellm",
        "memory": "s1",
        "router_spec": str(spec),
        "router_spec_sha256": "",
    }
    base = FT.baseline_knobs(arm)
    assert base["decision"] is None and FT.routellm_problems({"baseline": base})
    spec.write_text(json.dumps({"decision": "placeholder"}))
    digest = hashlib.sha256(spec.read_bytes()).hexdigest()
    base = FT.baseline_knobs({**arm, "router_spec_sha256": digest})
    assert base["decision"] == "placeholder"
    assert "placeholder" in " ".join(FT.routellm_problems({"baseline": base}))
    spec.write_text(json.dumps({"decision": "placeholder", "changed": True}))
    assert "has sha256" in " ".join(FT.routellm_problems({"baseline": base}))


# -- the launcher ----------------------------------------------------------------------------


def _baseline_knobs(arm: dict) -> dict:
    knobs = _knobs(
        "hybrid", baseline=FT.baseline_knobs(arm), plan=None, checkin=None, errors=None
    )
    return {**knobs, "planner": arm["planner"], "escalation": True}


@pytest.mark.parametrize("name", ["hsp_plan", "brace", "cope"])
def test_a_baseline_launch_adds_only_its_switch(launch, name):  # noqa: F811
    proc, on = launch(_baseline_knobs(BASELINE_ARMS[name]))
    assert proc.returncode == 0, proc.stderr
    assert f"baseline={name}" in proc.stdout
    env = on["env"]
    assert (env["RPENT_BASELINE"], env["RPENT_BASELINE_TASK"]) == (name, "CloseFridge")
    assert (
        env["RPENT_ESCALATION"] == "1"
        and env["RPENT_ESCALATION_SENIOR_MAX_IMAGES"] == "40"
    )
    want = {
        "brace": {"RPENT_BRACE_SLO_MS": "33542"},
        "cope": {"RPENT_COPE_GATE_RETRY": "wrapper"},
    }
    assert {
        k: env[k]
        for k in BASELINE_ENV - {"RPENT_BASELINE", "RPENT_BASELINE_TASK"}
        if k in env
    } == (want.get(name, {}))
    proc, off = launch(_knobs("hybrid"))
    assert proc.returncode == 0, proc.stderr
    differing = {
        k
        for k in set(on["env"]) | set(off["env"])
        if on["env"].get(k) != off["env"].get(k)
    }
    # The baseline's cell is the hybrid launch (the runner passes the unused routing
    # values plan on, K = senior.checkin, N = 2) plus its own switch only.
    assert differing == {
        "RPENT_BASELINE",
        "RPENT_BASELINE_TASK",
        *want.get(name, {}),
    }, differing
    assert on["argv"] == off["argv"]


def test_inherited_baseline_variables_never_reach_another_cell(launch):  # noqa: F811
    for knobs in (_knobs("hybrid"), _knobs("qwen"), _knobs("gpt6")):
        proc, dump = launch(knobs, overrides=dict.fromkeys(BASELINE_ENV, "cope"))
        assert proc.returncode == 0, proc.stderr
        assert not [k for k in BASELINE_ENV if k in dump["env"]]
    proc, dump = launch(
        _baseline_knobs(BASELINE_ARMS["hsp_plan"]),
        overrides={"RPENT_COPE_GATE_RETRY": "none", "RPENT_BRACE_SLO_MS": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    assert (
        "RPENT_COPE_GATE_RETRY" not in dump["env"]
        and "RPENT_BRACE_SLO_MS" not in dump["env"]
    )


def test_the_launcher_refuses_bad_baseline_launches(launch, tmp_path):  # noqa: F811
    cope = _baseline_knobs(BASELINE_ARMS["cope"])
    for overrides, fragment in (
        ({"ECC_RC_COPE_GATE_RETRY": ""}, "needs ECC_RC_COPE_GATE_RETRY"),
        ({"ECC_RC_COPE_GATE_RETRY": "sometimes"}, "needs ECC_RC_COPE_GATE_RETRY"),
        ({"ECC_RC_BRACE_SLO_MS": "100"}, "ECC_RC_BRACE_SLO_MS is BRACE's"),
        ({"ECC_RC_BASELINE": "routellm"}, "ECC_RC_COPE_GATE_RETRY is COPE's"),
        ({"ECC_RC_ESCALATION": "0"}, "needs the senior"),
        (
            {
                "ECC_RC_VLA_TAKEOVER": "1",
                "ECC_RC_VLA_TAKEOVER_TMAX": "8",
                "ECC_RC_VLA_TAKEOVER_MAX": "2",
            },
            "exclusive",
        ),
    ):
        proc, _ = launch(cope, overrides=overrides)
        assert proc.returncode == 2 and fragment in proc.stderr, (
            overrides,
            proc.stderr,
        )
    for overrides, fragment in (
        ({"ECC_RC_COPE_GATE_RETRY": "wrapper"}, "need ECC_RC_BASELINE"),
        ({"ECC_RC_BRACE_SLO_MS": "100"}, "need ECC_RC_BASELINE"),
    ):
        proc, _ = launch(_knobs("hybrid"), overrides=overrides)
        assert proc.returncode == 2 and fragment in proc.stderr, (
            overrides,
            proc.stderr,
        )
    # RouteLLM: the spec file must exist and have the frozen sha256.
    spec = tmp_path / "router.json"
    spec.write_text('{"decision": "placeholder"}')
    digest = hashlib.sha256(spec.read_bytes()).hexdigest()
    router = _baseline_knobs(
        {
            "planner": "routellm",
            "memory": "s1",
            "router_spec": str(spec),
            "router_spec_sha256": digest,
        }
    )
    proc, dump = launch(router)
    assert proc.returncode == 0, proc.stderr
    assert dump["env"]["RPENT_ROUTER_SPEC"] == str(spec)
    proc, _ = launch(router, overrides={"ECC_RC_ROUTER_SPEC_SHA256": "0" * 64})
    assert proc.returncode == 2 and "router spec sha256" in proc.stderr
    proc, _ = launch(
        router, overrides={"ECC_RC_ROUTER_SPEC": str(tmp_path / "none.json")}
    )
    assert proc.returncode == 2 and "existing router spec file" in proc.stderr


@pytest.mark.skipif(
    not os.environ.get("ECC_RC_OLD_HYBRID_CELLS"),
    reason="needs earlier launchers (ECC_RC_OLD_HYBRID_CELLS, e.g. be214fb's and 25a6a7c's)",
)
def test_launches_without_a_baseline_are_byte_identical(launch, tmp_path):  # noqa: F811
    """hybrid, Qwen-alone, GPT-6-alone, takeover and stage-2/3 launches: argv, environment, stdout."""
    corrections = tmp_path / "corrections_used.md"
    corrections.write_text("- [s1_a1.1] (candidate; trigger: checkin) fix: c\n")
    for old in os.environ["ECC_RC_OLD_HYBRID_CELLS"].split(os.pathsep):
        old = Path(old)
        takeover = "ECC_RC_VLA_TAKEOVER" in old.read_text()
        cases = [
            {"knobs": _knobs("hybrid")},
            {"knobs": _knobs("hybrid", plan=False, checkin=12, errors=4)},
            {"knobs": _knobs("hybrid", plan=True, checkin=6, errors=3)},
            {"knobs": _knobs("qwen")},
            {"knobs": _knobs("gpt6")},
            {"knobs": None, "stage_rule": HE.Rule(plan=True, checkin=6, errors=2)},
            {
                "knobs": None,
                "stage_rule": HE.Rule(plan=True, checkin=5, errors=2),
                "corrections": corrections,
            },
        ]
        if takeover:
            cases += [
                {"knobs": _knobs("hybrid", vla_takeover={"tmax": 8, "max": 2})},
                {
                    "knobs": _knobs(
                        "hybrid",
                        vla_takeover={
                            "tmax": 8,
                            "max": 2,
                            "trigger": "random",
                            "p": 0.1219,
                            "key": "a__CloseFridge_s1_r1",
                        },
                    )
                },
            ]
        for case in cases:
            case = dict(case)
            knobs = case.pop("knobs")
            new_proc, new = launch(knobs, **case)
            old_proc, before = launch(knobs, script=old, **case)
            assert new_proc.returncode == old_proc.returncode == 0, (
                old,
                new_proc.stderr,
                old_proc.stderr,
            )
            assert new_proc.stdout == old_proc.stdout, old
            assert new == before, old


# -- end to end ------------------------------------------------------------------------------


@pytest.fixture
def fe(ecc, tmp_path):
    return FinalEnv(ecc, tmp_path)


def _config(fe, arms, *, seeds=(1,), tasks=THREE[:2]):
    config = fe.config(
        arms=tuple(arms),
        seeds=seeds,
        tasks=tasks,
        cell=[sys.executable, str(FAKE_BASELINE_CELL)],
    )
    raw = json.loads(config.read_text())
    raw["final_test"]["arms"] = {
        **ARMS,
        **BASELINE_ARMS,
        **raw["final_test"].get("extra_arms", {}),
    }
    config.write_text(json.dumps(raw, indent=2))
    return config


def test_four_arms_run_interleaved_with_their_evidence(fe):
    fe.ecc.set_scenario({"default": {"kind": "solve"}, "brace": {"kind": "fail"}})
    config = _config(fe, ["s2_rules", "hsp_plan", "brace", "cope"])
    plan = fe.cli("plan", "--config", str(config), "--run-id", "ft1")
    assert plan.returncode == 0, plan.stderr
    assert (
        "baseline arms ['hsp_plan', 'brace', 'cope']: launcher switch ECC_RC_BASELINE present"
        in plan.stdout
    )
    assert (
        "ECC_RC_COPE_GATE_RETRY=wrapper" in plan.stdout
        and "ECC_RC_BRACE_SLO_MS=33542" in plan.stdout
    )
    proc = fe.go(config)
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    records = {
        p.parent.name: json.loads(p.read_text())
        for p in (fe.run_root() / "cells").glob("*/episode.json")
    }
    assert len(records) == 8
    for job, record in records.items():
        assert record["valid"] and record["evidence_ok"], (
            job,
            record["episode"]["evidence"],
        )
        assert record["success"] == (record["arm"] != "brace")
        usage = record["usage"]
        if record["arm"] in ("hsp_plan", "brace", "s2_rules"):
            assert usage["senior_calls"] >= 1, job
    cope = next(r for r in records.values() if r["arm"] == "cope")
    assert cope["episode"]["baseline"]["by_path"]["gate_pick"] >= 1
    assert cope["usage"]["senior_calls"] == 0  # the gate picked every step
    assert cope["usage"]["worker_calls"] > 4 * cope["episode"]["requests"] - 1
    score = fe.cli(
        "score",
        "--config",
        str(config),
        "--run-id",
        "ft1",
        "--json",
        str(fe.root / "score.json"),
    )
    assert score.returncode == 0, score.stderr
    doc = json.loads((fe.root / "score.json").read_text())
    assert {
        a: doc["arms"][a]["scored"] for a in ("s2_rules", "hsp_plan", "brace", "cope")
    } == dict.fromkeys(("s2_rules", "hsp_plan", "brace", "cope"), 2)
    assert "baseline cope per episode" in score.stdout
    metrics = os.environ.get("ECC_RC_FT_METRICS_PAPER")
    if metrics:
        out = subprocess.run(
            [
                sys.executable,
                "-I",
                metrics,
                str(fe.run_root()),
                "s2_rules,hsp_plan,brace,cope",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert out.returncode == 0, out.stderr
        assert "== cope: valid 2, success 2 = 100.0%" in out.stdout
        assert "== brace: valid 2, success 0 = 0.0%" in out.stdout
        assert out.stdout.count("reasoning s/ep") == 8


def test_an_evidence_mismatch_stops_the_run(fe):
    job = "cope__CloseBlenderLid_s1_r1"
    fe.ecc.set_scenario(
        {"cope": {"kind": "solve", "bug": {"gate_template_sha256": "0" * 64}}}
    )
    config = _config(fe, ["cope"], tasks=THREE[:1])
    proc = fe.go(config)
    assert "runner finished: stopped" in proc.stdout, proc.stdout + proc.stderr
    stop = json.loads((fe.run_root() / "STOP").read_text())
    assert stop["reason"] == "escalation evidence mismatch" and stop["job"] == job
    evidence = json.loads(
        (fe.run_root() / "cells" / job / "try1.evidence.json").read_text()
    )
    assert not evidence["ok"] and any(
        "gate_template_sha256" in p for p in evidence["problems"]
    )


def test_routellm_refuses_to_run_without_its_spec(fe, tmp_path):
    config = _config(fe, ["routellm"], tasks=THREE[:1])
    raw = json.loads(config.read_text())
    raw["final_test"]["arms"]["routellm"] = {
        "planner": "routellm",
        "memory": "s1",
        "router_spec": str(tmp_path / "router.json"),
        "router_spec_sha256": "",
    }
    config.write_text(json.dumps(raw))
    plan = fe.cli("plan", "--config", str(config), "--run-id", "ft1")
    assert plan.returncode == 0, plan.stderr
    assert "cannot launch (--go refuses)" in plan.stdout and "not frozen" in plan.stdout
    proc = fe.cli("run", "--config", str(config), "--run-id", "ft1", "--go")
    assert proc.returncode != 0 and "(RouteLLM) cannot run" in proc.stderr + proc.stdout
    assert not (fe.run_root() / "cells").exists()


def test_usage_reads_gate_and_router_rows_as_the_workers(tmp_path):
    log = tmp_path / "escalation.jsonl"
    rows = [
        {"config": {}},
        {"request": 1, "role": "worker", "input_tokens": 10, "output_tokens": 1},
        {"request": 1, "role": "gate", "input_tokens": 20, "output_tokens": 2},
        {"request": 2, "role": "router", "input_tokens": 30, "output_tokens": 3},
        {
            "request": 2,
            "role": "senior",
            "input_tokens": 40,
            "cached_input_tokens": 4,
            "output_tokens": 5,
        },
        {"request": 3, "role": "gate", "error": "x", "input_tokens": 9},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert C.usage_from_escalation(log) == {
        "worker_in": 60,
        "worker_out": 6,
        "worker_calls": 3,
        "senior_in": 40,
        "senior_cached": 4,
        "senior_out": 5,
        "senior_calls": 1,
    }


# -- the lightweight BRACE / HSP-Plan arms (hybrid arms with lite trigger keys) ---------------

LITE_ARMS = {
    "brace_lite": {
        "planner": "hybrid",
        "memory": "s1",
        "rule": "fixed",
        "plan": True,
        "checkin": 8,
        "errors": 4,
        "corrections": "s3",
        "max_share": 1.0,
        "max_vetoes": 1,
        "stall": "first_frame",
    },
    "hsp_lite": {
        "planner": "hybrid",
        "memory": "s1",
        "rule": "fixed",
        "plan": True,
        "checkin": 1000000000,
        "errors": 1000000000,
        "corrections": "s3",
        "max_share": 1.0,
        "max_vetoes": 0,
        "stall": "off",
        "time_replan_frac": 0.5,
    },
}
#: The protocol's models and the senior's share cap (which a lite arm's max_share replaces).
LITE_CFG = {
    "worker": {"model": "openai-chat:qwen3.8-27b"},
    "senior": {"model": "openai:gpt-6-astra", "max_share": 0.34},
}
LITE_ENV = {
    "RPENT_ESCALATION_MAX_VETOES",
    "RPENT_ESCALATION_STALL",
    "RPENT_ESCALATION_TIME_REPLAN_S",
}


@pytest.mark.parametrize("arm", list(LITE_ARMS.values()))
def test_valid_lite_arms(arm):
    FT.validate_arm("arm_1", arm)


@pytest.mark.parametrize(
    "arm, message",
    [
        ({**LITE_ARMS["brace_lite"], "stall": "centre"}, "stall must be"),
        ({**LITE_ARMS["brace_lite"], "max_share": 0}, "max_share must be"),
        ({**LITE_ARMS["brace_lite"], "max_vetoes": -1}, "max_vetoes must be"),
        ({**LITE_ARMS["brace_lite"], "max_vetoes": True}, "max_vetoes must be"),
        ({**LITE_ARMS["hsp_lite"], "time_replan_frac": 0}, "time_replan_frac must"),
        ({**LITE_ARMS["hsp_lite"], "time_replan_frac": 1.5}, "time_replan_frac must"),
        ({"planner": "qwen", "memory": "s1", "stall": "off"}, "hybrid arm only"),
        (
            {"planner": "brace", "memory": "s1", "time_replan_frac": 0.5},
            "time_replan_frac",
        ),
    ],
)
def test_invalid_lite_arms(arm, message):
    with pytest.raises(ValueError, match=message):
        FT.validate_arm("arm_1", arm)


def test_lite_knobs_time_the_replanning_by_the_episodes_timeout():
    hsp = LITE_ARMS["hsp_lite"]
    assert FT.lite_knobs(hsp, 1800) == {
        "max_share": 1.0,
        "max_vetoes": 0,
        "stall": "off",
        "time_replan_s": 900.0,
    }
    assert FT.lite_knobs(hsp, 3600)["time_replan_s"] == 1800.0
    assert "time_replan_s" not in FT.lite_knobs(LITE_ARMS["brace_lite"], 1800)
    assert FT.lite_knobs({"planner": "hybrid"}, 1800) == {}


def _lite_knobs(name: str, timeout_s: int = 1800) -> dict:
    arm = LITE_ARMS[name]
    return _knobs(
        "hybrid",
        plan=arm["plan"],
        checkin=arm["checkin"],
        errors=arm["errors"],
        timeout_s=timeout_s,
        lite=FT.lite_knobs(arm, timeout_s),
    )


@pytest.mark.parametrize("name", list(LITE_ARMS))
def test_a_lite_launch_adds_only_its_triggers(launch, name):  # noqa: F811
    arm = LITE_ARMS[name]
    proc, on = launch(_lite_knobs(name))
    assert proc.returncode == 0, proc.stderr
    assert " lite=" in proc.stdout
    env = on["env"]
    want = {
        "RPENT_ESCALATION_MAX_SHARE": "1.0",
        "RPENT_ESCALATION_MAX_VETOES": str(arm["max_vetoes"]),
        "RPENT_ESCALATION_STALL": arm["stall"],
    }
    if name == "hsp_lite":
        want["RPENT_ESCALATION_TIME_REPLAN_S"] = "900.0"
    assert {k: env.get(k) for k in want} == want
    assert not [k for k in BASELINE_ENV if k in env]
    proc, off = launch(
        _knobs("hybrid", plan=arm["plan"], checkin=arm["checkin"], errors=arm["errors"])
    )
    assert proc.returncode == 0, proc.stderr
    differing = {
        k
        for k in set(on["env"]) | set(off["env"])
        if on["env"].get(k) != off["env"].get(k)
    }
    assert differing == set(want), differing
    assert on["argv"] == off["argv"]


def test_inherited_lite_variables_never_reach_another_cell(launch):  # noqa: F811
    inherited = {
        "RPENT_ESCALATION_MAX_VETOES": "0",
        "RPENT_ESCALATION_STALL": "first_frame",
        "RPENT_ESCALATION_TIME_REPLAN_S": "5",
    }
    for knobs in (
        _knobs("hybrid"),
        _baseline_knobs(BASELINE_ARMS["hsp_plan"]),
        _knobs("qwen"),
    ):
        proc, dump = launch(knobs, overrides=inherited)
        assert proc.returncode == 0, proc.stderr
        assert not [k for k in LITE_ENV if k in dump["env"]]


def test_the_launcher_refuses_bad_lite_launches(launch):  # noqa: F811
    lite = _lite_knobs("hsp_lite")
    for overrides, fragment in (
        ({"ECC_RC_STALL": "centre"}, "ECC_RC_STALL must be"),
        ({"ECC_RC_MAX_VETOES": "-1"}, "ECC_RC_MAX_VETOES must be"),
        ({"ECC_RC_TIME_REPLAN_S": "0"}, "ECC_RC_TIME_REPLAN_S must be"),
        ({"ECC_RC_TIME_REPLAN_S": "1e3"}, "ECC_RC_TIME_REPLAN_S must be"),
        ({"ECC_RC_ESCALATION": "0"}, "need the senior"),
        ({"ECC_RC_BASELINE": "hsp_plan"}, "not a baseline's"),
    ):
        proc, _ = launch(lite, overrides=overrides)
        assert proc.returncode == 2 and fragment in proc.stderr, (
            overrides,
            proc.stderr,
        )


def _lite_expected(name: str, timeout_s: int = 1800) -> dict:
    arm = LITE_ARMS[name]
    return HE.expected_routing(
        LITE_CFG,
        HE.Rule(plan=arm["plan"], checkin=arm["checkin"], errors=arm["errors"]),
        corrections_text="",
        lite=FT.lite_knobs(arm, timeout_s),
    )


def test_expected_routing_and_the_config_row_carry_the_lite_settings():
    want = _lite_expected("hsp_lite")
    assert (want["max_share"], want["max_vetoes"], want["stall"]) == (1.0, 0, "off")
    assert want["time_replan_s"] == 900.0
    row = {
        "worker": "qwen3.8-27b",
        "senior": "gpt-6-astra",
        "plan": True,
        "checkin": 1000000000,
        "errors": 1000000000,
        "max_share": 1.0,
        "max_vetoes": 0,
        "corrections_chars": 0,
        "corrections_sha256": None,
        "senior_max_images": 40,
        "plan_memory_chars": 0,
        "takeover": 0,
        "max_takeovers": 4,
        "stall": "off",
        "time_replan_s": 900.0,
    }
    assert not HE.config_row_problems(row, want)
    for edit in (
        {"stall": "first_frame"},
        {"time_replan_s": 450.0},
        {"max_vetoes": 3},
        {"time_replan_s": None},
    ):
        bad = {k: v for k, v in {**row, **edit}.items() if v is not None}
        assert HE.config_row_problems(bad, want), edit
    # An arm without the lite keys still expects the earlier row (no stall, no time_replan_s).
    plain = HE.expected_routing(
        LITE_CFG, HE.Rule(plan=True, checkin=8, errors=4), corrections_text=""
    )
    assert "stall" not in plain and "time_replan_s" not in plain
    assert plain["max_share"] == 0.34


def test_lite_arms_run_with_their_triggers_and_evidence(fe, tmp_path):
    corrections = tmp_path / "senior_memory"
    corrections.mkdir()
    for task in THREE[:2]:
        (corrections / f"{task}.md").write_text(f"# {task}: task memory\n\nlift 8 cm\n")
    fe.ecc.set_scenario({"default": {"kind": "solve", "still_from": 2}})
    config = _config(fe, ["brace_lite", "hsp_lite"])
    raw = json.loads(config.read_text())
    raw["final_test"]["arms"].update(
        brace_lite=LITE_ARMS["brace_lite"],
        # Timed replanning every 1800 s x 1e-6: due at nearly every request of a fake episode.
        hsp_lite={**LITE_ARMS["hsp_lite"], "time_replan_frac": 1e-6},
    )
    raw["final_test"]["products"] = {
        "s1": str(fe.s1),
        "s3_corrections": str(corrections),
    }
    config.write_text(json.dumps(raw, indent=2))
    plan = fe.cli("plan", "--config", str(config), "--run-id", "ft1")
    assert plan.returncode == 0, plan.stderr
    # The plan shows the first launch (either lite arm): its trigger settings are there.
    assert "    ECC_RC_MAX_SHARE=1.0\n" in plan.stdout
    assert (
        "    ECC_RC_STALL=" in plan.stdout and "    ECC_RC_MAX_VETOES=" in plan.stdout
    )
    proc = fe.go(config)
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    reasons = {}
    for path in (fe.run_root() / "cells").glob("*/episode.json"):
        record = json.loads(path.read_text())
        assert record["valid"] and record["evidence_ok"], (
            path.parent.name,
            record["episode"]["evidence"],
        )
        log = rows(path.parent / "try1" / "escalation.jsonl")
        config_row = log[0]["config"]
        assert config_row["corrections_chars"] == len(
            f"# {record['task']}: task memory\n\nlift 8 cm"
        )
        assert config_row["max_share"] == 1.0
        reasons.setdefault(record["arm"], set()).update(
            r["reason"] for r in log if r.get("role") == "senior"
        )
        if record["arm"] == "brace_lite":
            assert (config_row["stall"], config_row["max_vetoes"]) == ("first_frame", 1)
        else:
            assert (config_row["stall"], config_row["max_vetoes"]) == ("off", 0)
            assert config_row["time_replan_s"] == pytest.approx(0.0018)
    assert {"plan", "stall"} <= reasons["brace_lite"]
    assert {"plan", "time_replan"} <= reasons["hsp_lite"]
    assert "stall" not in reasons["hsp_lite"]
    # The replay catches a stall window that is not one, a replanning logged before
    # its time, and a stall turn of an arm whose stall trigger is off.
    edits = (
        ("brace_lite", "stall", lambda r: r["seen"].update(max_disp_m=0.02)),
        (
            "hsp_lite",
            "time_replan",
            lambda r: r["seen"].update(due_s=r["seen"]["due_s"] + 5),
        ),
        ("hsp_lite", "time_replan", lambda r: r.update(reason="stall")),
    )
    cfg = C.load_config(config)
    for arm, reason, edit in edits:
        job = next((fe.run_root() / "cells").glob(f"{arm}__*/episode.json")).parent
        log = rows(job / "try1" / "escalation.jsonl")
        edit(
            next(r for r in log if r.get("role") == "senior" and r["reason"] == reason)
        )
        tampered = tmp_path / f"{arm}_tampered.jsonl"
        tampered.write_text("".join(json.dumps(r) + "\n" for r in log))
        task = json.loads((job / "episode.json").read_text())["task"]
        lite = raw["final_test"]["arms"][arm]
        want = HE.expected_routing(
            cfg,
            HE.Rule(plan=lite["plan"], checkin=lite["checkin"], errors=lite["errors"]),
            corrections_text=(corrections / f"{task}.md").read_text(),
            lite=FT.lite_knobs(lite, 1800),
        )
        assert HE.check_escalation(job / "try1" / "escalation.jsonl", want)["ok"], arm
        assert not HE.check_escalation(tampered, want)["ok"], (arm, reason)


def test_new_rule_arms_run_with_their_evidence(fe, tmp_path):
    """The Qwen API-wait rule in [episode.env]: COPE's batch rows and hsp_lite's active clock, replayed."""
    corrections = tmp_path / "senior_memory"
    corrections.mkdir()
    for task in THREE[:2]:
        (corrections / f"{task}.md").write_text(f"# {task}: task memory\n\nlift 8 cm\n")
    fe.ecc.set_scenario({"default": {"kind": "solve", "still_from": 2}})
    config = _config(fe, ["brace_lite", "hsp_lite", "cope"])
    raw = json.loads(config.read_text())
    raw["final_test"]["arms"].update(
        brace_lite=LITE_ARMS["brace_lite"],
        hsp_lite={**LITE_ARMS["hsp_lite"], "time_replan_frac": 1e-6},
    )
    raw["final_test"]["products"] = {
        "s1": str(fe.s1),
        "s3_corrections": str(corrections),
    }
    raw["episode"]["env"].update(
        RPENT_QWEN_WAIT="1",
        RPENT_QWEN_WAIT_F="0.0,0.3036,0.0604,1.3739",
        RPENT_QWEN_WAIT_WALL_FACTOR="3",
    )
    config.write_text(json.dumps(raw, indent=2))
    proc = fe.go(config)
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    seen_batch = seen_clock = 0
    for path in (fe.run_root() / "cells").glob("*/episode.json"):
        record = json.loads(path.read_text())
        assert record["valid"] and record["evidence_ok"], (
            path.parent.name,
            record["episode"]["evidence"],
        )
        try_dir = path.parent / "try1"
        log = rows(try_dir / "escalation.jsonl")
        assert (try_dir / "request_clock.jsonl").is_file()
        if record["arm"] == "cope":
            assert log[0]["config"]["qwen_wait_batch"] == "max_F"
            seen_batch += sum(1 for r in log if "cope_batch" in r)
        if record["arm"] == "hsp_lite":
            assert log[0]["config"]["time_replan_clock"] == "active_new"
            seen_clock += sum(
                1
                for r in log
                if r.get("reason") == "time_replan"
                and r["seen"]["clock"] == "active_new"
            )
    assert seen_batch >= 4 and seen_clock >= 1
