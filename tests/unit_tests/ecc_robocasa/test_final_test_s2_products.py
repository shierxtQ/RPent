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

"""Arms on their own stage-2 product (``s2_product`` and ``[final_test.s2_products]``), offline.

Validation, reading and recording both products, each arm's knobs, launch environment
and escalation check, the dry run, and fake runs of two arms on two products (fake
episodes that drive RPent's real escalation wrapper). No model request.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import final_test as FT
from scripts.ecc_robocasa import hybrid_episode as HE
from scripts.ecc_robocasa import stage1 as S1
from tests.unit_tests.ecc_robocasa.conftest import TASKS
from tests.unit_tests.ecc_robocasa.test_final_test_runner import (
    ARMS,
    RUNGS,
    THREE,
    FinalEnv,
    _stage,
)

#: The second product's rungs: tasks 0, 2, 5, 6 and 7 get another rung than ``RUNGS``.
RUNGS_T2 = [4, 6, 2, 3, 5, 1, 6, 2, 1, 3]
T2_ARM = {
    "planner": "hybrid",
    "memory": "s1",
    "rule": "s2",
    "corrections": "none",
    "s2_product": "s2t2",
}
PAIR_ARMS = {**ARMS, "s2t2_rules": T2_ARM}
#: Expected knob keys of an arm without an explicit ``s2_product`` override.
OLD_KNOBS = {
    "arm",
    "planner",
    "escalation",
    "memory",
    "memory_dir",
    "timeout_s",
    "plan",
    "checkin",
    "errors",
    "rung",
    "rule_source",
    "corrections",
}


@pytest.fixture
def pfe(ecc, tmp_path):
    """FinalEnv plus a second stage-2 product (two successes in a row, other rungs)."""
    fe = FinalEnv(ecc, tmp_path)
    fe.s2t2 = fe.s2_product(
        tmp_path / "products" / "s2t2" / "product", fe.s1_hash, RUNGS_T2, accept=2
    )

    def config(*, arms=("s2_rules", "s2t2_rules"), named=None, **ft):
        path = fe.config(arms=arms, **ft)
        raw = json.loads(path.read_text())
        raw["final_test"]["arms"] = PAIR_ARMS
        raw["final_test"]["s2_products"] = (
            {"s2t2": str(fe.s2t2)} if named is None else named
        )
        path.write_text(json.dumps(raw, indent=2))
        return path

    fe.pair_config = config
    return fe


def _rule(rungs: list[int], task: str) -> HE.Rule:
    return HE.LEADER_LADDER[rungs[TASKS.index(task)] - 1]


# -- validation ------------------------------------------------------------------------


def test_an_arm_may_name_its_own_stage2_product():
    FT.validate_arm("s2t2_rules", T2_ARM)
    FT.validate_arm("s2t2.v2", {**T2_ARM, "s2_product": "s2t2-v2.b", "note": "x"})
    cfg = {
        "final_test": {
            **FT.FT_DEFAULTS,
            "arms": {"s2t2_rules": T2_ARM},
            "s2_products": {"s2t2": "/p/s2t2/product", "unused": "/p/other"},
        }
    }
    FT.validate_final_test(cfg)  # a name no arm uses is a machine value like products


@pytest.mark.parametrize(
    "arm, message",
    [
        (
            {"planner": "qwen", "memory": "cloud", "s2_product": "s2t2"},
            "hybrid arm with rule 's2'",
        ),
        (
            {"planner": "gpt6", "memory": "cloud", "s2_product": "s2t2"},
            "hybrid arm with rule 's2'",
        ),
        (
            {
                "planner": "hybrid",
                "memory": "s1",
                "rule": "fixed",
                "plan": True,
                "checkin": 6,
                "errors": 2,
                "s2_product": "s2t2",
            },
            "hybrid arm with rule 's2'",
        ),
        ({**T2_ARM, "s2_product": ""}, "must be a name"),
        ({**T2_ARM, "s2_product": "a__b"}, "must be a name"),
        ({**T2_ARM, "s2_product": "../s2t2"}, "must be a name"),
        ({**T2_ARM, "s2_product": 2}, "must be a name"),
        ({**T2_ARM, "corrections": "s3"}, "cannot take corrections 's3'"),
    ],
)
def test_invalid_uses_of_s2_product_are_refused(arm, message):
    with pytest.raises(ValueError, match=message):
        FT.validate_arm("arm_1", arm)


@pytest.mark.parametrize(
    "named, message",
    [
        ({"other": "/p"}, "'s2t2' is not a name of final_test.s2_products"),
        (None, "'s2t2' is not a name of final_test.s2_products"),
        ("/p/s2t2/product", "must map names"),
        ({"s2t2": "/p", "a/b": "/q"}, "must map names"),
        ({"s2t2": ""}, "must map names"),
        ({"s2t2": 3}, "must map names"),
    ],
)
def test_the_s2_products_table_is_validated(named, message):
    ft = {**FT.FT_DEFAULTS, "arms": {"s2t2_rules": T2_ARM}}
    if named is not None:
        ft["s2_products"] = named
    with pytest.raises(ValueError, match=message):
        FT.validate_final_test({"final_test": ft})


def test_an_empty_table_is_no_table_and_paths_expand(pfe):
    plain = pfe.config(arms=("s2_rules",))
    raw = json.loads(plain.read_text())
    raw["final_test"]["s2_products"] = {}
    empty = pfe.root / "empty.json"
    empty.write_text(json.dumps(raw))
    a, b = FT.load_config(plain), FT.load_config(empty)
    assert "s2_products" not in b["final_test"]
    assert C.config_hash(a) == C.config_hash(b)
    named = FT.load_config(pfe.pair_config(named={"s2t2": "~/products/s2t2"}))
    assert named["final_test"]["s2_products"]["s2t2"] == str(
        Path("~/products/s2t2").expanduser()
    )


# -- reading, snapshots, knobs ---------------------------------------------------------


def test_each_arm_reads_its_own_product_and_both_are_recorded(pfe):
    stage = _stage(pfe, pfe.pair_config(seeds=(1,)))
    inputs = stage.inputs
    assert inputs["sources"]["s2"]["product"] == str(pfe.s2)
    named = inputs["s2_products"]["s2t2"]
    assert (named["kind"], named["product"]) == ("product", str(pfe.s2t2))
    assert named["product_json_sha256"] == C.sha256_file(pfe.s2t2 / "RULES.json")
    assert sorted(inputs["rules"]) == sorted(named["rules"]) == sorted(THREE)
    base = stage.layout.root / "inputs"
    for task in THREE:
        first, second = inputs["rules"][task], named["rules"][task]
        assert first["rung"] == RUNGS[TASKS.index(task)]
        assert second["rung"] == RUNGS_T2[TASKS.index(task)]
        assert first["sha256"] != second["sha256"]  # successes_required differs
        snap = Path(second["snapshot"])
        assert snap == base / "s2_products" / "s2t2" / f"{task}.json"
        assert (
            C.sha256_file(snap)
            == second["sha256"]
            == C.sha256_file(pfe.s2t2 / "rules" / f"{task}.json")
        )
        assert not os.access(snap, os.W_OK)
    recorded = json.loads((stage.layout.root / "inputs.json").read_text())
    assert recorded["s2_products"]["s2t2"]["rules"] == named["rules"]
    assert FT.verify_snapshot(stage.layout, inputs) == []
    for job in stage.jobs():
        k = stage.knobs[job.job_id]
        arm = job.meta["arm"]
        rungs, rules = (
            (RUNGS_T2, named["rules"])
            if arm == "s2t2_rules"
            else (RUNGS, inputs["rules"])
        )
        rule = _rule(rungs, job.task)
        assert (k["plan"], k["checkin"], k["errors"], k["rung"]) == (
            rule.plan,
            rule.checkin,
            rule.errors,
            rungs[TASKS.index(job.task)],
        )
        assert k["rule_source"] == f"s2 {rules[job.task]['sha256'][:16]}"
        if arm == "s2t2_rules":
            assert set(k) == OLD_KNOBS | {"s2_product"} and k["s2_product"] == "s2t2"
        else:
            assert set(k) == OLD_KNOBS
        assert stage.expected(job) == HE.expected_routing(stage.cfg, rule)
        endpoint = C.Endpoint("gpu4", 4, 29999, 2)
        env = FT.cell_env(stage.cfg, job, 1, endpoint, k, parent={"PATH": "/bin"})
        assert (env["ECC_RC_PLAN"], env["ECC_RC_CHECKIN"], env["ECC_RC_ERRORS"]) == (
            "1" if rule.plan else "0",
            str(rule.checkin),
            str(rule.errors),
        )
    # a changed rule snapshot of the named product is a changed run
    snap = Path(named["rules"]["CloseFridge"]["snapshot"])
    S1._make_writable(base)
    snap.write_text("{}")
    assert "inputs/ changed since the run was created" in FT.verify_snapshot(
        stage.layout, inputs
    )


def test_the_other_arms_knobs_and_inputs_stay_as_without_the_option(pfe):
    alone = _stage(pfe, pfe.config(arms=("s2_rules", "s3_rules_corr"), seeds=(1,)))
    plain = {j: dict(k) for j, k in alone.knobs.items()}
    record = json.loads((alone.layout.root / "inputs.json").read_text())
    assert "s2_products" not in record
    both = _stage(
        pfe,
        pfe.pair_config(arms=("s2_rules", "s3_rules_corr", "s2t2_rules"), seeds=(1,)),
    )
    mine = {j: k for j, k in both.knobs.items() if not j.startswith("s2t2_rules__")}
    assert mine == plain
    # products.s2 is read (and its rules recorded) exactly as before
    assert both.inputs["rules"] == alone.inputs["rules"]
    assert both.inputs["sources"]["s2"] == alone.inputs["sources"]["s2"]


def test_an_arm_needs_no_products_s2_when_it_names_its_own(pfe):
    products = {"s1": str(pfe.s1), "s2": "", "s3": ""}
    config = pfe.pair_config(arms=("s2t2_rules",), seeds=(1,), products=products)
    proc = pfe.cli("plan", "--config", str(config))
    assert proc.returncode == 0, proc.stderr
    assert "(product s2_products.s2t2): 3 tasks" in proc.stdout
    assert "(product): " not in proc.stdout
    stage = _stage(pfe, config)
    assert stage.inputs["rules"] == {} and "s2" not in stage.inputs["sources"]


def test_named_products_must_verify_and_chain(pfe):
    other = pfe.s2_product(pfe.root / "products" / "s2_other" / "product", "0" * 64)
    config = pfe.pair_config(seeds=(1,), named={"s2t2": str(other)})
    proc = pfe.cli("plan", "--config", str(config))
    assert proc.returncode != 0 and "do not chain" in proc.stderr
    assert "s2_products.s2t2: the S2 rules were searched on S1 corpus 000000000000" in (
        proc.stderr
    )
    config = pfe.pair_config(
        seeds=(1,), named={"s2t2": str(other)}, allow_product_mismatch=True
    )
    proc = pfe.cli("plan", "--config", str(config))
    assert proc.returncode == 0, proc.stderr
    assert "WARNING  s2_products.s2t2: the S2 rules were searched on S1" in proc.stdout
    S1._make_writable(other / "rules")
    (other / "rules" / "CloseFridge.json").write_text("{}")
    proc = pfe.cli("plan", "--config", str(config))
    assert proc.returncode != 0
    assert "final_test.s2_products.s2t2: the s2 product" in proc.stderr
    assert "does not verify" in proc.stderr
    proc = pfe.cli("plan", "--config", str(pfe.pair_config(named={"other": "/p"})))
    assert proc.returncode != 0
    assert "s2_product 's2t2' is not a name of final_test.s2_products" in proc.stderr


def test_plan_shows_each_arms_product(pfe):
    proc = pfe.cli("plan", "--config", str(pfe.pair_config()), "--run-id", "ft1")
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    one = C.sha256_file(pfe.s2 / "RULES.json")[:16]
    two = C.sha256_file(pfe.s2t2 / "RULES.json")[:16]
    assert f"s2 rules {pfe.rules} (product): 3 tasks; per rung 1: 1, 2: 1, 6: 1" in out
    assert (
        f"s2 rules {pfe.s2t2 / 'rules'} (product s2_products.s2t2): 3 tasks; "
        "per rung 2: 1, 4: 1, 6: 1"
    ) in out
    assert (
        f"s2 product of arm s2_rules: products.s2 = {pfe.s2} (RULES.json sha256 {one})"
        in out
    )
    assert (
        f"s2 product of arm s2t2_rules: s2_products.s2t2 = {pfe.s2t2} "
        f"(RULES.json sha256 {two})"
    ) in out
    assert (
        'arm s2t2_rules: {"corrections": "none", "memory": "s1", "planner": "hybrid", '
        '"rule": "s2", "s2_product": "s2t2"}'
    ) in out
    assert (
        "3 tasks (atomic 3) x seeds [1, 2] x 1 repeat(s) = 6 cells; 2 arms; 12 episodes"
        in out
    )
    first = [line for line in out.splitlines() if "__CloseBlenderLid_s1_r1:" in line]
    assert len(first) == 2
    for line in first:
        rung = (RUNGS_T2 if line.strip().startswith("s2t2_rules") else RUNGS)[0]
        assert f"(rung {rung}, s2 " in line
        assert ("of s2_products.s2t2" in line) == line.strip().startswith("s2t2_rules")
    assert not pfe.run_root().exists()
    plain = pfe.cli("plan", "--config", str(pfe.config(arms=("s2_rules",))))
    assert plain.returncode == 0 and "s2 product of arm" not in plain.stdout


# -- runs ------------------------------------------------------------------------------


def test_two_arms_on_two_products_run_interleaved_with_their_own_rules(pfe):
    pfe.ecc.set_scenario(
        {
            "s2t2_rules": {"kind": "solve", "requests": 16},
            "s2_rules:CloseFridge": {"kind": "solve", "requests": 16},
            "default": {"kind": "fail", "requests": 16},
        }
    )
    config = pfe.pair_config(pairs=[["s2t2_rules", "s2_rules"]])
    proc = pfe.go(config)
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    stage = _stage(pfe, config)
    launches = [r["job"] for r in pfe.progress() if r.get("event") == "launch"]
    assert launches == [
        j.job_id for j in stage.jobs()
    ]  # the arms of a cell next to each other
    starts = {
        (e["job"], e["try"]): e["env"]
        for e in pfe.ecc.events()
        if e.get("event") == "start"
    }
    for job in stage.jobs():
        arm = job.meta["arm"]
        rule = _rule(RUNGS_T2 if arm == "s2t2_rules" else RUNGS, job.task)
        record = pfe.record(job.job_id)
        assert record["valid"] and record["evidence_ok"], record
        assert record["success"] == (arm == "s2t2_rules" or job.task == "CloseFridge")
        knobs = record["knobs"]
        assert (knobs["plan"], knobs["checkin"], knobs["errors"]) == (
            rule.plan,
            rule.checkin,
            rule.errors,
        )
        assert knobs.get("s2_product") == ("s2t2" if arm == "s2t2_rules" else None)
        env = starts[(job.job_id, 1)]
        assert (env["ECC_RC_PLAN"], env["ECC_RC_CHECKIN"], env["ECC_RC_ERRORS"]) == (
            "1" if rule.plan else "0",
            str(rule.checkin),
            str(rule.errors),
        )
        rows = (Path(record["final_try_dir"]) / "escalation.jsonl").read_text()
        config_row = json.loads(rows.splitlines()[0])["config"]
        assert (config_row["plan"], config_row["checkin"], config_row["errors"]) == (
            rule.plan,
            rule.checkin,
            rule.errors,
        )
    manifest = json.loads((pfe.run_root() / "manifest.json").read_text())
    assert manifest["arms"]["s2t2_rules"]["s2_product"] == "s2t2"
    by_arm = manifest["arm_s2_products"]
    assert by_arm["s2_rules"]["from"] == "products.s2"
    assert by_arm["s2_rules"]["product"] == str(pfe.s2)
    assert by_arm["s2t2_rules"]["from"] == "s2_products.s2t2"
    assert by_arm["s2t2_rules"]["product"] == str(pfe.s2t2)
    assert by_arm["s2t2_rules"]["product_json_sha256"] == C.sha256_file(
        pfe.s2t2 / "RULES.json"
    )
    inputs = json.loads((pfe.run_root() / "inputs.json").read_text())
    snaps = sorted(
        Path(r["snapshot"]).name
        for r in inputs["s2_products"]["s2t2"]["rules"].values()
    )
    assert snaps == sorted(f"{t}.json" for t in THREE)
    score = pfe.cli(
        "score",
        "--config",
        str(config),
        "--run-id",
        "ft1",
        "--json",
        str(pfe.root / "s.json"),
    )
    assert score.returncode == 0, score.stderr
    (pair,) = json.loads((pfe.root / "s.json").read_text())["pairs"]
    assert (pair["a"], pair["b"], pair["cells"]) == ("s2t2_rules", "s2_rules", 6)
    assert (pair["all"]["a_success"], pair["all"]["b_success"]) == (6, 2)
    assert (pair["all"]["a_only"], pair["all"]["b_only"]) == (4, 0)
    again = pfe.go(config)  # a resume rebuilds the same knobs from inputs.json
    assert "runner finished: done" in again.stdout, again.stdout + again.stderr
    manifest = json.loads((pfe.run_root() / "manifest.json").read_text())
    assert [h["event"] for h in manifest["history"]] == ["created", "resumed"]
    status = pfe.cli("status", "--config", str(config), "--run-id", "ft1")
    assert status.returncode == 0 and "12/12 episodes final" in status.stdout
    rule_file = pfe.run_root() / "inputs" / "s2_products" / "s2t2" / "CloseFridge.json"
    rule_file.parent.chmod(0o755)
    rule_file.chmod(0o644)
    rule_file.write_text("{}")
    proc = pfe.cli("run", "--config", str(config), "--run-id", "ft1", "--go")
    assert proc.returncode != 0 and "inputs/ changed" in proc.stderr


def test_an_episode_launched_with_the_other_products_rule_is_a_mismatch(pfe):
    """The escalation log is checked against the arm's own product: K 12 (s2_full's
    rung 2) in an s2t2 episode whose rule is rung 4 (K 6) stops the run."""
    job = "s2t2_rules__CloseBlenderLid_s1_r1"
    assert _rule(RUNGS, "CloseBlenderLid").checkin == 12
    assert _rule(RUNGS_T2, "CloseBlenderLid").checkin == 6
    pfe.ecc.set_scenario(
        {
            job: [
                {"kind": "solve", "requests": 16, "bug": {"checkin": 12}},
                {"kind": "solve", "requests": 16},
            ],
            "default": {"kind": "fail", "requests": 16},
        }
    )
    config = pfe.pair_config(tasks=THREE[:1], seeds=(1,))
    proc = pfe.go(config)
    assert "runner finished: stopped" in proc.stdout, proc.stdout + proc.stderr
    stop = json.loads((pfe.run_root() / "STOP").read_text())
    assert stop["reason"] == "escalation evidence mismatch" and stop["job"] == job
    state = pfe.state(job)
    assert state["final"] is None and state["tries"][0]["class"] == "infra"
    assert state["tries"][0]["cause"].startswith("evidence_mismatch")
    evidence = json.loads(
        (pfe.run_root() / "cells" / job / "try1.evidence.json").read_text()
    )
    assert not evidence["ok"]
    assert any("checkin=12, expected 6" in p for p in evidence["problems"]), evidence
    (pfe.run_root() / "STOP").unlink()
    proc = pfe.go(config)
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    assert pfe.record(job)["evidence_ok"] and pfe.record(job)["success"]
