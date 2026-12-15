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

"""Stage 2 with ``successes_to_accept = 2`` and fake hybrid cells: two valid successes in a
row accept a rung, a valid failure moves on; the episode counts of the ECC rule's
threshold-2 runs, attempt order across tasks, resume between attempts, blocked attempts,
the frozen product and its readers (verify, the final test, stage 3)."""

from __future__ import annotations

import json
import os
import shutil
import signal
import stat
import sys
from pathlib import Path

import pytest

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import final_test as FT
from scripts.ecc_robocasa import hybrid_episode as HE
from scripts.ecc_robocasa import stage2 as S2
from scripts.ecc_robocasa import stage3 as S3
from tests.unit_tests.ecc_robocasa.conftest import TASKS
from tests.unit_tests.ecc_robocasa.s2_support import S2Env, build_s1_product

LADDER = [r.config_name(i) for i, r in enumerate(HE.LEADER_LADDER, 1)]
FAIL, SOLVE = {"kind": "fail"}, {"kind": "solve"}
#: task -> (scenario, rung, rule_source, [(rung, attempt, success) per valid episode]).
PATTERNS = {
    # c1 S S: accepted after 2 episodes.
    "CloseBlenderLid": (
        {"r1": SOLVE},
        1,
        "consecutive_successes",
        [(1, 1, True), (1, 2, True)],
    ),
    # c1 F, c2 S S: 3 episodes; an infrastructure retry of c2's first attempt does not count.
    "CloseFridge": (
        {"r1": FAIL, "r2a1": [{"kind": "infra"}, SOLVE], "r2a2": SOLVE},
        2,
        "consecutive_successes",
        [(1, 1, False), (2, 1, True), (2, 2, True)],
    ),
    # c1 F, c2 F (a planner timeout), c3 S S: 4 episodes.
    "CloseToasterOvenDoor": (
        {"r1": FAIL, "r2": {"kind": "timeout"}, "r3": SOLVE},
        3,
        "consecutive_successes",
        [(1, 1, False), (2, 1, False), (3, 1, True), (3, 2, True)],
    ),
    # c1 S F, c2-c4 F, c5 S S: 7 episodes with one S F.
    "CoffeeSetupMug": (
        {"r1a1": SOLVE, "r5": SOLVE, "default": FAIL},
        5,
        "consecutive_successes",
        [(1, 1, True), (1, 2, False)]
        + [(k, 1, False) for k in (2, 3, 4)]
        + [(5, 1, True), (5, 2, True)],
    ),
    # every rung fails: the fallback rung after 6 episodes.
    "NavigateKitchen": (
        FAIL,
        6,
        "fallback_all_failed",
        [(k, 1, False) for k in range(1, 7)],
    ),
    # c3 S F and every other rung F: the fallback rung after 7 episodes.
    "OpenCabinet": (
        {"r3a1": SOLVE, "default": FAIL},
        6,
        "fallback_all_failed",
        [(1, 1, False), (2, 1, False), (3, 1, True), (3, 2, False)]
        + [(k, 1, False) for k in (4, 5, 6)],
    ),
}
PATTERN_TEXT = {
    "CloseBlenderLid": "c1 S S",
    "CloseFridge": "c1 F | c2 S S",
    "CloseToasterOvenDoor": "c1 F | c2 F | c3 S S",
    "CoffeeSetupMug": "c1 S F | c2 F | c3 F | c4 F | c5 S S",
    "NavigateKitchen": "c1 F | c2 F | c3 F | c4 F | c5 F | c6 F",
    "OpenCabinet": "c1 F | c2 F | c3 S F | c4 F | c5 F | c6 F",
}
TWO = {"successes_to_accept": 2}


def _job(task: str, rung: int, attempt: int) -> str:
    return f"{task}__r{rung}a{attempt}"


def _launched(s2: S2Env, task: str) -> list[str]:
    return [
        e["job"]
        for e in s2.progress()
        if e.get("event") == "launch" and e["job"].startswith(f"{task}__r")
    ]


@pytest.fixture(scope="module")
def s1(tmp_path_factory):
    env, product = build_s1_product(tmp_path_factory.mktemp("s1"), TASKS[:6])
    yield env, product
    env.cleanup()


@pytest.fixture(scope="module")
def searched(s1, tmp_path_factory):
    """The patterns above, searched once with two successes to accept."""
    env = S2Env(tmp_path_factory.mktemp("s2t2"), *s1)
    env.set_scenario({task: spec for task, (spec, *_) in PATTERNS.items()})
    env.config(
        tasks=list(PATTERNS), max_slots=4, endpoints=((4, 2), (7, 2)), stage2=TWO
    )
    proc = env.go(timeout=300)
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    yield env
    env.cleanup()


@pytest.fixture
def s2(s1, tmp_path):
    env = S2Env(tmp_path, *s1)
    yield env
    env.cleanup()


# -- the threshold-2 search ----------------------------------------------------------


def test_episode_counts_and_rules_follow_two_successes_in_a_row(searched):
    for task, (_, rung, source, history) in PATTERNS.items():
        rule = searched.rule(task)
        assert (rule["rung"], rule["rule_source"], rule["episodes"]) == (
            rung,
            source,
            len(history),
        ), task
        assert rule["solved_in_search"] is (source == "consecutive_successes")
        assert rule["successes_required"] == 2 and rule["schema"] == S2.RULE_SCHEMA
        assert rule["config"] == LADDER[rung - 1] and rule["ladder"] == LADDER
        assert rule["rule"] == HE.LEADER_LADDER[rung - 1].as_json()
        assert rule["search_seed"] == 11
        assert [(h["rung"], h["attempt"], h["success"]) for h in rule["history"]] == (
            history
        ), task
        assert [h["config"] for h in rule["history"]] == [
            LADDER[k - 1] for k, _, _ in history
        ]
        assert rule["gpt_calls_in_search"] == sum(
            h["gpt_calls"] for h in rule["history"]
        )
    assert searched.rule("CloseFridge")["launches"] == 4
    assert [
        h["termination_reason"]
        for h in searched.rule("CloseToasterOvenDoor")["history"]
    ] == ["completed", "planner_timeout", "completed", "completed"]
    retried = searched.record("CloseFridge", 2, 1)
    assert (retried["attempt"], retried["launches"], retried["infra_retries"]) == (
        1,
        2,
        1,
    )
    assert retried["valid"] and retried["success"] and retried["evidence"]["ok"]


def test_attempts_run_one_after_another_with_their_rungs_rule_and_seed(searched):
    expected = {
        "CloseBlenderLid": ["r1a1", "r1a2"],
        "CloseFridge": ["r1a1", "r2a1", "r2a1", "r2a2"],
        "CloseToasterOvenDoor": ["r1a1", "r2a1", "r3a1", "r3a2"],
        "CoffeeSetupMug": ["r1a1", "r1a2", "r2a1", "r3a1", "r4a1", "r5a1", "r5a2"],
        "NavigateKitchen": ["r1a1", "r2a1", "r3a1", "r4a1", "r5a1", "r6a1"],
        "OpenCabinet": ["r1a1", "r2a1", "r3a1", "r3a2", "r4a1", "r5a1", "r6a1"],
    }
    for task, jobs in expected.items():
        assert _launched(searched, task) == [f"{task}__{j}" for j in jobs], task
        mine = [
            e["event"]
            for e in searched.progress()
            if e.get("event") in ("launch", "done")
            and e.get("job", "").startswith(f"{task}__r")
        ]
        assert mine == ["launch", "done"] * len(jobs), task  # never two at once
    for e in [e for e in searched.events() if e["event"] == "start"]:
        rule = HE.LEADER_LADDER[e["rung"] - 1]
        assert (e["plan"], e["checkin"], e["errors"]) == (
            rule.plan,
            rule.checkin,
            rule.errors,
        ), e
        assert (e["seed"], e["memory"], e["timeout"]) == (
            11,
            str(searched.product / "corpus"),
            "1800",
        )
    # Attempts never launched are final without a try: the rest of a failed rung, and
    # everything after an accepted rung.
    skipped = searched.state("CloseFridge", 1, 2)
    assert skipped["tries"] == [] and skipped["final"]["class"] == "skipped"
    assert (skipped["final"]["after_rung"], skipped["final"]["after_attempt"]) == (1, 1)
    for k in range(2, 7):
        for a in (1, 2):
            state = searched.state("CloseBlenderLid", k, a)
            assert state["tries"] == [] and state["final"]["class"] == "skipped"
            assert state["final"]["after_rung"] == 1
    assert searched.state("CoffeeSetupMug", 1, 2)["final"]["class"] == "valid"
    assert not (searched.run_root / "state" / "jobs" / "CloseFridge__r1.json").exists()


def test_status_shows_each_rungs_attempts(searched):
    status = searched.cli("status", "--tasks-table")
    assert status.returncode == 0, status.stderr
    out = status.stdout
    assert "[####################] 6/6 tasks with a rule" in out
    assert "rule from 2 valid successes in a row at that rung" in out
    rows = {line.split()[1]: line for line in out.splitlines() if " decided " in line}
    for task, (_, rung, source, _) in PATTERNS.items():
        assert f" {PATTERN_TEXT[task]} " in rows[task], rows[task]
        assert rows[task].rstrip().endswith(f"{LADDER[rung - 1]} ({source})")
    line = next(
        row for row in out.splitlines() if row.strip().startswith("atomic")
    ).split()
    # decided 6/6; r1..r6 = 1 1 1 0 1 0, two fallbacks; one infra retry; 29 episodes.
    assert line[1] == "6/6" and line[5:14] == "1 1 1 0 1 0 2 1 29".split()
    assert "launches: 30 of ceiling 90" in out  # 6 x 6 x 2 + 6 x 2 infra + 6


def test_the_frozen_product_verifies_and_loads(searched, tmp_path):
    product = searched.run_root / "product"
    assert S2.verify(product)["ok"]
    doc = json.loads((product / "RULES.json").read_text())
    assert doc["schema"] == S2.PRODUCT_SCHEMA and doc["successes_to_accept"] == 2
    assert doc["summary"]["tasks"] == 6 and doc["summary"]["solved_in_search"] == 4
    assert (doc["summary"]["episodes"], doc["summary"]["launches"]) == (29, 30)
    assert doc["summary"]["chosen_config_counts"] == {
        "c1_qwenplan_K12_N4": 1,
        "c2_gptplan_K12_N4": 1,
        "c3_qwenplan_K6_N4": 1,
        "c5_gptplan_K6_N3": 1,
        "c6_gptplan_K6_N2": 2,
    }
    assert doc["summary"]["by_split"]["atomic"] == {
        "c1_qwenplan_K12_N4": 1,
        "c2_gptplan_K12_N4": 1,
        "c3_qwenplan_K6_N4": 1,
        "c5_gptplan_K6_N3": 1,
        "c6_gptplan_K6_N2 (fallback_all_failed)": 2,
    }
    episodes = json.loads((product / "episodes.json").read_text())
    for task, (_, _, _, history) in PATTERNS.items():
        assert [(r["rung"], r["attempt"]) for r in episodes[task]] == [
            (k, a) for k, a, _ in history
        ]
    rules = S2.load_rules(product)
    assert rules["CoffeeSetupMug"] == HE.LEADER_LADDER[4]
    assert not (product / "rules" / "CoffeeSetupMug.json").stat().st_mode & stat.S_IWUSR
    rules_cli = searched.stage2("rules", str(product))
    assert rules_cli.returncode == 0 and "consecutive_successes" in rules_cli.stdout
    copy = tmp_path / "product"
    shutil.copytree(product, copy)
    (copy / "rules").chmod(0o755)
    path = copy / "rules" / "CloseFridge.json"
    path.chmod(0o644)
    path.write_text(path.read_text().replace('"rung": 2', '"rung": 1'))
    assert not S2.verify(copy)["ok"]


def test_the_final_test_and_stage3_read_the_product(searched, s1):
    product = searched.run_root / "product"
    cfg = json.loads(searched.config_path.read_text())
    tasks = list(PATTERNS)
    cfg["final_test"] = {
        "seeds": [1],
        "tasks": tasks,
        "run_arms": ["s2_rules"],
        "launcher": [
            sys.executable,
            str(Path(__file__).parent / "test_final_test_fake_cell.py"),
        ],
        "products": {"s1": str(s1[1]), "s2": str(product)},
        "arms": {
            "s2_rules": {
                "planner": "hybrid",
                "memory": "s1",
                "rule": "s2",
                "corrections": "none",
            }
        },
    }
    path = searched.root / "ft_config.json"
    path.write_text(json.dumps(cfg, indent=2))
    plan = FT.main(["plan", "--config", str(path), "--run-id", "ft_s2t2"])
    assert plan == 0
    ns = FT.argparse.Namespace(arms=None, tasks=None, seeds=None, repeats=0, limit=0)
    run_cfg = FT.stage_cfg(FT.apply_cli(FT.load_config(path), ns))
    run_tasks = FT.run_tasks(run_cfg)
    inputs = FT.read_inputs(run_cfg, ["s2_rules"], run_tasks)
    assert inputs["chain_problems"] == []
    jobs = FT.build_jobs(run_cfg, ["s2_rules"], run_tasks)
    layout = C.RunLayout(searched.root / "ft_probe")
    stage = FT.FinalTest(
        run_cfg, layout, jobs, FT.snapshot_inputs(layout, inputs, run_tasks)
    )
    by_task = {job.task: stage.knobs[job.job_id] for job in jobs}
    for task, (_, rung, source, _) in PATTERNS.items():
        rule = inputs["rules"][task]
        assert (rule["rung"], rule["rule_source"]) == (rung, source)
        assert rule["solved_in_search"] is (source == "consecutive_successes")
        triple = HE.LEADER_LADDER[rung - 1]
        knobs = by_task[task]
        assert (knobs["plan"], knobs["checkin"], knobs["errors"], knobs["rung"]) == (
            triple.plan,
            triple.checkin,
            triple.errors,
            rung,
        )
    s3_rules, info = S3.rules_input(
        {
            "stage3": {
                "s2_product": str(product),
                "s2_rules": "",
                "s2_rule_name": "{task}.json",
            }
        },
        [("atomic", t) for t in tasks],
    )
    assert info["kind"] == "s2_product" and info["seed"] == 11
    assert s3_rules == {t: HE.LEADER_LADDER[PATTERNS[t][1] - 1] for t in tasks}
    assert (
        info["s1_corpus_tree_sha256"]
        == json.loads((s1[1] / "PRODUCT.json").read_text())["corpus_tree_sha256"]
    )


# -- configuration, plan, order, resume, blocked attempts --------------------------------


def test_config_refuses_bad_thresholds_and_the_plan_shows_the_rule(s2):
    for value in (0, -1, True, "2", 1.5):
        s2.config(tasks=TASKS[:1], stage2={"successes_to_accept": value})
        proc = s2.cli("plan")
        assert proc.returncode != 0, value
        assert "stage2.successes_to_accept must be a positive integer" in proc.stderr
    s2.config(tasks=TASKS[:2], stage2=TWO)
    proc = s2.cli("plan")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    assert (
        "budget   up to 2 per rung, at most 12; 2 valid successes in a row accept a rung, "
        "a valid failure moves on to the next rung; all fail -> rung 6" in out
    )
    assert "retries  infra 2, render 6 per attempt" in out
    assert "launch ceiling 30" in out  # 2 x 6 x 2 + 2 x 2 infra + 2
    assert f"{s2.run_root / 'tasks' / 'CloseBlenderLid' / 'r1a1' / 'try1'} " in out
    assert "    ECC_RC_CHECKIN=12" in out and "    ECC_RC_ERRORS=4" in out
    assert not s2.runs.exists()


def test_any_number_of_successes_in_a_row(s2):
    """N = 3: the ladder's eligibility and decisions on job states (nothing launched)."""
    cfg = S2.stage2_config(
        C.load_config(s2.config(tasks=TASKS[:1], stage2={"successes_to_accept": 3}))
    )
    task = TASKS[0]
    stage = S2.Stage2(
        cfg, C.RunLayout(s2.root / "probe"), [("atomic", task)], {"corpus": "/c"}
    )
    assert [j.job_id for j in stage.jobs()][:4] == [
        f"{task}__r1a1",
        f"{task}__r1a2",
        f"{task}__r1a3",
        f"{task}__r2a1",
    ]
    assert stage.budget_launches() == 18 and S2.budget(cfg)["episodes_per_task"] == (
        "up to 3 per rung, at most 18; 3 valid successes in a row accept a rung, "
        "a valid failure moves on to the next rung"
    )
    finals = {
        "S": {"class": "valid", "success": True},
        "F": {"class": "valid", "success": False},
        "X": {"class": "infra_exhausted", "success": False},
    }

    def states(marks: str) -> dict:
        """``"S S F | F"``: rung 1's attempts S, S, F, then rung 2's first F."""
        steps = [
            (k, a)
            for k, rung in enumerate(marks.split("|"), 1)
            for a, _ in enumerate(rung.split(), 1)
        ]
        marked = dict(zip(steps, marks.replace("|", " ").split())) if marks else {}
        return {
            j.job_id: {
                "tries": [],
                "final": finals.get(marked.get((j.meta["rung"], j.meta["attempt"]))),
            }
            for j in stage.jobs()
        }

    def eligible(marks: str) -> list[tuple[int, int]]:
        st = states(marks)
        return [
            (j.meta["rung"], j.meta["attempt"])
            for j in stage.jobs()
            if not st[j.job_id]["final"] and stage.eligible(j, st)
        ]

    for marks, runnable, decided in (
        ("", [(1, 1)], None),
        ("S", [(1, 2)], None),
        ("S S", [(1, 3)], None),
        ("S S S", [], ("consecutive_successes", 1, 3)),
        ("S S F", [(2, 1)], None),  # the third attempt failed: on to rung 2
        ("S F", [(2, 1)], None),  # rung 1's last attempt never runs
        ("F | S S S", [], ("consecutive_successes", 2, 3)),
        ("F | S X", [], ("blocked", 2, 2)),
        ("F | F | F | F | F | S S F", [], ("fallback_all_failed", 6, 0)),
    ):
        assert eligible(marks) == runnable, marks
        assert stage.decision_step(task, states(marks)) == decided, marks


def test_attempts_go_breadth_first_across_tasks(s2):
    a, b, c = TASKS[:3]
    s2.set_scenario(
        {
            a: {"r1": SOLVE},
            b: {"r1a1": SOLVE, "r1a2": FAIL, "r2": SOLVE},
            c: {"r1": FAIL, "r2": FAIL, "r3": SOLVE},
        }
    )
    s2.config(tasks=TASKS[:3], max_slots=1, stage2=TWO)
    proc = s2.go()
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    launches = [e["job"] for e in s2.progress() if e["event"] == "launch"]
    # One slot: every task's step s before any task's step s + 1 (step = rung, attempt).
    assert launches == [
        _job(a, 1, 1),
        _job(b, 1, 1),
        _job(c, 1, 1),
        _job(a, 1, 2),
        _job(b, 1, 2),
        _job(b, 2, 1),
        _job(c, 2, 1),
        _job(b, 2, 2),
        _job(c, 3, 1),
        _job(c, 3, 2),
    ]
    assert [s2.rule(t)["rung"] for t in (a, b, c)] == [1, 2, 3]
    assert [s2.rule(t)["episodes"] for t in (a, b, c)] == [2, 4, 4]


def test_a_runner_killed_between_attempts_resumes_without_running_one_twice(s2):
    done_first, adopted = TASKS[:2]
    s2.set_scenario(
        {
            # attempt 1 ends while no runner is alive: scored on resume, then attempt 2.
            done_first: {"r1a1": {"kind": "solve", "sleep_s": 0.5}, "r1a2": SOLVE},
            # attempt 1 still runs when the next runner starts: adopted, then rung 2.
            adopted: {"r1a1": {"kind": "fail", "sleep_s": 15.0}, "r2": SOLVE},
        }
    )
    s2.config(tasks=TASKS[:2], max_slots=2, stage2=TWO)
    runner = s2.popen_go()
    s2.wait_for(
        lambda: len([e for e in s2.events() if e["event"] == "start"]) == 2, timeout=120
    )
    os.killpg(os.getpgid(runner.pid), signal.SIGKILL)
    runner.wait(timeout=30)
    s2.wait_for(
        lambda: any(
            e["event"] == "end" and e["task"] == done_first for e in s2.events()
        ),
        timeout=60,
    )
    assert s2.state(done_first, 1, 1)["final"] is None  # finished, not yet scored
    proc = s2.go()
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    assert _launched(s2, done_first) == [
        _job(done_first, 1, 1),
        _job(done_first, 1, 2),
    ]
    assert _launched(s2, adopted) == [
        _job(adopted, 1, 1),
        _job(adopted, 2, 1),
        _job(adopted, 2, 2),
    ]
    assert {r["job"] for r in s2.progress() if r["event"] == "adopt"} == {
        _job(adopted, 1, 1)
    }
    for task, rung, episodes in ((done_first, 1, 2), (adopted, 2, 3)):
        rule = s2.rule(task)
        assert (rule["rung"], rule["episodes"], rule["launches"]) == (
            rung,
            episodes,
            episodes,
        )
        assert rule["rule_source"] == "consecutive_successes"
    assert s2.record(done_first, 1, 1)["evidence"]["ok"] is True
    assert (s2.run_root / "product" / "FROZEN").exists()


def test_a_stop_between_attempts_resumes_with_the_next_attempt(s2):
    task = TASKS[0]
    s2.set_scenario({task: {"r1a1": {"kind": "solve", "sleep_s": 2.0}, "r1a2": SOLVE}})
    s2.config(tasks=TASKS[:1], max_slots=1, stage2=TWO)
    runner = s2.popen_go()
    s2.wait_for(lambda: any(e["event"] == "start" for e in s2.events()), timeout=120)
    assert s2.cli("stop").returncode == 0
    out, _ = runner.communicate(timeout=120)
    assert "runner finished: stopped" in out
    assert s2.state(task, 1, 1)["final"]["success"] is True
    jobs = s2.run_root / "state" / "jobs"
    assert not (jobs / f"{_job(task, 1, 2)}.json").exists()  # never launched
    status = s2.cli("status", "--tasks-table").stdout
    row = next(line for line in status.splitlines() if f" {task} " in line)
    assert " queued " in row and " c1 S " in row and "rung 1 attempt 2" in row
    (s2.run_root / "STOP").unlink()
    proc = s2.go()
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    assert _launched(s2, task) == [_job(task, 1, 1), _job(task, 1, 2)]
    assert (s2.rule(task)["episodes"], s2.rule(task)["launches"]) == (2, 2)


def test_an_attempt_without_a_valid_result_blocks_its_task_until_unblocked(s2):
    unblocked, fallback = TASKS[:2]
    s2.set_scenario(
        {
            unblocked: {"r1a1": SOLVE, "r1a2": {"kind": "infra"}},
            fallback: {"r1": {"kind": "infra"}},
        }
    )
    s2.config(
        tasks=TASKS[:2],
        max_slots=2,
        stage2={**TWO, "infra_retries": 1},
        scheduler={"infra_breaker": 0},
    )
    proc = s2.go()
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    assert f"not frozen: blocked tasks ['{unblocked}', '{fallback}']" in proc.stdout
    assert s2.state(unblocked, 1, 2)["final"]["class"] == "infra_exhausted"
    for k, a in [(k, a) for k in range(2, 7) for a in (1, 2)]:
        mark = s2.state(unblocked, k, a)["final"]
        assert (mark["class"], mark["after_rung"], mark["after_attempt"]) == (
            "blocked",
            1,
            2,
        )
    marker = json.loads(
        (s2.run_root / "tasks" / unblocked / "blocked.json").read_text()
    )
    assert (marker["rung"], marker["attempt"], marker["class"]) == (
        1,
        2,
        "infra_exhausted",
    )
    status = s2.cli("status", "--tasks-table").stdout
    assert f"blocked (a rung without a valid result): {unblocked}, {fallback}" in status
    rows = {
        line.split()[1]: line for line in status.splitlines() if " blocked " in line
    }
    assert " c1 S X " in rows[unblocked] and " c1 X " in rows[fallback]
    freeze = s2.cli("freeze")
    assert freeze.returncode != 0 and "unblock" in freeze.stderr

    # status and freeze refuse a config whose threshold is not the run's.
    s2.config(tasks=TASKS[:2], max_slots=2, stage2={"infra_retries": 1})
    other = s2.cli("status")
    assert other.returncode != 0
    assert "was made with stage2.successes_to_accept = 2" in other.stderr

    s2.set_scenario({unblocked: {"r1": SOLVE}, fallback: {"r1": {"kind": "infra"}}})
    s2.config(
        tasks=TASKS[:2],
        max_slots=2,
        stage2={**TWO, "infra_retries": 1},
        scheduler={"infra_breaker": 0},
    )
    proc = s2.cli("unblock", "--task", unblocked)
    assert proc.returncode == 0 and f"unblocked: {unblocked} r1a2" in proc.stdout
    assert s2.state(unblocked, 2, 1)["final"] is None
    proc = s2.go()
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    assert f"not frozen: blocked tasks ['{fallback}']" in proc.stdout
    rule = s2.rule(unblocked)
    assert (rule["rung"], rule["rule_source"], rule["episodes"], rule["launches"]) == (
        1,
        "consecutive_successes",
        2,
        4,
    )
    events = [e for e in s2.progress() if e["event"] in ("blocked", "unblocked")]
    assert {"event": "unblocked", "task": unblocked, "rung": 1, "attempt": 2} in [
        {k: e[k] for k in ("event", "task", "rung", "attempt") if k in e}
        for e in events
    ]
    proc = s2.cli("freeze", "--fallback-blocked")
    assert proc.returncode == 0, proc.stderr
    doc = json.loads((s2.run_root / "product" / "RULES.json").read_text())
    assert doc["blocked_fallback"] == [fallback]
    assert doc["tasks"][fallback]["rule_source"] == "fallback_infra_blocked"
    assert doc["tasks"][fallback]["rung"] == 6
    assert S2.verify(s2.run_root / "product")["ok"]
