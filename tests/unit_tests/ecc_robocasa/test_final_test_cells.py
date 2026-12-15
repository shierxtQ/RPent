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

"""The final test's per-arm ``cells`` and a GPT-6-alone arm's ``launcher_env``, offline.

An arm with ``cells`` plays only the cells of its blocks; an arm without it plays every
cell with the jobs, knobs and launch environment it had before the key existed. No model
request, simulator or GPU.
"""

from __future__ import annotations

import json

import pytest

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import final_test as FT
from tests.unit_tests.ecc_robocasa.test_final_test_gpt6 import (  # noqa: F401 - fixture
    GPT6,
    gfe,
)
from tests.unit_tests.ecc_robocasa.test_final_test_runner import ARMS, THREE, _stage

PARENT = {"PATH": "/usr/bin:/bin"}
ENDPOINT = C.Endpoint("gpu4", 4, 29999, 2)
OWN_ENV = {
    "ECC_RC_WORKER_MODEL": "openai-chat:other-worker",
    "ECC_RC_CRED_FILE": "/elsewhere/.env",
    "ECC_RC_MAX_SHARE": "0.2",
}


def _config(gfe, arms: dict, run_arms: tuple, seeds=(1, 2), **ft):  # noqa: F811
    path = gfe.gpt6_config(arms=run_arms, seeds=seeds, **ft)
    raw = json.loads(path.read_text())
    raw["final_test"]["arms"] = arms
    path.write_text(json.dumps(raw, indent=2))
    return path


def _old_jobs(cfg, arms, tasks):
    """build_jobs before ``cells`` existed: every arm plays every cell."""
    ft = cfg["final_test"]
    cells = [
        (s, t, seed, rep)
        for rep in range(1, ft["repeats"] + 1)
        for seed in ft["seeds"]
        for s, t in tasks
    ]
    if ft["cell_order"] == "shuffled":
        cells.sort(key=lambda c: FT._key(ft["order_seed"], "cell", c[1], c[2], c[3]))
    out = []
    for index, (split, task, seed, rep) in enumerate(cells):
        for position, arm in enumerate(
            FT.arm_order(ft["order_seed"], arms, task, seed, rep)
        ):
            out.append(
                (
                    FT.job_name(arm, task, seed, rep),
                    split,
                    task,
                    seed,
                    rep,
                    index,
                    position,
                    arm,
                )
            )
    return out


def _jobs(stage):
    return [
        (
            j.job_id,
            j.split,
            j.task,
            j.seed,
            j.meta["rep"],
            j.meta["cell_index"],
            j.meta["arm_position"],
            j.meta["arm"],
        )
        for j in stage.jobs()
    ]


@pytest.mark.parametrize(
    ("arm", "fragment"),
    [
        ({**ARMS["s2_rules"], "cells": []}, "cells must be a non-empty list"),
        (
            {**ARMS["s2_rules"], "cells": [{"tasks": ["CloseFridge"]}]},
            "table with seeds",
        ),
        (
            {**ARMS["s2_rules"], "cells": [{"seeds": [1], "rungs": [2]}]},
            "table with seeds",
        ),
        (
            {**ARMS["s2_rules"], "cells": [{"seeds": [1, 1]}]},
            "distinct nonnegative integers",
        ),
        (
            {**ARMS["s2_rules"], "cells": [{"seeds": [True]}]},
            "distinct nonnegative integers",
        ),
        (
            {**ARMS["s2_rules"], "cells": [{"seeds": [1], "tasks": ["A", "A"]}]},
            "distinct task names",
        ),
        (
            {**ARMS["s2_rules"], "launcher_env": OWN_ENV},
            "GPT-6-alone or Qwen-alone arm only",
        ),
        ({**ARMS["qwen_only"], "launcher_env": OWN_ENV}, "launcher_env maps some of"),
        (
            {**ARMS["qwen_only"], "launcher_env": {"ECC_RC_CRED_FILE": "/x"}},
            "launcher_env maps some of",
        ),
        (
            {**GPT6, "launcher_env": {"ECC_RC_SENIOR_MODEL": "x"}},
            "launcher_env maps some of",
        ),
        (
            {**GPT6, "launcher_env": {"ECC_RC_MAX_SHARE": ""}},
            "launcher_env maps some of",
        ),
        ({**GPT6, "launcher_env": {}}, "launcher_env maps some of"),
    ],
)
def test_arm_validation(arm, fragment):
    with pytest.raises(ValueError, match=fragment):
        FT.validate_arm("a1", arm)


def test_cells_seeds_must_be_run_seeds(gfe):  # noqa: F811
    arms = {
        "s2_rules": {**ARMS["s2_rules"], "cells": [{"seeds": [7]}]},
        "gpt6_only": GPT6,
    }
    with pytest.raises(
        ValueError, match=r"cells seeds \[7\] are not in final_test.seeds"
    ):
        FT.load_config(_config(gfe, arms, ("s2_rules", "gpt6_only")))


def test_cells_tasks_must_be_run_tasks(gfe):  # noqa: F811
    arms = {
        "s2_rules": {
            **ARMS["s2_rules"],
            "cells": [{"seeds": [1], "tasks": ["NoSuchTask"]}],
        },
        "gpt6_only": GPT6,
    }
    with pytest.raises(SystemExit, match="NoSuchTask"):
        _stage(gfe, _config(gfe, arms, ("s2_rules", "gpt6_only")))


@pytest.mark.parametrize("order", ["seed_major", "shuffled"])
def test_without_cells_the_jobs_are_the_old_grid(gfe, order):  # noqa: F811
    arms = {
        "s2_rules": ARMS["s2_rules"],
        "gpt6_only": {**GPT6, "launcher_env": OWN_ENV},
        "qwen_only": ARMS["qwen_only"],
    }
    stage = _stage(
        gfe,
        _config(gfe, arms, ("s2_rules", "gpt6_only", "qwen_only"), cell_order=order),
    )
    tasks = FT.run_tasks(stage.cfg)
    assert _jobs(stage) == _old_jobs(
        stage.cfg, stage.cfg["final_test"]["run_arms"], tasks
    )
    assert [j.order for j in stage.jobs()] == list(range(len(stage.jobs())))


@pytest.mark.parametrize("order", ["seed_major", "shuffled"])
def test_cells_narrow_an_arm_to_its_blocks(gfe, order):  # noqa: F811
    one, two, three = THREE
    arms = {
        "s2_rules": {
            **ARMS["s2_rules"],
            "cells": [{"seeds": [1]}, {"seeds": [2], "tasks": [one, two]}],
        },
        "gpt6_only": {
            **GPT6,
            "cells": [{"seeds": [1], "tasks": [three]}, {"seeds": [2]}],
        },
        "qwen_only": ARMS["qwen_only"],
    }
    stage = _stage(
        gfe,
        _config(gfe, arms, ("s2_rules", "gpt6_only", "qwen_only"), cell_order=order),
    )
    tasks = FT.run_tasks(stage.cfg)
    got = {(j.meta["arm"], j.task, j.seed) for j in stage.jobs()}
    want = (
        {("s2_rules", t, 1) for t in THREE}
        | {("s2_rules", t, 2) for t in (one, two)}
        | {("gpt6_only", three, 1)}
        | {("gpt6_only", t, 2) for t in THREE}
        | {("qwen_only", t, s) for t in THREE for s in (1, 2)}
    )
    assert got == want and len(stage.jobs()) == len(want)
    # The old grid with the narrowed arms' other cells removed: same cell order and indices,
    # the arms of a cell in their old relative order, positions counted among the arms that play it.
    old = [
        row
        for row in _old_jobs(stage.cfg, stage.cfg["final_test"]["run_arms"], tasks)
        if (row[7], row[2], row[3]) in want
    ]
    new = _jobs(stage)
    assert [(r[0], r[5]) for r in new] == [(r[0], r[5]) for r in old]
    by_cell: dict[int, list[int]] = {}
    for row in new:
        by_cell.setdefault(row[5], []).append(row[6])
    assert all(p == list(range(len(p))) for p in by_cell.values())
    assert [j.order for j in stage.jobs()] == list(range(len(new)))


def test_launcher_env_replaces_only_its_variables_and_only_for_its_arm(gfe):  # noqa: F811
    arms = {
        "s2_rules": ARMS["s2_rules"],
        "gpt6_only": GPT6,
        "gpt6_own": {**GPT6, "launcher_env": OWN_ENV},
    }
    stage = _stage(
        gfe, _config(gfe, arms, ("s2_rules", "gpt6_only", "gpt6_own"), seeds=(1,))
    )
    envs: dict[tuple[str, str], dict[str, str]] = {}
    knobs: dict[tuple[str, str], dict] = {}
    for job in stage.jobs():
        k = stage.knobs[job.job_id]
        envs[(job.meta["arm"], job.task)] = FT.cell_env(
            stage.cfg, job, 1, ENDPOINT, k, parent=dict(PARENT)
        )
        knobs[(job.meta["arm"], job.task)] = {
            key: v for key, v in k.items() if key not in ("arm", "memory_dir")
        }
    for task in THREE:
        plain, own = envs[("gpt6_only", task)], envs[("gpt6_own", task)]
        assert own == {
            **plain,
            **OWN_ENV,
        }  # the arm's values replace the run's; nothing else changes
        assert plain["ECC_RC_CRED_FILE"] != OWN_ENV["ECC_RC_CRED_FILE"]
        assert knobs[("gpt6_only", task)] == knobs[("gpt6_own", task)]
        hybrid = envs[("s2_rules", task)]
        assert (
            hybrid["ECC_RC_WORKER_MODEL"]
            == plain["ECC_RC_WORKER_MODEL"]
            != OWN_ENV["ECC_RC_WORKER_MODEL"]
        )
    assert all(
        stage.expected(j) is None
        for j in stage.jobs()
        if j.meta["arm"].startswith("gpt6")
    )


def test_experiment_records_the_new_keys(gfe):  # noqa: F811
    arms = {
        "s2_rules": {**ARMS["s2_rules"], "cells": [{"seeds": [1]}]},
        "gpt6_only": {**GPT6, "launcher_env": OWN_ENV},
    }
    cfg = FT.load_config(_config(gfe, arms, ("s2_rules", "gpt6_only")))
    ft = FT.experiment(cfg)["final_test"]
    assert ft["arms"]["s2_rules"]["cells"] == [{"seeds": [1]}]
    assert ft["arms"]["gpt6_only"]["launcher_env"] == OWN_ENV


QWEN_OWN_ENV = {
    "ECC_RC_SENIOR_MODEL": "openai:other-senior",
    "ECC_RC_SENIOR_EFFORT": "low",
    "ECC_RC_MAX_SHARE": "0.2",
}


def test_a_qwen_alone_arm_replaces_only_its_unused_senior_values(gfe):  # noqa: F811
    arms = {
        "qwen_only": ARMS["qwen_only"],
        "qwen_own": {**ARMS["qwen_only"], "launcher_env": QWEN_OWN_ENV},
        "gpt6_only": GPT6,
    }
    stage = _stage(
        gfe, _config(gfe, arms, ("qwen_only", "qwen_own", "gpt6_only"), seeds=(1,))
    )
    envs = {}
    for job in stage.jobs():
        envs[(job.meta["arm"], job.task)] = FT.cell_env(
            stage.cfg, job, 1, ENDPOINT, stage.knobs[job.job_id], parent=dict(PARENT)
        )
    for task in THREE:
        plain, own = envs[("qwen_only", task)], envs[("qwen_own", task)]
        assert own == {
            **plain,
            **QWEN_OWN_ENV,
        }  # the arm's values replace the run's; nothing else changes
        assert plain["ECC_RC_SENIOR_MODEL"] != QWEN_OWN_ENV["ECC_RC_SENIOR_MODEL"]
        assert own["ECC_RC_ESCALATION"] == "0" and "ECC_RC_SENIOR_ALONE" not in own
        assert (
            own["ECC_RC_WORKER_MODEL"] == plain["ECC_RC_WORKER_MODEL"]
            and own["ECC_RC_CRED_FILE"] == plain["ECC_RC_CRED_FILE"]
        )
