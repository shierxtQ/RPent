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

"""Stage-2 rules are read on the ladder of the search that wrote them, not on the leader's ladder."""

from __future__ import annotations

import json

import pytest

from scripts.ecc_robocasa import final_test as FT
from scripts.ecc_robocasa import hybrid_episode as HE

#: The s2k63 search's ladder (the leader's K 6/3 ladder of 10-30).
K63 = (
    HE.Rule(False, 6, 4),
    HE.Rule(True, 6, 4),
    HE.Rule(False, 3, 4),
    HE.Rule(True, 3, 4),
    HE.Rule(True, 3, 3),
    HE.Rule(True, 3, 2),
)


def _rows(ladder):
    return [
        {"rung": i, "config": r.config_name(i), **r.as_json()}
        for i, r in enumerate(ladder, 1)
    ]


def _rule_file(ladder, rung, *, own_ladder=True):
    rule = ladder[rung - 1]
    doc = {
        "task": "CloseFridge",
        "rule": rule.as_json(),
        "config": rule.config_name(rung),
        "rung": rung,
    }
    if own_ladder:
        doc["ladder"] = FT.ladder_names(ladder)
    return doc


@pytest.mark.parametrize("rung", range(1, 7))
def test_a_k63_rule_takes_its_rung_from_its_product_or_its_own_ladder(rung):
    doc = _rule_file(K63, rung)
    want = {
        "plan": K63[rung - 1].plan,
        "checkin": K63[rung - 1].checkin,
        "errors": K63[rung - 1].errors,
        "rung": rung,
    }
    assert FT.parse_rule(doc, ladder=FT.product_ladder({"ladder": _rows(K63)})) == want
    assert FT.parse_rule(doc) == want  # the rule file's own ladder
    with pytest.raises(ValueError, match="disagrees|not a rung"):
        FT.parse_rule(
            _rule_file(K63, rung, own_ladder=False)
        )  # the leader's ladder: K=3 is off it, K=6 sits elsewhere


@pytest.mark.parametrize("rung", range(1, 7))
def test_rules_of_the_leaders_ladder_read_as_before(rung):
    doc = _rule_file(HE.LEADER_LADDER, rung)
    want = FT.parse_rule(_rule_file(HE.LEADER_LADDER, rung, own_ladder=False))
    assert want["rung"] == rung
    assert (
        FT.parse_rule(
            doc, ladder=FT.product_ladder({"ladder": _rows(HE.LEADER_LADDER)})
        )
        == want
    )
    assert FT.parse_rule(doc) == want


def test_a_rule_file_whose_ladder_disagrees_with_its_product_is_refused():
    with pytest.raises(ValueError, match="disagrees with its product"):
        FT.parse_rule(_rule_file(K63, 2), ladder=HE.LEADER_LADDER)
    with pytest.raises(ValueError, match="not the name of rung"):
        FT.parse_rule({**_rule_file(K63, 2), "ladder": ["c2_gptplan_K6_N4"]})
    bad = _rows(K63)
    bad[1]["config"] = "c2_gptplan_K12_N4"
    with pytest.raises(ValueError, match="is not rung 2"):
        FT.product_ladder({"ladder": bad})
    assert FT.product_ladder({}) is None and FT.product_ladder(None) is None


def test_read_rules_labels_each_product_on_its_own_ladder(tmp_path):
    tasks = [("atomic", "CloseFridge"), ("atomic", "OpenDrawer")]
    for name, ladder, rungs in (
        ("k63", K63, (3, 6)),
        ("old", HE.LEADER_LADDER, (1, 4)),
    ):
        folder = tmp_path / name
        folder.mkdir()
        for (_, task), rung in zip(tasks, rungs):
            (folder / f"{task}.json").write_text(
                json.dumps({**_rule_file(ladder, rung), "task": task})
            )
        source = {"folder": str(folder), "name": "{task}.json"}
        rules = FT.read_rules(
            source,
            tasks,
            allow_off_ladder=False,
            ladder=FT.product_ladder({"ladder": _rows(ladder)}),
        )
        assert [rules[t]["rung"] for _, t in tasks] == list(rungs)
        assert [
            (rules[t]["plan"], rules[t]["checkin"], rules[t]["errors"])
            for _, t in tasks
        ] == [
            (ladder[r - 1].plan, ladder[r - 1].checkin, ladder[r - 1].errors)
            for r in rungs
        ]
