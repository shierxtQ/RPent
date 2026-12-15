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

"""Progress events between two recorded RoboCasa steps (the escalation VLA takeover)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from robots.robocasa.progress import REQ, UNLISTED, progress_event, score

REPO = Path(__file__).resolve().parents[4]


def test_every_target50_task_has_a_progress_rule():
    manifest = json.loads(
        (REPO / "robots" / "robocasa" / "eval" / "target50_v2.json").read_text()
    )
    tasks = {
        task if isinstance(task, str) else task["task"]
        for split in manifest["splits"].values()
        for task in split["tasks"]
    }
    assert len(tasks) == 50
    assert set(REQ) | UNLISTED == tasks
    assert not set(REQ) & UNLISTED


@pytest.mark.parametrize(
    "task,before,after,success,event",
    [
        # success turned true, whatever the predicates do
        ("OpenDrawer", {"joint_p": 0.2}, {"joint_p": 0.2}, (False, True), "success"),
        ("OpenDrawer", {"joint_p": 0.2}, {"joint_p": 0.2}, (True, True), None),
        # a required bool predicate became true / a False predicate became false
        (
            "KettleBoiling",
            {"burner_on": False},
            {"burner_on": True},
            (False, False),
            "score",
        ),
        (
            "TurnOffStove",
            {"burner_on": True},
            {"burner_on": False},
            (False, False),
            "score",
        ),
        (
            "TurnOffStove",
            {"burner_on": False},
            {"burner_on": True},
            (False, False),
            None,
        ),
        # a ">=" level: up by more than 2% of the threshold and still below it
        ("OpenDrawer", {"joint_p": 0.10}, {"joint_p": 0.20}, (False, False), "level"),
        ("OpenDrawer", {"joint_p": 0.10}, {"joint_p": 0.11}, (False, False), None),
        ("OpenDrawer", {"joint_p": 0.10}, {"joint_p": 0.96}, (False, False), "score"),
        (
            "WashLettuce",
            {"washed_time": 3},
            {"washed_time": 4},
            (False, False),
            "level",
        ),
        ("ScrubCuttingBoard", {"board_contact_timer": 0}, {}, (False, False), None),
        # "==" counters: only the exact count satisfies the predicate
        (
            "PortionHotDogs",
            {"buns_in_plate1": 0},
            {"buns_in_plate1": 1},
            (False, False),
            "score",
        ),
        (
            "PortionHotDogs",
            {"buns_in_plate1": 1},
            {"buns_in_plate1": 2},
            (False, False),
            None,
        ),
        # derived keys
        ("StackBowlsCabinet", {}, {"bowl2_in_bowl1": True}, (False, False), "score"),
        (
            "SlideDishwasherRack",
            {"current_pos": 0.5, "should_pull": False},
            {"current_pos": 0.04, "should_pull": False},
            (False, False),
            "score",
        ),
        (
            "GatherTableware",
            {"max_glass": 0.4, "max_bowl": 0.5},
            {"max_glass": 0.3, "max_bowl": 0.5},
            (False, False),
            "score",
        ),
        # a predicate the capture does not show is no progress
        (
            "PickPlaceCounterToCabinet",
            {"gripper_obj_far": True},
            {"gripper_obj_far": False},
            (False, False),
            None,
        ),
        # tasks without a table: true flags and counters >= 1, never "far" or "_" keys
        (
            "CloseFridge",
            {"door_closed": False},
            {"door_closed": True},
            (False, False),
            "score",
        ),
        (
            "CloseFridge",
            {"gripper_far": False},
            {"gripper_far": True},
            (False, False),
            None,
        ),
        ("BreadSelection", {"_x": False}, {"_x": True}, (False, False), None),
        ("RinseSinkBasin", {"n": 0}, {"n": 2}, (False, False), "score"),
        # no state before the call
        ("KettleBoiling", None, {"burner_on": True}, (False, False), "score"),
    ],
)
def test_progress_events(task, before, after, success, event):
    assert progress_event(task, before, after, *success) == event


def test_score_counts_satisfied_required_predicates():
    progress = {"obj_on_stove": True, "kettle_on_site": False, "burner_on": True}
    assert score("KettleBoiling", progress) == 2
    assert score("KettleBoiling", None) == 0
    assert score("OpenDrawer", {"joint_p": "open"}) == 0


# -- new grasps (A3's good grasp labels V2, S4, G1 on an empty hand) ------------------

from robots.robocasa.progress import NOT_HELD, grasp_event, update_held  # noqa: E402

OPEN, SHUT = [0.02, 0.02], [0.0005, 0.0005]


def step(tool, result, qpos=OPEN, progress=None, success=False, **command):
    return {
        "step": 2,
        "task_progress": progress or {},
        "success": success,
        "state": {"robot0_gripper_qpos": qpos},
        "log": {"command": {"action": tool, **command}, "result": result},
    }


BEFORE = ({}, False)


@pytest.mark.parametrize(
    "after, held, new, held_after",
    [
        # RLDX: a task object while holding nothing / another named object
        (
            step("rldx_skill", {"grasped": True, "grasp_obj": "bread"}),
            NOT_HELD,
            True,
            (True, "bread"),
        ),
        (
            step("rldx_arm", {"grasped": True, "grasp_obj": "cup"}),
            (True, "bread"),
            True,
            (True, "cup"),
        ),
        # the same object, or an unknown manual hold: not new
        (
            step("rldx_skill", {"grasped": True, "grasp_obj": "bread"}),
            (True, "bread"),
            False,
            (True, "bread"),
        ),
        (
            step("rldx_skill", {"grasped": True, "grasp_obj": "bread"}),
            (True, "?"),
            False,
            (True, "bread"),
        ),
        # a distractor (V1), a drop, nothing held
        (
            step("rldx_skill", {"grasped": True, "grasp_obj": "distr_bowl"}),
            NOT_HELD,
            False,
            (True, "distr_bowl"),
        ),
        (
            step("rldx_skill", {"grasped": False, "grasp_obj": None}),
            (True, "bread"),
            False,
            NOT_HELD,
        ),
        (step("rldx_skill", {"grasped": False}, qpos=SHUT), NOT_HELD, False, NOT_HELD),
        # an error or an interrupted call changes nothing
        (
            step("rldx_skill", {"grasped": True, "grasp_obj": "bread", "error": "x"}),
            NOT_HELD,
            False,
            NOT_HELD,
        ),
        (
            step(
                "rldx_skill",
                {"grasped": True, "grasp_obj": "bread", "interrupted": True},
            ),
            NOT_HELD,
            False,
            NOT_HELD,
        ),
        # manual: a scripted grasp that closed on something (S4), on nothing (S2), not reached (S1)
        (
            step("scripted_grasp", {"ok": True, "stage": "lift"}),
            NOT_HELD,
            True,
            (True, "?"),
        ),
        (
            step("scripted_grasp", {"ok": True, "stage": "lift"}, qpos=SHUT),
            NOT_HELD,
            False,
            NOT_HELD,
        ),
        (
            step("scripted_grasp", {"ok": False, "stage": "approach"}),
            NOT_HELD,
            False,
            NOT_HELD,
        ),
        # set_gripper closing on an object (G1); already holding: not new; opening: released
        (step("set_gripper", {"ok": True}, gripper=1.0), NOT_HELD, True, (True, "?")),
        (
            step("set_gripper", {"ok": True}, gripper=1.0),
            (True, "bread"),
            False,
            (True, "bread"),
        ),
        (
            step("set_gripper", {"ok": True}, gripper=-1.0),
            (True, "bread"),
            False,
            NOT_HELD,
        ),
        # moves: a closing move keeps the object while the fingers stay apart, an opening one drops it
        (
            step("move_to", {"ok": True}, gripper=1.0),
            (True, "bread"),
            False,
            (True, "bread"),
        ),
        (
            step("move_to", {"ok": True}, qpos=SHUT, gripper=1.0),
            (True, "bread"),
            False,
            NOT_HELD,
        ),
        (
            step("move_delta", {"ok": True}, gripper=-1.0),
            (True, "bread"),
            False,
            NOT_HELD,
        ),
        (step("navigate_to", {"ok": True}), (True, "bread"), False, (True, "bread")),
        (step("release", {"ok": True}), (True, "bread"), False, NOT_HELD),
    ],
)
def test_grasp_events_and_the_held_object(after, held, new, held_after):
    assert grasp_event("KettleBoiling", BEFORE, after, held) == (new, held_after)


def test_a_grasp_that_undoes_a_predicate_or_is_not_judged_is_not_new():
    after = step(
        "rldx_skill",
        {"grasped": True, "grasp_obj": "kettle"},
        progress={"obj_on_stove": False},
    )
    regress = ({"obj_on_stove": True}, False)
    assert grasp_event("KettleBoiling", regress, after, NOT_HELD) == (
        False,
        (True, "kettle"),
    )
    assert grasp_event("KettleBoiling", None, after, NOT_HELD) == (
        False,
        (True, "kettle"),
    )
    assert update_held("reset", {}, {"ok": True}, 0.04, (True, "x")) == (True, "x")
