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

"""Task-progress events of RoboCasa Target50 tasks (the escalation VLA takeover).

Every RoboCasa act result and ``view_env_state`` carries ``task_progress``: the
bool, int and float locals of the task's ``_check_success``. :data:`REQ` lists,
per Target50 task, the parts of the success conjunction that this capture can
see, as ``(key, test)`` pairs: ``True``/``False`` is that bool value,
``(">=", x)``, ``("<=", x)`` and ``("==", x)`` compare a counter or level.
Predicates computed inline by ``_check_success`` are invisible, and the
gripper-far predicates are left out (they are the final retreat, not a
sub-goal). The eight Target50 tasks without an entry are scored by their true
flags and counters instead.

:func:`progress_event` names the progress between two recorded states, in this
order: ``success`` (success became true), ``score`` (more required predicates
satisfied) or ``level`` (a ``">="`` predicate rose by more than 2% of its
threshold and is still below it); ``None`` is no progress.

:func:`grasp_event` tells whether an act step newly holds a task object, from
the step's own tool result only (``log.command``, ``log.result`` and the
gripper joints in ``state``) and the held object before it, which
:func:`update_held` carries from step to step: an RLDX result's ``grasped`` and
``grasp_obj``; a scripted grasp or a closing ``set_gripper`` whose fingers stay
apart holds an unknown object (``"?"``); a release, an opening command or fingers
shut on nothing hold none. A new grasp is an RLDX grasp of a task object (not a
distractor) while holding nothing or another named object, or a successful
manual grasp while holding nothing, on a step that neither failed with an error
nor undid a satisfied predicate.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: The visible required predicates of each Target50 task.
REQ: dict[str, list[tuple[str, Any]]] = {
    # atomic (most expose no locals: articulation state is read inside fixture calls)
    "PickPlaceCounterToCabinet": [("obj_inside_cab", True)],
    "PickPlaceCounterToStove": [("obj_in_container", True)],
    "PickPlaceDrawerToCounter": [("on_counter", True)],
    "PickPlaceSinkToCounter": [("obj_in_recep", True), ("recep_on_counter", True)],
    "PickPlaceToasterToCounter": [("obj_on_plate", True)],
    "NavigateKitchen": [("pos_check", True), ("ori_check", True)],
    "CoffeeSetupMug": [("contact_check", True)],
    "OpenDrawer": [("joint_p", (">=", 0.95))],
    "SlideDishwasherRack": [("_rack_ok", True)],
    "TurnOffStove": [("burner_on", False)],
    "TurnOnMicrowave": [("turned_on", True)],
    "TurnOnSinkFaucet": [("water_on", True)],
    # composite_seen
    "DeliverStraw": [("straw_in_glass_cup", True)],
    "GetToastedBread": [("toaster_on", True)],
    "KettleBoiling": [
        ("obj_on_stove", True),
        ("kettle_on_site", True),
        ("burner_on", True),
    ],
    "LoadDishwasher": [
        ("are_dishes_correctly_placed", True),
        ("is_dishwasher_closed", True),
    ],
    "PackIdenticalLunches": [
        ("tupper0_valid", True),
        ("tupper1_valid", True),
        ("no_duplicates", True),
    ],
    "PreSoakPan": [("water_on", True), ("pan_in_sink", True), ("sponge_in_sink", True)],
    "PrepareCoffee": [("contact_check", True), ("coffee_machine__turned_on", True)],
    "ScrubCuttingBoard": [
        ("board_contact_timer", (">=", 5)),
        ("sweep_range", (">=", 0.1)),
    ],
    "SearingMeat": [("pan_loc", True), ("meat_in_pan", True)],
    "SetUpCuttingStation": [("meat_on_board", True), ("knife_on_board", True)],
    "StackBowlsCabinet": [
        ("bowl1_in_cabinet", True),
        ("bowl2_in_cabinet", True),
        ("_stacked", True),
    ],
    "SteamInMicrowave": [
        ("vegetable_in_bowl", True),
        ("bowl_in_microwave", True),
        ("door_closed", True),
        ("button_pressed", True),
    ],
    "StirVegetables": [("success_time", (">=", 5))],
    "StoreLeftoversInBowl": [
        ("chicken_in_bowl", True),
        ("vegetable_in_bowl", True),
        ("bowl_in_fridge", True),
    ],
    "WashLettuce": [("washed_time", (">=", 25))],
    # composite_unseen
    "ArrangeBreadBasket": [("bread_in_basket", True), ("basket_on_counter", True)],
    "ArrangeTea": [
        ("obj1_container_contact", True),
        ("obj2_container_contact", True),
        ("cab_closed", True),
    ],
    "CategorizeCondiments": [
        ("obj1_in_cab", True),
        ("obj2_in_cab", True),
        ("bottles_close", True),
        ("shakers_close", True),
    ],
    "CuttingToolSelection": [("correct_tool_chosen", True)],
    "GarnishPancake": [
        ("strawberry_on_pancake", True),
        ("pancake_on_plate", True),
        ("plate_on_table", True),
    ],
    "GatherTableware": [("_gathered", True)],
    "HeatKebabSandwich": [("baguette_in_toaster", True), ("kebab_in_toaster", True)],
    "MakeIceLemonade": [("lemon_in_cup", True), ("ice_in_cup", True)],
    "PanTransfer": [
        ("vegetable_on_plate", True),
        ("pan_on_stove", True),
        ("_robot_touched_food", False),
    ],
    "PortionHotDogs": [
        ("buns_in_plate1", ("==", 1)),
        ("sausages_in_plate1", ("==", 1)),
        ("buns_in_plate2", ("==", 1)),
        ("sausages_in_plate2", ("==", 1)),
    ],
    "RecycleBottlesByType": [
        ("plastic_ok", True),
        ("glass_ok", True),
        ("on_table", True),
    ],
    "SeparateFreezerRack": [
        ("meat_in_tupperware", True),
        ("veg1_in_tupperware", True),
        ("veg2_in_tupperware", True),
        ("veg_tupperware_top_rack", True),
        ("meat_tupperware_second_rack", True),
    ],
    "WaffleReheat": [
        ("waffle_in_bowl", True),
        ("bowl_in_microwave", True),
        ("microwave_on", True),
    ],
    "WashFruitColander": [("fruit_in_colander", True)],
    "WeighIngredients": [
        ("packaged_food_on_digital_scale", True),
        ("obj_upright", True),
        ("cabinet_closed", True),
    ],
}

#: Target50 tasks without visible required predicates (scored by flags and counters).
UNLISTED = frozenset(
    {
        "CloseBlenderLid",
        "CloseFridge",
        "CloseToasterOvenDoor",
        "OpenCabinet",
        "OpenStandMixerHead",
        "TurnOnElectricKettle",
        "RinseSinkBasin",
        "BreadSelection",
    }
)

#: A ``">="`` predicate's rise that counts as progress, as a fraction of its threshold.
LEVEL_STEP = 0.02
#: Summed finger joints (m) below which the fingers are shut on nothing.
EMPTY_M = 0.003
#: RLDX skill tools; their result reports the grasp (``grasped``, ``grasp_obj``).
VLA_TOOLS = frozenset({"rldx_skill", "rldx_arm"})
#: Motion tools whose missing or string ``gripper`` argument holds the gripper as it is.
HOLD_TOOLS = frozenset({"move_to", "move_delta", "navigate_to", "move_base"})
#: The held object before the first act step: none.
NOT_HELD: tuple[bool, Any] = (False, None)


def derived_progress(task: str, progress: Any) -> dict[str, Any]:
    """``progress`` plus the computed keys some predicates need (not plain locals)."""
    if not isinstance(progress, Mapping):
        return {}
    out = dict(progress)
    if task == "StackBowlsCabinet":
        out["_stacked"] = bool(out.get("bowl2_in_bowl1") or out.get("bowl1_in_bowl2"))
    if task == "SlideDishwasherRack" and isinstance(
        out.get("current_pos"), (int, float)
    ):
        out["_rack_ok"] = (
            out["current_pos"] >= 0.95
            if out.get("should_pull", True)
            else out["current_pos"] <= 0.05
        )
    if (
        task == "GatherTableware"
        and isinstance(out.get("max_glass"), (int, float))
        and isinstance(out.get("max_bowl"), (int, float))
    ):
        out["_gathered"] = out["max_glass"] * 1.5 < out["max_bowl"]
    return out


def satisfied(test: Any, value: Any) -> bool | None:
    """Whether ``value`` passes ``test``; ``None`` when it cannot be judged."""
    if value is None:
        return None
    if test is True or test is False:
        return bool(value) is test if isinstance(value, (bool, int)) else None
    op, threshold = test
    if not isinstance(value, (int, float)):
        return None
    if op == ">=":
        return value >= threshold
    if op == "<=":
        return value <= threshold
    return value == threshold


def score(task: str, progress: Any) -> int:
    """Required predicates satisfied; for an unlisted task, true flags and counters >= 1."""
    req = REQ.get(task)
    values = derived_progress(task, progress)
    if req:
        return sum(1 for key, test in req if satisfied(test, values.get(key)))
    return sum(
        1
        for key, value in values.items()
        if "far" not in key
        and not key.startswith("_")
        and key != "success"
        and (
            value is True
            or (isinstance(value, int) and not isinstance(value, bool) and value >= 1)
        )
    )


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def progress_event(
    task: str,
    before: Any,
    after: Any,
    success_before: bool,
    success_after: bool,
) -> str | None:
    """The progress from state ``before`` to state ``after``, or ``None``."""
    if success_after and not success_before:
        return "success"
    if score(task, after) > score(task, before):
        return "score"
    values_before = derived_progress(task, before)
    values_after = derived_progress(task, after)
    for key, test in REQ.get(task) or []:
        if isinstance(test, tuple) and test[0] == ">=":
            low = _number(values_before.get(key))
            high = _number(values_after.get(key))
            if (
                low is not None
                and high is not None
                and high - low > LEVEL_STEP * test[1]
                and high < test[1]
            ):
                return "level"
    return None


def regressed(
    task: str, before: Any, after: Any, success_before: bool, success_after: bool
) -> bool:
    """Whether the step undid a satisfied predicate or the success."""
    return score(task, after) < score(task, before) or (
        success_before and not success_after
    )


def gripper_width(state: Any) -> float | None:
    """Summed finger joints of a recorded state, or ``None`` when absent."""
    q = state.get("robot0_gripper_qpos") if isinstance(state, Mapping) else None
    if (
        isinstance(q, list)
        and len(q) == 2
        and all(isinstance(x, (int, float)) for x in q)
    ):
        return abs(float(q[0])) + abs(float(q[1]))
    return None


def _gripper_command(tool: str, command: Mapping[str, Any]) -> float | str | None:
    """The gripper command as the primitive reads it: ``"hold"``, a float or ``None``."""
    if tool in HOLD_TOOLS:
        value = command.get("gripper")
        return "hold" if (value is None or isinstance(value, str)) else float(value)
    if tool in ("rotate_pitch", "set_gripper"):
        try:
            return float(command.get("gripper", 1.0))
        except (TypeError, ValueError):
            return None
    return None


def _closing(value: Any) -> bool:
    return isinstance(value, float) and value > 0


def is_task_object(name: Any) -> bool:
    """Whether a grasped object is part of the task (distractors are named ``distr...``)."""
    return name is not None and "distr" not in str(name)


def update_held(
    tool: str,
    command: Mapping[str, Any],
    result: Any,
    width_after: float | None,
    held: tuple[bool, Any],
) -> tuple[bool, Any]:
    """The held object after an act step, from the one before it."""
    holding, obj = held
    if (
        tool == "reset"
        or not isinstance(result, Mapping)
        or result.get("error")
        or result.get("interrupted")
    ):
        return held
    shut = width_after is None or width_after < EMPTY_M
    if tool in VLA_TOOLS:
        grasped = bool(result.get("grasped"))
        return (grasped, result.get("grasp_obj") if grasped else None)
    if tool == "scripted_grasp":
        closed = result.get("ok") is True or result.get("stage") == "lift"
        return (True, "?") if closed and not shut else NOT_HELD
    if tool == "release":
        return NOT_HELD
    value = _gripper_command(tool, command)
    if tool == "set_gripper":
        if _closing(value):
            return (True, obj if holding else "?") if not shut else NOT_HELD
        return NOT_HELD
    if isinstance(value, float) and value < 0:
        return NOT_HELD
    if _closing(value):
        holding = holding and not shut
        return (holding, obj if holding else None)
    return held


def step_parts(result: Mapping[str, Any]) -> tuple[str | None, dict, Any, Any]:
    """(act tool, command arguments, primitive result, state) of a recorded-step tool result."""
    log = result.get("log") if isinstance(result.get("log"), Mapping) else {}
    command = (
        dict(log.get("command") or {})
        if isinstance(log.get("command"), Mapping)
        else {}
    )
    tool = command.pop("action", None)
    return tool, command, log.get("result"), result.get("state")


def grasp_event(
    task: str,
    before: tuple[Any, bool] | None,
    after: Mapping[str, Any],
    held: tuple[bool, Any],
) -> tuple[bool, tuple[bool, Any]]:
    """(whether the step newly holds a task object, the held object after it).

    ``before`` is the previous step's ``(task_progress, success)``, ``None`` when
    that step was not seen (the step is then not judged); ``after`` is the step's
    tool result.
    """
    tool, command, result, state = step_parts(after)
    width = gripper_width(state)
    new_held = update_held(tool or "", command, result, width, held)
    if before is None or tool is None or not isinstance(result, Mapping):
        return False, new_held
    interrupted = (
        after.get("interrupted")
        or result.get("interrupted")
        or result.get("code") in ("tool_cancelled", "tool_timeout")
    )
    if interrupted or result.get("error"):
        return False, new_held
    progress_before, success_before = before
    if regressed(
        task,
        progress_before,
        after.get("task_progress"),
        success_before,
        bool(after.get("success")),
    ):
        return False, new_held
    holding, obj = held
    if tool in VLA_TOOLS:
        grasped, name = bool(result.get("grasped")), result.get("grasp_obj")
        if grasped and name is not None and not is_task_object(name):
            return False, new_held
        new = grasped and (not holding or (obj != "?" and name != obj))
        return new, new_held
    if holding or width is None or width < EMPTY_M:
        return False, new_held
    if tool == "scripted_grasp":
        return result.get("ok") is True, new_held
    if tool == "set_gripper":
        return _closing(_gripper_command(tool, command)), new_held
    return False, new_held
