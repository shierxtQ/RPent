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

"""The small PDDL reader and planner of the HSP-Plan baseline, on the RoboCasa domain."""

from __future__ import annotations

import pytest

from robots.robocasa import baselines as rc
from rpent.planner import pddl


@pytest.fixture(scope="module")
def domain() -> pddl.Domain:
    return pddl.parse_domain(rc.hsp_domain())


def _problem(objects: str, init: str, goal: str) -> str:
    return (
        f"(define (problem p) (:domain robocasa-kitchen) (:objects {objects}) "
        f"(:init {init}) (:goal (and {goal})))"
    )


def test_the_robocasa_domain_reads(domain):
    assert domain.name == "robocasa-kitchen"
    assert {"navigate", "pick", "place", "open", "close", "turn-on"} <= set(
        domain.actions
    )
    assert domain.is_subtype("item", "target") and domain.is_subtype("place", "object")
    assert not domain.is_subtype("skill", "target")


def test_pick_and_place_plan(domain):
    problem = pddl.parse_problem(
        _problem(
            "cucumber - item counter cabinet - place",
            "(robot-at counter) (hand-empty) (at cucumber counter) (openable cabinet)",
            "(at cucumber cabinet)",
        ),
        domain,
    )
    result = pddl.search(domain, problem)
    assert [a.text() for a in result.plan] == [
        "(pick cucumber counter)",
        "(navigate counter cabinet)",
        "(place cucumber cabinet)",
    ]
    state = problem.init
    for action in result.plan:
        assert action.pre_pos <= state and not action.pre_neg & state
        state = pddl.apply(state, action)
    assert problem.goal_pos <= state


def test_closed_fixtures_are_opened_and_closed_again(domain):
    problem = pddl.parse_problem(
        _problem(
            "bowl - item counter fridge - place",
            "(robot-at counter) (hand-empty) (at bowl counter) (openable fridge) (closed fridge)",
            "(at bowl fridge) (closed fridge)",
        ),
        domain,
    )
    plan = [a.text() for a in pddl.search(domain, problem).plan]
    assert (
        plan.index("(open fridge)")
        < plan.index("(place bowl fridge)")
        < plan.index("(close fridge)")
    )


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        (_problem("x - item", "(on x x)", "(holding x)"), "unknown predicate 'on'"),
        (_problem("x - item", "(at x)", "(holding x)"), "takes 2 argument(s), got 1"),
        (_problem("x - item", "(holding y)", "(holding x)"), "undeclared object 'y'"),
        (_problem("x - gadget", "", "(holding x)"), "unknown type 'gadget'"),
        (
            _problem("x - item s - place", "(holding s)", "(holding x)"),
            "'s' is a place, holding needs a item",
        ),
        (_problem("x - item", "(not (hand-empty))", "(holding x)"), "closed world"),
        (
            "(define (problem p) (:domain other) (:init) (:goal (hand-empty)))",
            "names domain 'other'",
        ),
        (
            _problem("x - item", "", "(or (holding x) (hand-empty))"),
            "unsupported formula",
        ),
        ("(define (problem p) (:domain robocasa-kitchen)", "unclosed"),
    ],
)
def test_problems_outside_the_domain_are_refused_with_feedback(domain, text, fragment):
    with pytest.raises(pddl.PddlError) as err:
        pddl.parse_problem(text, domain)
    assert fragment in err.value.feedback


def test_unreachable_goals_are_named(domain):
    problem = pddl.parse_problem(
        _problem(
            "x - item counter - place", "(hand-empty) (at x counter)", "(holding x)"
        ),
        domain,
    )
    result = pddl.search(domain, problem)
    assert result.plan is None
    assert "(holding x)" in result.feedback and "unreachable" in result.feedback


def test_a_goal_true_in_init_needs_no_action(domain):
    problem = pddl.parse_problem(
        _problem("x - item", "(holding x)", "(holding x)"), domain
    )
    assert pddl.search(domain, problem).plan == []


def test_search_stops_at_its_expansion_limit(domain):
    problem = pddl.parse_problem(
        _problem(
            "a b c - item p q r s - place",
            "(robot-at p) (hand-empty) (at a p) (at b q) (at c r)",
            "(at a s) (at b s) (at c s)",
        ),
        domain,
    )
    stopped = pddl.search(domain, problem, max_expansions=3)
    assert stopped.plan is None and "stopped after" in stopped.feedback
    assert len(pddl.search(domain, problem).plan) >= 9


def test_extract_takes_the_fenced_problem():
    reply = "Here it is:\n```pddl\n(define (problem p) (:domain d) (:init) (:goal (x)))\n```\nDone."
    assert (
        pddl.extract_pddl(reply)
        == "(define (problem p) (:domain d) (:init) (:goal (x)))"
    )
    bare = "Plan: (define (problem q) (:domain d) (:init (a)) (:goal (b))) trailing"
    assert (
        pddl.extract_pddl(bare)
        == "(define (problem q) (:domain d) (:init (a)) (:goal (b)))"
    )
    assert pddl.extract_pddl("no pddl here") is None
