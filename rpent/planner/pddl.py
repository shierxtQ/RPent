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

"""A small PDDL reader, validator and planner (the HSP-Plan baseline's symbolic check).

The supported subset is STRIPS with ``:typing`` and ``:negative-preconditions``:
typed parameters and objects, conjunctive preconditions and goals of atoms and
negated atoms, and add/delete effects. :func:`parse_domain` reads a domain,
:func:`parse_problem` reads a problem and checks it against the domain (only the
domain's types, predicates and arities; every argument a declared object of the
right type), and :func:`search` looks for a plan with A* over the goal-count
heuristic. Every failure carries the text a planner reports back to the model
that wrote the problem (:attr:`PddlError.feedback`, :attr:`PlanResult.feedback`).
Pure Python, standard library only.
"""

from __future__ import annotations

import heapq
import itertools
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

#: Requirements this reader implements.
SUPPORTED_REQUIREMENTS = frozenset({":strips", ":typing", ":negative-preconditions"})
#: Search limits of :func:`search`.
MAX_EXPANSIONS = 200_000
TIME_LIMIT_S = 20.0

Atom = tuple[str, ...]  # (predicate, arg1, arg2, ...)


class PddlError(ValueError):
    """A domain or problem that cannot be read or does not fit the domain."""

    @property
    def feedback(self) -> str:
        return str(self)


# ---------------------------------------------------------------------------
# s-expressions
# ---------------------------------------------------------------------------


def _tokens(text: str) -> list[str]:
    text = re.sub(r";[^\n]*", " ", text)
    return re.findall(r"\(|\)|[^\s()]+", text.lower())


def read_sexpr(text: str) -> list:
    """The single top-level s-expression of ``text`` (comments after ``;`` dropped)."""
    tokens = _tokens(text)
    if not tokens:
        raise PddlError("syntax error: the text is empty")
    stack: list[list] = []
    result: list | None = None
    for token in tokens:
        if result is not None:
            raise PddlError(
                f"syntax error: text after the closing parenthesis ({token!r})"
            )
        if token == "(":
            stack.append([])
        elif token == ")":
            if not stack:
                raise PddlError("syntax error: unbalanced ')'")
            done = stack.pop()
            if stack:
                stack[-1].append(done)
            else:
                result = done
        else:
            if not stack:
                raise PddlError(f"syntax error: {token!r} outside parentheses")
            stack[-1].append(token)
    if stack or result is None:
        raise PddlError(f"syntax error: {len(stack)} unclosed '('")
    return result


def _typed_list(items: Sequence, what: str) -> list[tuple[str, str]]:
    """``a b - t c`` -> [(a, t), (b, t), (c, object)]."""
    out: list[tuple[str, str]] = []
    pending: list[str] = []
    i = 0
    while i < len(items):
        item = items[i]
        if not isinstance(item, str):
            raise PddlError(f"syntax error in {what}: unexpected list {_show(item)}")
        if item == "-":
            if i + 1 >= len(items) or not isinstance(items[i + 1], str):
                raise PddlError(f"syntax error in {what}: '-' without a type")
            if not pending:
                raise PddlError(f"syntax error in {what}: a type without names")
            out.extend((name, items[i + 1]) for name in pending)
            pending = []
            i += 2
            continue
        pending.append(item)
        i += 1
    out.extend((name, "object") for name in pending)
    return out


def _show(expr: object) -> str:
    if isinstance(expr, list):
        return "(" + " ".join(_show(e) for e in expr) + ")"
    return str(expr)


def _conjunction(expr: object, what: str) -> list[tuple[bool, list[str]]]:
    """``(and l1 l2 ...)`` or one literal -> [(positive, [pred, args...]), ...]."""
    if not isinstance(expr, list):
        raise PddlError(f"syntax error in {what}: {expr!r} is not a formula")
    if not expr:
        return []
    if expr[0] == "and":
        out = []
        for part in expr[1:]:
            out.extend(_conjunction(part, what))
        return out
    if expr[0] == "not":
        if len(expr) != 2 or not isinstance(expr[1], list) or not expr[1]:
            raise PddlError(f"syntax error in {what}: {_show(expr)}")
        inner = expr[1]
        if inner[0] in ("and", "or", "not", "imply", "exists", "forall", "when"):
            raise PddlError(
                f"unsupported formula in {what}: {_show(expr)} (only atoms and negated atoms)"
            )
        return [(False, _atom_words(inner, what))]
    if expr[0] in ("or", "imply", "exists", "forall", "when", "="):
        raise PddlError(
            f"unsupported formula in {what}: {_show(expr)} (this planner reads conjunctions of "
            "atoms and negated atoms only)"
        )
    return [(True, _atom_words(expr, what))]


def _atom_words(expr: list, what: str) -> list[str]:
    if not all(isinstance(e, str) for e in expr):
        raise PddlError(f"syntax error in {what}: nested list in atom {_show(expr)}")
    return list(expr)


# ---------------------------------------------------------------------------
# domain
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Action:
    """An action schema: typed parameters, preconditions and effects over atom templates."""

    name: str
    params: tuple[tuple[str, str], ...]
    pre_pos: tuple[tuple[str, ...], ...]
    pre_neg: tuple[tuple[str, ...], ...]
    add: tuple[tuple[str, ...], ...]
    delete: tuple[tuple[str, ...], ...]


@dataclass
class Domain:
    name: str
    requirements: frozenset[str]
    parents: dict[str, str | None]
    constants: dict[str, str]
    predicates: dict[str, tuple[str, ...]]  # name -> argument types
    actions: dict[str, Action]

    def is_subtype(self, sub: str, sup: str) -> bool:
        seen = set()
        current: str | None = sub
        while current is not None and current not in seen:
            if current == sup:
                return True
            seen.add(current)
            current = self.parents.get(current)
        return sup == "object"

    def describe_predicates(self) -> str:
        return ", ".join(
            f"({name}{''.join(f' ?{t}' for t in types)})"
            for name, types in sorted(self.predicates.items())
        )


def _section(expr: list, key: str) -> list | None:
    for part in expr:
        if isinstance(part, list) and part and part[0] == key:
            return part
    return None


def parse_domain(text: str) -> Domain:
    expr = read_sexpr(text)
    if len(expr) < 2 or expr[0] != "define" or not isinstance(expr[1], list):
        raise PddlError("a domain must start with (define (domain NAME) ...)")
    if len(expr[1]) != 2 or expr[1][0] != "domain":
        raise PddlError("a domain must start with (define (domain NAME) ...)")
    name = expr[1][1]
    reqs_section = _section(expr, ":requirements")
    requirements = frozenset(reqs_section[1:] if reqs_section else [":strips"])
    unsupported = sorted(requirements - SUPPORTED_REQUIREMENTS)
    if unsupported:
        raise PddlError(f"unsupported requirements {unsupported}")
    parents: dict[str, str | None] = {"object": None}
    types_section = _section(expr, ":types")
    for child, parent in _typed_list(
        types_section[1:] if types_section else [], ":types"
    ):
        parents[child] = parent
        parents.setdefault(parent, "object" if parent != "object" else None)
    constants: dict[str, str] = {}
    consts_section = _section(expr, ":constants")
    for const, typ in _typed_list(
        consts_section[1:] if consts_section else [], ":constants"
    ):
        constants[const] = typ
    predicates: dict[str, tuple[str, ...]] = {}
    preds_section = _section(expr, ":predicates")
    for pred in preds_section[1:] if preds_section else []:
        if not isinstance(pred, list) or not pred or not isinstance(pred[0], str):
            raise PddlError(f"syntax error in :predicates: {_show(pred)}")
        args = _typed_list(pred[1:], f"predicate {pred[0]}")
        predicates[pred[0]] = tuple(t for _, t in args)
    domain = Domain(name, requirements, parents, constants, predicates, {})
    for part in expr[2:]:
        if isinstance(part, list) and part and part[0] == ":action":
            action = _parse_action(part, domain)
            domain.actions[action.name] = action
    for typ in {
        *parents,
        *constants.values(),
        *(t for ts in predicates.values() for t in ts),
    }:
        if typ not in parents:
            raise PddlError(f"domain uses undeclared type {typ!r}")
    return domain


def _parse_action(part: list, domain: Domain) -> Action:
    if len(part) < 2 or not isinstance(part[1], str):
        raise PddlError(f"syntax error in action: {_show(part)[:80]}")
    name = part[1]
    fields: dict[str, object] = {}
    for i in range(2, len(part) - 1, 2):
        if not isinstance(part[i], str) or not part[i].startswith(":"):
            raise PddlError(f"syntax error in action {name}: {_show(part[i])}")
        fields[part[i]] = part[i + 1]
    params = tuple(
        _typed_list(fields.get(":parameters") or [], f"action {name} parameters")
    )
    for var, _ in params:
        if not var.startswith("?"):
            raise PddlError(f"action {name}: parameter {var!r} must start with '?'")
    pre = _conjunction(fields.get(":precondition") or [], f"action {name} precondition")
    eff = _conjunction(fields.get(":effect") or [], f"action {name} effect")
    scope = {var for var, _ in params} | set(domain.constants)
    for _, atom in pre + eff:
        _check_template(atom, scope, domain, f"action {name}")
    return Action(
        name=name,
        params=params,
        pre_pos=tuple(tuple(a) for pos, a in pre if pos),
        pre_neg=tuple(tuple(a) for pos, a in pre if not pos),
        add=tuple(tuple(a) for pos, a in eff if pos),
        delete=tuple(tuple(a) for pos, a in eff if not pos),
    )


def _check_template(
    atom: list[str], scope: set[str], domain: Domain, where: str
) -> None:
    pred, args = atom[0], atom[1:]
    if pred not in domain.predicates:
        raise PddlError(f"{where}: unknown predicate {pred!r}")
    if len(args) != len(domain.predicates[pred]):
        raise PddlError(
            f"{where}: {pred} takes {len(domain.predicates[pred])} arguments, got {len(args)}"
        )
    for arg in args:
        if arg not in scope:
            raise PddlError(f"{where}: {arg!r} is neither a parameter nor a constant")


# ---------------------------------------------------------------------------
# problem
# ---------------------------------------------------------------------------


@dataclass
class Problem:
    name: str
    objects: dict[str, str]
    init: frozenset[Atom]
    goal_pos: frozenset[Atom]
    goal_neg: frozenset[Atom]
    text: str = ""

    def goal_text(self) -> str:
        parts = [_atom_text(a) for a in sorted(self.goal_pos)]
        parts += [f"(not {_atom_text(a)})" for a in sorted(self.goal_neg)]
        return " ".join(parts)


def _atom_text(atom: Iterable[str]) -> str:
    return "(" + " ".join(atom) + ")"


def parse_problem(text: str, domain: Domain) -> Problem:
    """Read ``text`` and check it against ``domain``; raises :class:`PddlError` with planner feedback."""
    expr = read_sexpr(text)
    if len(expr) < 2 or expr[0] != "define" or not isinstance(expr[1], list):
        raise PddlError("a problem must start with (define (problem NAME) ...)")
    if len(expr[1]) != 2 or expr[1][0] != "problem":
        raise PddlError("a problem must start with (define (problem NAME) ...)")
    name = expr[1][1]
    dom = _section(expr, ":domain")
    if dom is None or len(dom) != 2:
        raise PddlError("the problem has no (:domain NAME)")
    if dom[1] != domain.name:
        raise PddlError(
            f"the problem names domain {dom[1]!r}; the domain is {domain.name!r}"
        )
    objects: dict[str, str] = dict(domain.constants)
    objs = _section(expr, ":objects")
    for obj, typ in _typed_list(objs[1:] if objs else [], ":objects"):
        if typ not in domain.parents:
            raise PddlError(
                f"object {obj!r} has unknown type {typ!r}; the domain's types are "
                f"{sorted(t for t in domain.parents if t != 'object')}"
            )
        if obj.startswith("?"):
            raise PddlError(f"object {obj!r}: object names cannot start with '?'")
        if obj in objects and objects[obj] != typ:
            raise PddlError(f"object {obj!r} is declared twice with different types")
        objects[obj] = typ
    init_section = _section(expr, ":init")
    if init_section is None:
        raise PddlError("the problem has no (:init ...)")
    init: set[Atom] = set()
    for fact in init_section[1:]:
        if not isinstance(fact, list) or not fact:
            raise PddlError(f"syntax error in :init: {_show(fact)}")
        if fact[0] == "not":
            raise PddlError(
                f":init lists only true atoms (closed world); remove {_show(fact)}"
            )
        init.add(_ground_atom(_atom_words(fact, ":init"), objects, domain, ":init"))
    goal_section = _section(expr, ":goal")
    if goal_section is None or len(goal_section) != 2:
        raise PddlError("the problem has no (:goal FORMULA)")
    literals = _conjunction(goal_section[1], ":goal")
    if not literals:
        raise PddlError("the goal is empty")
    goal_pos, goal_neg = set(), set()
    for positive, words in literals:
        atom = _ground_atom(words, objects, domain, ":goal")
        (goal_pos if positive else goal_neg).add(atom)
    if goal_pos & goal_neg:
        raise PddlError(
            f"the goal asks for an atom and its negation: {sorted(goal_pos & goal_neg)[0]}"
        )
    return Problem(
        name, objects, frozenset(init), frozenset(goal_pos), frozenset(goal_neg), text
    )


def _ground_atom(
    words: list[str], objects: Mapping[str, str], domain: Domain, where: str
) -> Atom:
    pred, args = words[0], words[1:]
    if pred not in domain.predicates:
        raise PddlError(
            f"{where}: unknown predicate {pred!r}; only the domain's predicates are allowed: "
            f"{domain.describe_predicates()}"
        )
    types = domain.predicates[pred]
    if len(args) != len(types):
        raise PddlError(
            f"{where}: ({pred} ...) takes {len(types)} argument(s), got {len(args)} in "
            f"{_atom_text(words)}"
        )
    for arg, want in zip(args, types):
        if arg not in objects:
            raise PddlError(
                f"{where}: {_atom_text(words)} uses undeclared object {arg!r}"
            )
        if not domain.is_subtype(objects[arg], want):
            raise PddlError(
                f"{where}: {_atom_text(words)}: {arg!r} is a {objects[arg]}, {pred} needs a {want}"
            )
    return (pred, *args)


# ---------------------------------------------------------------------------
# grounding and search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundAction:
    name: str
    args: tuple[str, ...]
    pre_pos: frozenset[Atom]
    pre_neg: frozenset[Atom]
    add: frozenset[Atom]
    delete: frozenset[Atom]

    def text(self) -> str:
        return _atom_text((self.name, *self.args))


@dataclass
class PlanResult:
    plan: list[GroundAction] | None
    expanded: int = 0
    reason: str = ""
    unreachable: list[str] = field(default_factory=list)

    @property
    def feedback(self) -> str:
        if self.plan is not None:
            return f"plan found ({len(self.plan)} actions)"
        text = self.reason
        if self.unreachable:
            text += (
                "; goal literals unreachable from :init even ignoring delete effects: "
                + ", ".join(self.unreachable)
            )
        return text


def _ground(domain: Domain, problem: Problem) -> list[GroundAction]:
    """Every ground action whose static preconditions hold in :init."""
    dynamic = {a[0] for act in domain.actions.values() for a in act.add + act.delete}
    by_type: dict[str, list[str]] = {}
    for obj, typ in problem.objects.items():
        for want in domain.parents:
            if domain.is_subtype(typ, want):
                by_type.setdefault(want, []).append(obj)
    out = []
    for action in domain.actions.values():
        names = [var for var, _ in action.params]
        choices = [sorted(by_type.get(typ, [])) for _, typ in action.params]
        for values in itertools.product(*choices):
            binding = dict(zip(names, values))

            def sub(template: tuple[str, ...]) -> Atom:
                return (template[0], *(binding.get(a, a) for a in template[1:]))

            pre_pos = frozenset(sub(t) for t in action.pre_pos)
            pre_neg = frozenset(sub(t) for t in action.pre_neg)
            if any(a[0] not in dynamic and a not in problem.init for a in pre_pos):
                continue
            if any(a[0] not in dynamic and a in problem.init for a in pre_neg):
                continue
            out.append(
                GroundAction(
                    action.name,
                    tuple(values),
                    pre_pos,
                    pre_neg,
                    frozenset(sub(t) for t in action.add),
                    frozenset(sub(t) for t in action.delete),
                )
            )
    return out


def _unreachable(problem: Problem, actions: list[GroundAction]) -> list[str]:
    """Goal literals the delete relaxation cannot reach (negative preconditions assumed satisfiable)."""
    reached = set(problem.init)
    changed = True
    while changed:
        changed = False
        for act in actions:
            if act.pre_pos <= reached and not act.add <= reached:
                reached |= act.add
                changed = True
    deletable = {a for act in actions for a in act.delete}
    out = [_atom_text(a) for a in sorted(problem.goal_pos - reached)]
    out += [
        f"(not {_atom_text(a)})"
        for a in sorted(problem.goal_neg)
        if a in problem.init and a not in deletable
    ]
    return out


def search(
    domain: Domain,
    problem: Problem,
    *,
    max_expansions: int = MAX_EXPANSIONS,
    time_limit_s: float = TIME_LIMIT_S,
) -> PlanResult:
    """A* with the goal-count heuristic from :init to the goal."""
    actions = _ground(domain, problem)
    unreachable = _unreachable(problem, actions)
    if unreachable:
        return PlanResult(None, 0, "no plan exists", unreachable)
    goal_pos, goal_neg = problem.goal_pos, problem.goal_neg

    def h(state: frozenset[Atom]) -> int:
        return len(goal_pos - state) + len(goal_neg & state)

    by_pre: dict[Atom, list[GroundAction]] = {}
    free: list[GroundAction] = []
    for act in actions:
        if act.pre_pos:
            by_pre.setdefault(min(act.pre_pos), []).append(act)
        else:
            free.append(act)
    start = problem.init
    counter = itertools.count()
    frontier = [(h(start), h(start), next(counter), start)]
    parents: dict[frozenset[Atom], tuple[frozenset[Atom], GroundAction] | None] = {
        start: None
    }
    cost = {start: 0}
    expanded = 0
    deadline = time.monotonic() + time_limit_s
    while frontier:
        _, _, _, state = heapq.heappop(frontier)
        if not goal_pos - state and not goal_neg & state:
            plan = []
            node = state
            while parents[node] is not None:
                node, act = parents[node]
                plan.append(act)
            return PlanResult(plan[::-1], expanded)
        expanded += 1
        if expanded > max_expansions or time.monotonic() > deadline:
            return PlanResult(
                None,
                expanded,
                f"search stopped after {expanded - 1} expansions without reaching the goal",
            )
        g = cost[state] + 1
        candidates = [a for atom in state for a in by_pre.get(atom, ())] + free
        for act in candidates:
            if not act.pre_pos <= state or act.pre_neg & state:
                continue
            nxt = (state - act.delete) | act.add
            if nxt in cost and cost[nxt] <= g:
                continue
            cost[nxt] = g
            parents[nxt] = (state, act)
            score = h(nxt)
            heapq.heappush(frontier, (g + score, score, next(counter), nxt))
    return PlanResult(
        None, expanded, "no plan exists (the reachable states are exhausted)"
    )


def apply(state: frozenset[Atom], action: GroundAction) -> frozenset[Atom]:
    """The state after ``action`` (its preconditions are not checked)."""
    return (state - action.delete) | action.add


def extract_pddl(text: str, kind: str = "problem") -> str | None:
    """The first ``(define (problem ...) ...)`` (or domain) in a model reply, fenced or not."""
    for block in re.findall(
        r"```(?:pddl|lisp|scheme)?\s*\n(.*?)```", text, re.S | re.I
    ):
        if re.search(rf"\(\s*define\s*\(\s*{kind}\b", block, re.I):
            return block.strip()
    match = re.search(rf"\(\s*define\s*\(\s*{kind}\b", text, re.I)
    if match is None:
        return None
    depth = 0
    for i in range(match.start(), len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[match.start() : i + 1]
    return text[match.start() :]
