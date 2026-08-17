"""Shared PPDDL runtime for submission-time evaluation and sampling.

This module contains only PPDDL concerns.  It deliberately does not learn an
action model and does not compute evaluation metrics.  Its two consumers are:

* ``load_and_evaluate_ppddl_obs_actions.py`` for observation support and TADR;
* ``sample_sequences.py`` for PPDDL-constrained generation.

Both consumers therefore use the same parser, precondition semantics, and
observation-effect lookup.  In particular, a grounded action is considered
applicable only when its schema precondition holds in the supplied state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence


Fact = tuple[str, tuple[str, ...]]
ObservationSet = frozenset[Fact]


def sanitize_symbol(value: str) -> str:
    """Convert a grounded value into a legal PDDL symbol."""
    clean = "".join(char if char.isalnum() or char == "_" else "_" for char in value)
    if not clean:
        return "v"
    return clean.lower() if clean[0].isalpha() else f"v_{clean}"


@dataclass(frozen=True)
class ActionSpec:
    name: str
    parameters: list[str]
    precondition: object | None
    effect: object | None
    raw: object | None = None


@dataclass(frozen=True)
class ConditionalBlock:
    condition: object
    outcomes: list[tuple[ObservationSet, float]]


@dataclass(frozen=True)
class TransitionTables:
    """Observation-generative transitions extracted from a PPDDL domain."""
    unconditioned: dict[str, list[tuple[ObservationSet, float]]]
    conditioned: dict[str, list[ConditionalBlock]]


def parse_grounded_predicate(raw: str) -> Fact:
    """Parse a repository predicate and remove its patient identifier."""
    if "(" not in raw:
        return raw.strip(), ()
    name, argument_text = raw.split("(", 1)
    argument_text = argument_text.rsplit(")", 1)[0]
    arguments = tuple(item.strip() for item in argument_text.split(",") if item.strip())
    return name.strip(), arguments[1:] if arguments else ()


def tokenize_ppddl(text: str) -> list[str]:
    """Remove comments and split PPDDL text into parser tokens."""
    text = re.sub(r";[^\n]*", "", text)
    return re.findall(r"\(|\)|[^\s()]+", text)


def parse_sexpr(tokens: Sequence[str]) -> object:
    """Convert PPDDL tokens into nested Python list expressions."""
    def parse_at(index: int) -> tuple[object, int]:
        if index >= len(tokens) or tokens[index] != "(":
            return tokens[index], index + 1
        result: list[object] = []
        index += 1
        while index < len(tokens) and tokens[index] != ")":
            value, index = parse_at(index)
            result.append(value)
        if index >= len(tokens):
            raise ValueError("Unbalanced PPDDL parentheses")
        return result, index + 1

    tree, position = parse_at(0)
    if position != len(tokens):
        raise ValueError("Unexpected content after PPDDL expression")
    return tree


def load_ppddl_domain(path: Path) -> object:
    """Read and parse one PPDDL domain file."""
    return parse_sexpr(tokenize_ppddl(path.read_text(encoding="utf-8")))


def find_action_specs(tree: object) -> list[ActionSpec]:
    """Recursively extract action schemas from a parsed PPDDL domain."""
    result: list[ActionSpec] = []

    def visit(node: object) -> None:
        if not isinstance(node, list):
            return
        if len(node) >= 2 and node[0] == ":action":
            parameters: list[str] = []
            precondition = None
            effect = None
            index = 2
            while index + 1 < len(node):
                key, value = node[index], node[index + 1]
                if key == ":parameters" and isinstance(value, list):
                    parameters = [str(item) for item in value if str(item).startswith("?")]
                elif key == ":precondition":
                    precondition = value
                elif key == ":effect":
                    effect = value
                index += 2
            result.append(ActionSpec(str(node[1]), parameters, precondition, effect, node))
            return
        for child in node:
            visit(child)

    visit(tree)
    return result


def _atom(node: object, environment: dict[str, str] | None = None) -> Fact | None:
    if not isinstance(node, list) or not node:
        return None
    environment = environment or {}
    return str(node[0]), tuple(environment.get(str(item), str(item)) for item in node[1:])


def condition_holds(
    condition: object,
    state: set[Fact],
    environment: dict[str, str] | None = None,
) -> bool:
    """Evaluate the PPDDL condition forms used by the repository."""
    environment = environment if environment is not None else {}
    if condition is None:
        return True
    if isinstance(condition, str):
        return condition.lower() not in {"false", "nil"}
    if not isinstance(condition, list) or not condition:
        return True
    head = str(condition[0]).lower()
    if head == "and":
        return all(condition_holds(item, state, environment) for item in condition[1:])
    if head == "or":
        for item in condition[1:]:
            branch = dict(environment)
            if condition_holds(item, state, branch):
                environment.clear()
                environment.update(branch)
                return True
        return False
    if head == "not":
        return not condition_holds(condition[1], state, dict(environment))
    if head == "=":
        if len(condition) < 3:
            return False
        left_name, right_name = str(condition[1]), str(condition[2])
        left = environment.get(left_name, left_name if not left_name.startswith("?") else None)
        right = environment.get(right_name, right_name if not right_name.startswith("?") else None)
        if left is None and right is not None and left_name.startswith("?"):
            environment[left_name] = right
            left = right
        if right is None and left is not None and right_name.startswith("?"):
            environment[right_name] = left
            right = left
        return left == right

    name = str(condition[0])
    pattern = [str(item) for item in condition[1:]]
    # Unbound variables in observation preconditions are existential.
    for candidate_name, candidate_args in state:
        if candidate_name != name or len(candidate_args) != len(pattern):
            continue
        branch = dict(environment)
        matched = True
        for term, value in zip(pattern, candidate_args):
            if term.startswith("?"):
                if term in branch and branch[term] != value:
                    matched = False
                    break
                branch[term] = value
            elif term != value:
                matched = False
                break
        if matched:
            environment.clear()
            environment.update(branch)
            return True
    return False


def eval_precondition_existential(
    condition: object,
    state: set[Fact],
) -> bool:
    """Evaluate an ungrounded precondition using the legacy schema semantics.

    This is intentionally separate from :func:`condition_holds`.  The action
    predictor filters *action schemas* before it knows the next action's
    arguments, so free variables are treated as existential wildcards.  This
    preserves the behavior of the former evaluator helper while grounded
    sampling uses ``condition_holds`` with an explicit variable environment.
    """
    if isinstance(condition, str):
        if condition.startswith("?"):
            return True
        return (condition, ()) in state
    if not isinstance(condition, list) or not condition:
        return False

    head = str(condition[0]).lower()
    if head == "and":
        return all(eval_precondition_existential(item, state) for item in condition[1:])
    if head == "or":
        return any(eval_precondition_existential(item, state) for item in condition[1:])
    if head == "not":
        return len(condition) < 2 or not eval_precondition_existential(condition[1], state)

    # Remove any inline PDDL type annotations from predicate arguments.
    raw_args = [str(item) for item in condition[1:]]
    args: list[str] = []
    index = 0
    while index < len(raw_args):
        if raw_args[index] == "-" and index + 1 < len(raw_args):
            index += 2
        else:
            args.append(raw_args[index])
            index += 1

    name = str(condition[0])
    if not any(argument.startswith("?") for argument in args):
        return (name, tuple(args)) in state

    return any(
        fact_name == name
        and len(fact_args) == len(args)
        and all(pattern.startswith("?") or pattern == value for pattern, value in zip(args, fact_args))
        for fact_name, fact_args in state
    )


def build_precondition_map(actions: list[ActionSpec]) -> dict[str, object]:
    """Map each action name to its parsed precondition expression."""
    return {
        action.name: action.precondition
        for action in actions
        if action.precondition is not None
    }


def _effect_outcomes(effect: object, action_name: str) -> list[tuple[ObservationSet, float]]:
    if not isinstance(effect, list) or not effect:
        return [(frozenset(), 1.0)]
    head = str(effect[0]).lower()
    if head == "probabilistic":
        outcomes: list[tuple[ObservationSet, float]] = []
        index = 1
        while index + 1 < len(effect):
            try:
                probability = float(effect[index])
            except (TypeError, ValueError):
                index += 2
                continue
            for observation, child_probability in _effect_outcomes(effect[index + 1], action_name):
                outcomes.append((observation, probability * child_probability))
            index += 2
        return outcomes or [(frozenset(), 1.0)]
    if head in {"and", "oneof"}:
        combined: list[tuple[ObservationSet, float]] = [(frozenset(), 1.0)]
        for child in effect[1:]:
            combined = [
                (left | right, left_probability * right_probability)
                for left, left_probability in combined
                for right, right_probability in _effect_outcomes(child, action_name)
            ]
        return combined
    if head == "when" and len(effect) >= 3:
        return _effect_outcomes(effect[2], action_name)
    if head in {"not", "finished", "done_" + action_name}:
        return [(frozenset(), 1.0)]
    atom = _atom(effect)
    if atom is None or atom[0] == action_name or atom[0].startswith("done_"):
        return [(frozenset(), 1.0)]
    return [(frozenset({atom}), 1.0)]


def _normalize_outcomes(outcomes: list[tuple[ObservationSet, float]]) -> list[tuple[ObservationSet, float]]:
    combined: dict[ObservationSet, float] = {}
    for outcome, probability in outcomes:
        combined[outcome] = combined.get(outcome, 0.0) + probability
    total = sum(combined.values())
    if total <= 0:
        return []
    return sorted(
        ((outcome, probability / total) for outcome, probability in combined.items()),
        key=lambda item: (-item[1], sorted(item[0])),
    )


def build_transition_tables(actions: list[ActionSpec], mode: str = "observation") -> TransitionTables:
    """Extract unconditional and conditional observation outcomes by action."""
    if mode != "observation":
        raise ValueError("The shared submission runtime supports observation transitions only")
    unconditioned: dict[str, list[tuple[ObservationSet, float]]] = {}
    conditioned: dict[str, list[ConditionalBlock]] = {}
    for action in actions:
        direct: list[tuple[ObservationSet, float]] = []
        blocks: list[ConditionalBlock] = []
        if isinstance(action.effect, list) and action.effect and action.effect[0] == "and":
            for child in action.effect[1:]:
                if isinstance(child, list) and child and child[0] == "when" and len(child) >= 3:
                    blocks.append(ConditionalBlock(child[1], _effect_outcomes(child[2], action.name)))
                else:
                    direct.extend(_effect_outcomes(child, action.name))
        else:
            direct = _effect_outcomes(action.effect, action.name)
        unconditioned[action.name] = _normalize_outcomes(direct)
        conditioned[action.name] = blocks
    return TransitionTables(unconditioned, conditioned)


def lookup_distribution(
    transitions: TransitionTables,
    action_name: str,
    action_args: tuple[str, ...],
    state: set[Fact],
) -> list[tuple[ObservationSet, float]]:
    """Return the PPDDL observation distribution for one grounded action."""
    matches: list[tuple[ObservationSet, float]] = []
    # The action schema parameter order is recovered from the conditional
    # equality variables when possible; action_args are also accepted by the
    # sampler for domains whose branches use positional variables.
    for block in transitions.conditioned.get(action_name, []):
        variables: list[str] = []

        def collect(node: object) -> None:
            if isinstance(node, list):
                if node and node[0] == "=" and len(node) >= 3:
                    for term in node[1:3]:
                        value = str(term)
                        if value.startswith("?") and value not in variables:
                            variables.append(value)
                for child in node:
                    collect(child)

        collect(block.condition)
        environment = dict(zip(variables, action_args))
        if condition_holds(block.condition, state, environment):
            matches.extend(block.outcomes)
    return _normalize_outcomes(matches) if matches else transitions.unconditioned.get(action_name, [])


def grounded_precondition_holds(spec: ActionSpec, candidate: Fact, state: set[Fact]) -> bool:
    """Check whether one grounded action is legal in the supplied state."""
    if spec.precondition is None:
        return True
    name, arguments = candidate
    environment = dict(zip(spec.parameters, arguments))
    candidate_state = set(state)
    candidate_state.add(candidate)
    return condition_holds(spec.precondition, candidate_state, environment)


def legal_grounded_actions(
    actions: dict[str, ActionSpec],
    vocabulary: set[str],
    state: set[Fact],
) -> set[str]:
    """Return the only grounded actions permitted for sampling/scoring."""
    legal = set()
    for value in vocabulary:
        name, arguments = parse_action_key(value)
        spec = actions.get(name)
        if spec is not None and grounded_precondition_holds(spec, (name, arguments), state):
            legal.add(value)
    return legal


def legal_grounded_action_facts(
    actions: dict[str, ActionSpec],
    candidates: set[Fact],
    state: set[Fact],
    done_actions: Sequence[str] = (),
) -> set[Fact]:
    """Return legal grounded action facts for a sampler candidate set."""
    candidate_state = set(state)
    candidate_state.update((f"done_{name}", ()) for name in done_actions)
    legal: set[Fact] = set()
    for candidate in candidates:
        spec = actions.get(candidate[0])
        if spec is not None and grounded_precondition_holds(spec, candidate, candidate_state):
            legal.add(candidate)
    return legal


def parse_action_key(value: str) -> Fact:
    """Parse an internal ``action(arg1, ...)`` key into name and arguments."""
    if "(" not in value:
        return value, ()
    name, argument_text = value.split("(", 1)
    arguments = tuple(item.strip() for item in argument_text.rsplit(")", 1)[0].split(",") if item.strip())
    return name.strip(), arguments
