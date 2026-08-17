"""Evaluate PPDDL observation outcomes and next actions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import ppddl_runtime as runtime

Fact = tuple[str, tuple[str, ...]]
ObservationSet = frozenset[Fact]


@dataclass(frozen=True)
class ActionSpec:
    name: str
    parameters: list[str]
    precondition: object | None
    effect: object | None


@dataclass(frozen=True)
class ConditionalObservationBlock:
    condition: object
    outcomes: list[tuple[ObservationSet, float]]


@dataclass(frozen=True)
class ObservationTransitions:
    unconditioned: dict[str, list[tuple[ObservationSet, float]]]
    conditioned: dict[str, list[ConditionalObservationBlock]]


@dataclass(frozen=True)
class CaseMetrics:
    case_id: str
    steps: int
    supported_steps: int
    unsupported_steps: int
    top_1_acc: float
    top_3_acc: float
    avg_neg_log_prob: float
    tadr: float
    observation_coverage: float


@dataclass(frozen=True)
class StepMetrics:
    case_id: str
    step_index: int
    current_action: str
    next_action: str
    observation_probability: float
    observation_supported: bool
    legal_grounded_actions: int
    gold_legal: bool
    probability: float
    rank: int | None
    top_1_hit: bool
    top_3_hit: bool
    scored: bool


# ---------------------------------------------------------------------------
# Basic data and symbol handling
# ---------------------------------------------------------------------------


def load_object(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_grounded_predicate(raw: str) -> Fact:
    """Parse a repository predicate and remove its leading patient ID."""
    # Sequence records include a patient/case identifier as the first
    # argument.  It is deliberately removed so training and PPDDL candidates
    # compare actions across different patients.
    if "(" not in raw:
        return raw.strip(), ()
    name, argument_text = raw.split("(", 1)
    argument_text = argument_text.rsplit(")", 1)[0]
    arguments = tuple(item.strip() for item in argument_text.split(",") if item.strip())
    return name.strip(), arguments[1:] if arguments else ()


def load_sequences(path: Path, predicate_key: str) -> dict[str, list[Fact]]:
    raw = load_object(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    result: dict[str, list[Fact]] = {}
    for case_id, record in raw.items():
        if not isinstance(record, dict):
            continue
        values = record.get(predicate_key, [])
        if not isinstance(values, list):
            continue
        result[str(case_id)] = [parse_grounded_predicate(str(item)) for item in values]
    return result


def action_key(fact: Fact) -> str:
    name, arguments = fact
    return f"{name}({', '.join(arguments)})" if arguments else f"{name}()"


def parse_action_key(value: str) -> Fact:
    """Parse an internal grounded-action key without dropping an argument."""
    if "(" not in value:
        return value, ()
    name, argument_text = value.split("(", 1)
    argument_text = argument_text.rsplit(")", 1)[0]
    arguments = tuple(item.strip() for item in argument_text.split(",") if item.strip())
    return name.strip(), arguments


def load_classification(path: Path) -> tuple[set[str], set[str]]:
    value = load_object(path)
    if not isinstance(value, dict):
        raise ValueError(f"Expected classification object in {path}")
    return set(value.get("action", [])), set(value.get("observation", []))


def load_groundings(path: Path) -> dict[str, dict[str, list[str]]]:
    value = load_object(path)
    if not isinstance(value, dict):
        raise ValueError(f"Expected grounding dictionary in {path}")
    return value


def parse_overwrite_predicates(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def observation_to_atoms(fact: Fact, groundings: dict) -> list[Fact]:
    """Flatten a grounded observation into the atoms used by PPDDL effects."""
    # The PPDDL compiler represents observation values using the argument names
    # from template_groundings_dict.json.  This must match the domain's effect
    # atoms exactly or every observation will appear unsupported.
    name, values = fact
    argument_names = [
        argument
        for argument in groundings.get(name, {})
        if argument != "patient_id"
    ]
    if not argument_names:
        return [(name, ())]
    return [
        (argument, (value,))
        for argument, value in zip(argument_names, values)
    ]


def normalize_observations(
    observations: Iterable[Fact], groundings: dict
) -> ObservationSet:
    """Convert trailing sequence observations into a PPDDL outcome set."""
    return frozenset(
        atom
        for observation in observations
        for atom in observation_to_atoms(observation, groundings)
    )


def merge_observation_state(
    state: set[Fact],
    observations: Iterable[Fact],
    groundings: dict,
    overwrite: set[str],
) -> None:
    """Update state using the same accumulate/overwrite policy as training."""
    # State is persistent across actions.  Only explicitly configured
    # overwrite predicates discard their previous value; all other facts stay
    # available for later PPDDL precondition checks.
    latest: dict[str, Fact] = {}
    for observation in observations:
        for atom in observation_to_atoms(observation, groundings):
            name, _ = atom
            if name in overwrite:
                previous = next((item for item in state if item[0] == name), None)
                if previous is not None:
                    state.discard(previous)
                latest[name] = atom
            state.add(atom)


def split_segments(
    sequence: list[Fact], action_names: set[str], observation_names: set[str]
) -> list[tuple[Fact, list[Fact], int]]:
    """Return each action with observations until the next action."""
    # An action's trailing observations are its observed outcome.  The next
    # action starts a new segment, so observations are never assigned to two
    # neighboring actions.
    segments: list[tuple[Fact, list[Fact], int]] = []
    index = 0
    while index < len(sequence):
        if sequence[index][0] not in action_names:
            index += 1
            continue
        action = sequence[index]
        start = index
        index += 1
        trailing: list[Fact] = []
        while index < len(sequence) and sequence[index][0] not in action_names:
            if sequence[index][0] in observation_names:
                trailing.append(sequence[index])
            index += 1
        segments.append((action, trailing, start))
    return segments


def active_context(
    segments: list[tuple[Fact, list[Fact], int]],
    index: int,
    window: int | None,
    overwrite: set[str],
    groundings: dict,
) -> ObservationSet:
    """Build the rolling observation context used by the action predictor."""
    # This rolling context is used only by the learned next-action predictor.
    # It is separate from the full persistent PPDDL state used for legality.
    start = 0 if window is None else max(0, index - window + 1)
    state: set[Fact] = set()
    for _action, observations, _position in segments[start : index + 1]:
        merge_observation_state(state, observations, groundings, overwrite)
    return frozenset(state)


# ---------------------------------------------------------------------------
# Minimal standalone PPDDL parser
# ---------------------------------------------------------------------------


def tokenize_ppddl(text: str) -> list[str]:
    # PPDDL comments begin with ';' and run to the end of the line.  The
    # remaining tokens are sufficient for the repository's S-expression style
    # domains.
    text = re.sub(r";[^\n]*", "", text)
    return re.findall(r"\(|\)|[^\s()]+", text)


def parse_sexpr(tokens: Sequence[str]) -> object:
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


def load_domain(path: Path) -> object:
    return parse_sexpr(tokenize_ppddl(path.read_text(encoding="utf-8")))


def find_action_specs(tree: object) -> list[ActionSpec]:
    """Extract action names, parameters, preconditions, and effects."""
    # Actions are nested below (define ...), so this visitor walks the entire
    # parsed tree instead of assuming actions are top-level list elements.
    result: list[ActionSpec] = []
    def visit(node: object) -> None:
        if not isinstance(node, list):
            return
        if len(node) >= 2 and node[0] == ":action":
            form = node
            name = str(form[1])
            parameters: list[str] = []
            precondition = None
            effect = None
            index = 2
            while index + 1 < len(form):
                key = form[index]
                value = form[index + 1]
                if key == ":parameters" and isinstance(value, list):
                    parameters = [str(item) for item in value if str(item).startswith("?")]
                elif key == ":precondition":
                    precondition = value
                elif key == ":effect":
                    effect = value
                index += 2
            result.append(ActionSpec(name, parameters, precondition, effect))
            return
        for child in node:
            visit(child)

    visit(tree)
    return result


def atom_from_tree(node: object, environment: dict[str, str] | None = None) -> Fact | None:
    if not isinstance(node, list) or not node:
        return None
    name = str(node[0])
    environment = environment or {}
    values = tuple(environment.get(str(item), str(item)) for item in node[1:])
    return name, values


def condition_holds(
    condition: object,
    state: set[Fact],
    environment: dict[str, str] | None = None,
) -> bool:
    """Evaluate the PPDDL condition forms used by repository domains."""
    # This evaluator intentionally implements the positive/negative,
    # conjunction, disjunction, equality, and atom forms used by the project.
    # Unsupported constructs should fail closed rather than mark an action
    # legal accidentally.
    # Keep the caller's environment object so variable bindings discovered in
    # one conjunct remain available to later conjuncts.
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
        # OR branches need isolated environments: a failed branch must not
        # leave variable bindings behind for the next branch.
        for item in condition[1:]:
            branch_environment = dict(environment)
            if condition_holds(item, state, branch_environment):
                environment.clear()
                environment.update(branch_environment)
                return True
        return False
    if head == "not":
        return not condition_holds(condition[1], state, dict(environment))
    if head == "=":
        if len(condition) < 3:
            return False
        left_term = str(condition[1])
        right_term = str(condition[2])
        left = environment.get(left_term)
        right = environment.get(right_term)
        if left is None and not left_term.startswith("?"):
            left = left_term
        if right is None and not right_term.startswith("?"):
            right = right_term
        if left is None and right is not None and left_term.startswith("?"):
            environment[left_term] = right
            left = right
        if right is None and left is not None and right_term.startswith("?"):
            environment[right_term] = left
            right = left
        return left == right
    if not isinstance(condition, list) or not condition:
        return False

    # PPDDL observation preconditions frequently contain an unbound variable,
    # for example (status ?obs_status).  Such an atom is existential: it holds
    # when any matching state fact can bind the variable consistently.
    name = str(condition[0])
    pattern_terms = [str(item) for item in condition[1:]]
    for candidate_name, candidate_args in state:
        if candidate_name != name or len(candidate_args) != len(pattern_terms):
            continue
        candidate_environment = dict(environment)
        matches = True
        for term, value in zip(pattern_terms, candidate_args):
            if term.startswith("?"):
                bound = candidate_environment.get(term)
                if bound is not None and bound != value:
                    matches = False
                    break
                candidate_environment[term] = value
            elif term != value:
                matches = False
                break
        if matches:
            environment.clear()
            environment.update(candidate_environment)
            return True
    return False


def action_variables(condition: object, action_name: str) -> list[str]:
    """Find variables in the action's own atom, if its precondition has one."""
    found: list[str] = []
    if isinstance(condition, list):
        if condition and condition[0] == action_name:
            found.extend(str(item) for item in condition[1:] if str(item).startswith("?"))
        for child in condition:
            found.extend(action_variables(child, action_name))
    return list(dict.fromkeys(found))


def grounded_precondition_holds(
    spec: ActionSpec, candidate: Fact, state: set[Fact]
) -> bool:
    # Bind the schema variables to one grounded candidate, then evaluate the
    # candidate-specific precondition against the state after the current
    # action has emitted its observations.
    if spec.precondition is None:
        return True
    name, arguments = candidate
    variables = action_variables(spec.precondition, name)
    if not variables:
        variables = spec.parameters[: len(arguments)]
    if len(variables) != len(arguments):
        return False
    environment = dict(zip(variables, arguments))
    candidate_state = set(state)
    candidate_state.add((name, arguments))
    return condition_holds(spec.precondition, candidate_state, environment)


# ---------------------------------------------------------------------------
# PPDDL observation-effect extraction
# ---------------------------------------------------------------------------


def probability_number(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def effect_outcomes(
    effect: object,
    action_name: str,
) -> list[tuple[ObservationSet, float]]:
    """Extract observation sets from a probabilistic effect tree."""
    # Control facts such as done_* and finished are intentionally discarded.
    # The evaluator is checking observation outcomes, not whether the action
    # completion bookkeeping appears in the observed sequence.
    if not isinstance(effect, list) or not effect:
        return [(frozenset(), 1.0)]
    head = str(effect[0]).lower()
    if head == "probabilistic":
        outcomes: list[tuple[ObservationSet, float]] = []
        index = 1
        while index + 1 < len(effect):
            probability = probability_number(effect[index])
            if probability is None:
                index += 2
                continue
            child = effect[index + 1]
            child_outcomes = effect_outcomes(child, action_name)
            outcomes.extend((observations, probability * child_probability)
                             for observations, child_probability in child_outcomes)
            index += 2
        return outcomes or [(frozenset(), 1.0)]
    if head in {"and", "oneof"}:
        combined: list[tuple[ObservationSet, float]] = [(frozenset(), 1.0)]
        for child in effect[1:]:
            child_outcomes = effect_outcomes(child, action_name)
            combined = [
                (left | right, left_probability * right_probability)
                for left, left_probability in combined
                for right, right_probability in child_outcomes
            ]
        return combined
    if head == "when" and len(effect) >= 3:
        # The condition is handled by the caller.  For extraction, retain the
        # effect branch itself and ignore the condition here.
        return effect_outcomes(effect[2], action_name)
    if head in {"not", "done_" + action_name, "finished"}:
        return [(frozenset(), 1.0)]
    atom = atom_from_tree(effect)
    if atom is None or atom[0] == action_name or atom[0].startswith("done_"):
        return [(frozenset(), 1.0)]
    return [(frozenset({atom}), 1.0)]


def transition_tables(actions: list[ActionSpec]) -> ObservationTransitions:
    # Conditional branches are retained separately because their equality or
    # state conditions must be evaluated for the current grounded action/state.
    # Direct effects form the action-level fallback distribution.
    unconditioned: dict[str, list[tuple[ObservationSet, float]]] = {}
    conditioned: dict[str, list[ConditionalObservationBlock]] = {}
    for spec in actions:
        direct: list[tuple[ObservationSet, float]] = []
        blocks: list[ConditionalObservationBlock] = []
        if isinstance(spec.effect, list) and spec.effect and spec.effect[0] == "and":
            for child in spec.effect[1:]:
                if isinstance(child, list) and child and child[0] == "when" and len(child) >= 3:
                    blocks.append(ConditionalObservationBlock(
                        child[1], effect_outcomes(child[2], spec.name)
                    ))
                else:
                    direct.extend(effect_outcomes(child, spec.name))
        else:
            direct = effect_outcomes(spec.effect, spec.name)
        unconditioned[spec.name] = normalize_outcomes(direct)
        conditioned[spec.name] = blocks
    return ObservationTransitions(unconditioned, conditioned)


def normalize_outcomes(
    outcomes: Iterable[tuple[ObservationSet, float]],
) -> list[tuple[ObservationSet, float]]:
    combined: dict[ObservationSet, float] = {}
    for outcome, probability in outcomes:
        combined[outcome] = combined.get(outcome, 0.0) + float(probability)
    total = sum(combined.values())
    if total <= 0:
        return []
    return sorted(
        ((outcome, probability / total) for outcome, probability in combined.items()),
        key=lambda item: (-item[1], sorted(item[0])),
    )


def lookup_observation_distribution(
    tables: ObservationTransitions,
    action: Fact,
    state: set[Fact],
    spec: ActionSpec | None = None,
) -> list[tuple[ObservationSet, float]]:
    # Delegate PPDDL branch selection to the shared runtime so evaluation and
    # sampling use identical observation semantics.
    return runtime.lookup_distribution(tables, action[0], action[1], state)


# ---------------------------------------------------------------------------
# Training the grounded action-observation predictor
# ---------------------------------------------------------------------------


def train_predictor(
    sequences: dict[str, list[Fact]],
    actions: set[str],
    observations: set[str],
    groundings: dict,
    window: int | None,
    overwrite: set[str],
    alpha: float,
) -> tuple[
    dict[str, list[tuple[str, float]]],
    dict[tuple[str, ObservationSet], list[tuple[str, float]]],
    list[tuple[str, float]],
    set[str],
]:
    """Learn grounded DFG, context-conditioned, and global distributions."""
    # Learn three related structures:
    #   - grounded DFG transitions;
    #   - exact (current action, observation context) transitions;
    #   - a global fallback distribution for unseen contexts/actions.
    dfg: dict[str, dict[str, int]] = {}
    action_obs: dict[tuple[str, ObservationSet], dict[str, int]] = {}
    global_counts: dict[str, int] = {}
    vocabulary: set[str] = set()
    for sequence in sequences.values():
        segments = split_segments(sequence, actions, observations)
        # Include every grounded action in the legality vocabulary, including
        # terminal actions that have no observed successor.
        vocabulary.update(action_key(action) for action, _obs, _position in segments)
        for index in range(len(segments) - 1):
            current, _current_obs, _ = segments[index]
            target, _target_obs, _ = segments[index + 1]
            current_key = action_key(current)
            target_key = action_key(target)
            vocabulary.add(current_key)
            vocabulary.add(target_key)
            global_counts[target_key] = global_counts.get(target_key, 0) + 1
            context = active_context(segments, index, window, overwrite, groundings)
            dfg.setdefault(current_key, {})[target_key] = dfg.setdefault(current_key, {}).get(target_key, 0) + 1
            action_obs.setdefault((current_key, context), {})[target_key] = (
                action_obs.setdefault((current_key, context), {}).get(target_key, 0) + 1
            )

    def smooth(counts: dict[str, int]) -> list[tuple[str, float]]:
        # Additive smoothing keeps seen outcomes nonzero and gives rare
        # outcomes a small probability before legality masking.
        if not counts:
            return []
        denominator = sum(counts.values()) + alpha * len(counts)
        return sorted(
            ((name, (count + alpha) / denominator) for name, count in counts.items()),
            key=lambda item: (-item[1], item[0]),
        )

    dfg_probs = {key: smooth(value) for key, value in dfg.items()}
    context_probs = {key: smooth(value) for key, value in action_obs.items()}
    return dfg_probs, context_probs, smooth(global_counts), vocabulary


def predictor_distribution(
    current: str,
    context: ObservationSet,
    dfg: dict[str, list[tuple[str, float]]],
    action_obs: dict[tuple[str, ObservationSet], list[tuple[str, float]]],
    global_probs: list[tuple[str, float]],
    allow_global_fallback: bool,
) -> list[tuple[str, float]]:
    distribution = action_obs.get((current, context), dfg.get(current, []))
    if distribution or not allow_global_fallback:
        return distribution
    return global_probs


def legal_actions(
    action_specs: dict[str, ActionSpec],
    vocabulary: set[str],
    state: set[Fact],
) -> set[str]:
    """Return grounded action keys whose PPDDL preconditions hold."""
    # Legality is evaluated over the training action vocabulary.  This avoids
    # inventing grounded actions at test time while still checking every known
    # grounded binding against its PPDDL schema.
    return {
        candidate
        for candidate in vocabulary
        if (spec := action_specs.get(parse_action_key(candidate)[0])) is not None
        and grounded_precondition_holds(spec, parse_action_key(candidate), state)
    }


# ---------------------------------------------------------------------------
# Scoring and output
# ---------------------------------------------------------------------------


def score_case(
    case_id: str,
    sequence: list[Fact],
    action_names: set[str],
    observation_names: set[str],
    groundings: dict,
    dfg: dict[str, list[tuple[str, float]]],
    action_obs: dict[tuple[str, ObservationSet], list[tuple[str, float]]],
    global_probs: list[tuple[str, float]],
    vocabulary: set[str],
    tables: ObservationTransitions,
    specs: dict[str, ActionSpec],
    window: int | None,
    overwrite: set[str],
    epsilon: float,
    minimum_observation_probability: float,
    require_supported_prefix: bool,
    allow_global_fallback: bool,
) -> tuple[CaseMetrics, list[StepMetrics]]:
    # Each loop iteration evaluates the transition current_action -> next_action
    # using teacher-forced observed history.  It is not a free-running rollout.
    segments = split_segments(sequence, action_names, observation_names)
    state: set[Fact] = set()
    if sequence and (not segments or segments[0][2] > 0):
        merge_observation_state(state, sequence[: segments[0][2] if segments else len(sequence)], groundings, overwrite)
    prefix_supported = True
    rows: list[StepMetrics] = []
    supported = unsupported = top1 = top3 = tadr_count = 0
    nll = 0.0

    for index, (current, trailing, step_index) in enumerate(segments[:-1]):
        target = segments[index + 1][0]
        current_key = action_key(current)
        target_key = action_key(target)
        observed = normalize_observations(trailing, groundings)
        distribution = lookup_observation_distribution(
            tables, current, state, specs.get(current[0])
        )
        observation_probability = dict(distribution).get(observed, 0.0)
        observation_supported = observation_probability >= minimum_observation_probability and observation_probability > 0
        if not observation_supported:
            unsupported += 1
        eligible = observation_supported and (prefix_supported or not require_supported_prefix)
        if require_supported_prefix and not observation_supported:
            prefix_supported = False

        # Only PPDDL-supported observation transitions contribute to action
        # metrics.  This keeps unsupported domain outcomes from contaminating
        # the TADR-conditioned comparison.

        context = active_context(segments, index, window, overwrite, groundings)
        raw = predictor_distribution(
            current_key, context, dfg, action_obs, global_probs, allow_global_fallback
        )
        next_state = set(state)
        merge_observation_state(next_state, trailing, groundings, overwrite)
        next_state.add((f"done_{current[0]}", ()))
        legal = legal_actions(specs, vocabulary, next_state)
        # TADR-constrained behavior is the only mode of this evaluator:
        # predictions are restricted to grounded actions whose PPDDL schema is
        # applicable in the state after the current action's observations.
        scored_distribution = [item for item in raw if item[0] in legal]
        total = sum(probability for _name, probability in scored_distribution)
        if total > 0:
            scored_distribution = [(name, probability / total) for name, probability in scored_distribution]
        rank = next((position for position, (name, _probability) in enumerate(scored_distribution, 1) if name == target_key), None)
        probability = max(dict(scored_distribution).get(target_key, epsilon), epsilon)
        gold_legal = target_key in legal
        top1_hit = rank == 1
        top3_hit = rank is not None and rank <= 3
        if eligible:
            # TADR is the proportion of eligible transitions whose observed
            # gold next action is not PPDDL-applicable.  It is reported even
            # when the gold action is illegal and therefore cannot rank in the
            # legality-masked distribution.
            supported += 1
            top1 += int(top1_hit)
            top3 += int(top3_hit)
            nll += -math.log(probability)
            tadr_count += int(not gold_legal)
        rows.append(StepMetrics(
            case_id, step_index, current_key, target_key, observation_probability,
            observation_supported, len(legal), gold_legal, probability, rank,
            top1_hit, top3_hit, eligible,
        ))
        state = next_state

    steps = max(0, len(segments) - 1)
    metrics = CaseMetrics(
        case_id, steps, supported, unsupported,
        top1 / supported if supported else 0.0,
        top3 / supported if supported else 0.0,
        nll / supported if supported else 0.0,
        tadr_count / supported if supported else 0.0,
        supported / steps if steps else 0.0,
    )
    return metrics, rows


def write_case_csv(metrics: list[CaseMetrics], path: Path) -> None:
    # Case rows are macro-level summaries; the final console averages are also
    # macro-averages over cases, matching the repository's significance tests.
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(CaseMetrics.__dataclass_fields__)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in metrics:
            writer.writerow({field: getattr(item, field) for field in fields})


def write_step_csv(metrics: list[StepMetrics], path: Path) -> None:
    # Step rows retain the legality and observation-support diagnostics needed
    # to inspect individual TADR failures.
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(StepMetrics.__dataclass_fields__)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in metrics:
            writer.writerow({field: getattr(item, field) for field in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PPDDL observation support and TADR-conditioned actions."
    )
    parser.add_argument("--train-sequences", type=Path, required=True)
    parser.add_argument("--test-sequences", type=Path, required=True)
    parser.add_argument("--ppddl-domain", type=Path, required=True)
    parser.add_argument("--classification", type=Path, required=True)
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--predicate-key", default="merged")
    parser.add_argument("--obs-window", type=int, default=3)
    parser.add_argument("--overwrite-predicates", default="")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=1e-9)
    parser.add_argument("--min-observation-probability", type=float, default=0.01)
    parser.add_argument("--require-supported-prefix", action="store_true")
    parser.add_argument("--allow-global-fallback", action="store_true")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--per-step-csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    # Load the training vocabulary/model first, then parse the PPDDL domain used
    # to support observations and determine legal grounded next actions.
    args = parse_args()
    classification = load_object(args.classification)
    if not isinstance(classification, dict):
        raise ValueError("Classification must be a JSON object")
    action_names = set(classification.get("action", []))
    observation_names = set(classification.get("observation", []))
    groundings = load_groundings(args.templates)
    overwrite = parse_overwrite_predicates(args.overwrite_predicates)
    window = None if args.obs_window < 0 else args.obs_window

    train = load_sequences(args.train_sequences, args.predicate_key)
    test = load_sequences(args.test_sequences, args.predicate_key)
    dfg, action_obs, global_probs, vocabulary = train_predictor(
        train, action_names, observation_names, groundings, window, overwrite, args.alpha
    )

    domain_tree = runtime.load_ppddl_domain(args.ppddl_domain)
    parsed_actions = runtime.find_action_specs(domain_tree)
    specs = {action.name: action for action in parsed_actions}
    tables = runtime.build_transition_tables(parsed_actions, mode="observation")

    case_metrics: list[CaseMetrics] = []
    step_metrics: list[StepMetrics] = []
    for case_id, sequence in test.items():
        case, steps = score_case(
            case_id, sequence, action_names, observation_names, groundings,
            dfg, action_obs, global_probs, vocabulary, tables, specs, window, overwrite,
            args.epsilon, args.min_observation_probability,
            args.require_supported_prefix, args.allow_global_fallback,
        )
        case_metrics.append(case)
        step_metrics.extend(steps)

    write_case_csv(case_metrics, args.output_csv)
    if args.per_step_csv is not None:
        write_step_csv(step_metrics, args.per_step_csv)

    mean = lambda name: sum(float(getattr(item, name)) for item in case_metrics) / len(case_metrics) if case_metrics else 0.0
    total_steps = sum(item.steps for item in case_metrics)
    supported_steps = sum(item.supported_steps for item in case_metrics)
    print(f"Cases: {len(case_metrics)}")
    print(f"Steps: {total_steps}")
    print(f"PPDDL-supported steps: {supported_steps}")
    print(f"Observation coverage: {supported_steps / total_steps if total_steps else 0.0:.6f}")
    print(f"Top-1 accuracy: {mean('top_1_acc'):.6f}")
    print(f"Top-3 accuracy: {mean('top_3_acc'):.6f}")
    print(f"Average NLL: {mean('avg_neg_log_prob'):.6f}")
    print(f"TADR: {mean('tadr'):.6f}")
    print(f"Wrote metrics: {args.output_csv}")
    if args.per_step_csv is not None:
        print(f"Wrote step metrics: {args.per_step_csv}")


if __name__ == "__main__":
    main()
