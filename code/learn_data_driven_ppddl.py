"""Learn complete data-driven PPDDL domains fold by fold.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from pm4py.algo.discovery.dfg import algorithm
from pm4py.objects.log.obj import Event, EventLog, Trace

# Default inputs mirror the paths used by the repository's existing experiment
# scripts.  All of these can be overridden from the command line.
DEFAULT_SEQUENCES = Path(
    "outputs/cleaned_completed_groundings/aligned_sequences.json"
)
DEFAULT_FOLDS = Path("folds.json")
DEFAULT_OUTPUT_ROOT = Path("outputs/cv/data_driven_ppddl_complete")
DEFAULT_CLASSIFICATION = Path(
    "predicate_templates/appendectomy/template_classification.json"
)
DEFAULT_TEMPLATES = Path(
    "predicate_templates/appendectomy/template_groundings_dict.json"
)



def load_classification(path: Path) -> dict:
    """Load the JSON action and observation predicate classification."""
    value = load_json(path)
    if not isinstance(value, dict):
        raise ValueError(f"Expected classification object in {path}")
    return value


def load_template_groundings(path: Path) -> dict[str, dict[str, list[str]]]:
    """Load the observation-to-feature grounding dictionary."""
    value = load_json(path)
    if not isinstance(value, dict):
        raise ValueError(f"Expected grounding dictionary in {path}")
    return value


def sanitize_symbol(value: str) -> str:
    clean = "".join(char if char.isalnum() or char == "_" else "_" for char in value)
    if not clean:
        return "v"
    return clean.lower() if clean[0].isalpha() else f"v_{clean}"


def parse_grounded_predicate(raw: str) -> tuple[str, tuple[str, ...]]:
    """Parse a grounded predicate and remove its patient identifier."""
    if "(" not in raw:
        return raw.strip(), ()
    name, arguments = raw.split("(", 1)
    values = [item.strip() for item in arguments.rstrip(")").split(",")]
    # The first sequence argument is the patient/case ID and is not modeled.
    return name.strip(), tuple(sanitize_symbol(item) for item in values[1:] if item)


def load_merged_sequences(path: Path) -> list[list[tuple[str, tuple[str, ...]]]]:
    """Load merged sequences from an aligned-sequence JSON file."""
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected aligned sequence object in {path}")
    return [
        [parse_grounded_predicate(str(item)) for item in record.get("merged", [])]
        for record in data.values()
        if isinstance(record, dict)
    ]


def parse_overwrite_predicates(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}



def build_outgoing_counts(action_only_graph: dict) -> dict[str, dict[str, int]]:
    """Convert serialized DFG edges into outgoing transition counts."""
    counts: dict[str, dict[str, int]] = {}
    for edge in action_only_graph.get("edges", []):
        source, target = edge.get("from"), edge.get("to")
        if source is None or target is None:
            continue
        counts.setdefault(source, {})[target] = counts.setdefault(source, {}).get(target, 0) + int(edge.get("count", 0))
    return counts



def build_incoming_actions(action_only_graph: dict) -> dict[str, set[str]]:
    """Build predecessor-action sets for the graph nodes."""
    incoming: dict[str, set[str]] = {}
    for edge in action_only_graph.get("edges", []):
        source, target = edge.get("from"), edge.get("to")
        if source is not None and target is not None:
            incoming.setdefault(target, set()).add(source)
    return incoming


def find_sinks(nodes: list[str], counts: dict[str, dict[str, int]]) -> list[str]:
    """Find action nodes without outgoing transitions."""
    return sorted(node for node in nodes if not counts.get(node))


def filter_and_renormalize(items: list[tuple[object, float]], minimum: float) -> list[tuple[object, float]]:
    kept = [(item, probability) for item, probability in items if probability >= minimum]
    if not kept:
        return items
    total = sum(probability for _item, probability in kept)
    return [(item, probability / total) for item, probability in kept] if total else items


def observation_fact_to_atoms(
    fact: tuple[str, tuple[str, ...]],
    groundings: dict[str, dict[str, list[str]]],
) -> list[tuple[str, tuple[str, ...]]]:
    """Flatten one grounded observation into PPDDL feature atoms."""
    name, values = fact
    argument_names = [key for key in groundings.get(name, {}) if key != "patient_id"]
    if not argument_names:
        return [(name, ())]
    return [(argument, (value,)) for argument, value in zip(argument_names, values)]



def validate_action_only_graph(action_only_graph: dict, action_set: set[str]) -> None:
    invalid = sorted(set(action_only_graph.get("nodes", [])) - action_set)
    if invalid:
        raise ValueError("Action-only graph contains non-action nodes: " + ", ".join(invalid[:10]))


def split_sequence_into_action_segments(sequence, action_set, observation_set):
    """Group each action with the observation predicates that follow it."""
    segments = []
    index = 0
    while index < len(sequence):
        action = sequence[index]
        if action[0] not in action_set:
            index += 1
            continue
        observations = []
        index += 1
        while index < len(sequence) and sequence[index][0] not in action_set:
            if sequence[index][0] in observation_set:
                observations.append(sequence[index])
            index += 1
        segments.append((action, observations))
    return segments


def merge_context_observations(chunks, overwrite, groundings):
    active = set()
    latest: dict[str, tuple[str, tuple[str, ...]]] = {}
    for chunk in chunks:
        for observation in chunk:
            for atom in observation_fact_to_atoms(observation, groundings):
                name = atom[0]
                if name in overwrite:
                    if name in latest:
                        active.discard(latest[name])
                    latest[name] = atom
                active.add(atom)
    return active


def collect_action_observation_sets(merged, classification, obs_window, overwrite_predicates, groundings):
    """Collect observed outcome sets for each action schema."""
    actions = set(classification.get("action", []))
    observations = set(classification.get("observation", []))
    result: dict[str, list[frozenset[str]]] = {}
    for sequence in merged:
        segments = split_sequence_into_action_segments(sequence, actions, observations)
        for index, (action, _trailing) in enumerate(segments):
            start = 0 if obs_window is None else max(0, index - obs_window)
            context = merge_context_observations(
                [chunk for _action, chunk in segments[start:index]],
                overwrite_predicates,
                groundings,
            )
            result.setdefault(action[0], []).append(frozenset(name for name, _args in context))
    return result


def greedy_set_cover_clauses(occurrences, coverage_target=None, max_clauses=None):
    if coverage_target is not None and max_clauses is not None:
        raise ValueError("Specify only one observation clause limit")
    if not occurrences:
        return [], 0.0
    target = 1.0 if coverage_target is None else coverage_target
    candidates = sorted({item for item in occurrences if item})
    covered: set[int] = set()
    selected = []
    while candidates:
        choices = []
        for candidate in candidates:
            cover = {index for index, observed in enumerate(occurrences) if index not in covered and candidate.issubset(observed)}
            if cover:
                choices.append((len(cover), -len(candidate), tuple(sorted(candidate)), candidate, cover))
        if not choices:
            break
        _count, _shortness, _order, best, cover = max(choices)
        selected.append(best)
        covered.update(cover)
        if len(covered) / len(occurrences) >= target:
            break
        if max_clauses is not None and len(selected) >= max_clauses:
            break
        candidates.remove(best)
    return selected, len(covered) / len(occurrences)


def build_generative_counts(merged, action_set, observation_set, groundings):
    """Count action transitions and observation outcomes for PPDDL effects."""
    counts = {}
    for sequence in merged:
        for action, trailing in split_sequence_into_action_segments(sequence, action_set, observation_set):
            outcome = frozenset(atom for item in trailing for atom in observation_fact_to_atoms(item, groundings))
            counts.setdefault(action, {})[outcome] = counts.setdefault(action, {}).get(outcome, 0) + 1
    return counts


def build_unconditioned_generative_counts(merged, action_set, observation_set, groundings):
    counts = {}
    for sequence in merged:
        for action, trailing in split_sequence_into_action_segments(sequence, action_set, observation_set):
            outcome = frozenset(atom for item in trailing for atom in observation_fact_to_atoms(item, groundings))
            counts.setdefault(action[0], {})[outcome] = counts.setdefault(action[0], {}).get(outcome, 0) + 1
    return counts


def _smooth_counts(counts, alpha):
    probabilities = {}
    for key, outcomes in counts.items():
        if not outcomes:
            probabilities[key] = []
            continue
        total = sum(outcomes.values())
        denominator = total + alpha * len(outcomes)
        ordered = sorted(outcomes.items(), key=lambda item: (-item[1], tuple(sorted(item[0]))))
        probabilities[key] = [(outcome, (count + alpha) / denominator) for outcome, count in ordered]
    return probabilities


def compute_generative_probabilities(counts, alpha):
    return _smooth_counts(counts, alpha)


def compute_unconditioned_generative_probabilities(counts, alpha):
    return _smooth_counts(counts, alpha)


def _pddl_symbol(value):
    return value if value.startswith("?") else sanitize_symbol(value)


def _grounded_predicate(name, arguments):
    return f"({name})" if not arguments else f"({name} {' '.join(arguments)})"


def _extra_constants(conditioned, unconditioned):
    values = set()
    for (_name, arguments), outcomes in conditioned.items():
        values.update(arguments)
        for outcome, _probability in outcomes:
            for _obs, obs_args in outcome:
                values.update(obs_args)
    for outcomes in unconditioned.values():
        for outcome, _probability in outcomes:
            for _obs, obs_args in outcome:
                values.update(obs_args)
    return values


def _format_probability(value):
    return f"{value:.6f}".rstrip("0").rstrip(".")


def build_domain_text(
    nodes,
    sinks,
    groundings,
    observation_clauses,
    prior_actions,
    generative_conditioned,
    generative_unconditioned,
    domain_name="laparoscopic_appendectomy",
):
    """Serialize the complete local model into generative PPDDL."""
    lines = [f"(define (domain {domain_name})", "  (:requirements :strips :typing :probabilistic-effects :conditional-effects :equality :disjunctive-preconditions :negative-preconditions)"]
    constants = {sanitize_symbol(value) for slots in groundings.values() for values in slots.values() for value in values}
    constants.update(_extra_constants(generative_conditioned, generative_unconditioned))
    if constants:
        lines.append("  (:constants")
        values = sorted(constants)
        for index in range(0, len(values), 8):
            lines.append("    " + " ".join(values[index:index + 8]) + " - object")
        lines.append("  )")

    # Infer observation predicate arities from precondition names and effect
    # atoms.  One-argument atoms receive a fresh action parameter.
    arities = {}
    for clauses in observation_clauses.values():
        for clause in clauses:
            for name in clause:
                arities.setdefault(name, 1)
    for outcomes in list(generative_conditioned.values()) + list(generative_unconditioned.values()):
        for outcome, _probability in outcomes:
            for name, arguments in outcome:
                arities[name] = 1 if arguments else 0
    lines.append("  (:predicates")
    lines.append("    (finished)")
    for name in sorted(arities):
        lines.append(f"    ({name} ?obs_{name})" if arities[name] else f"    ({name})")
    for predecessors in prior_actions.values():
        for name in sorted(predecessors):
            lines.append(f"    (done_{name})")
    lines.append("  )")

    for node in sorted(nodes):
        action_arguments = list(groundings.get(node, {}))
        action_arguments = [name for name in action_arguments if name != "patient_id"]
        clauses = observation_clauses.get(node, [])
        observation_names = sorted({name for clause in clauses for name in clause})
        observation_parameters = []
        observation_parameter_map = {}
        used = set(action_arguments)
        for name in observation_names:
            parameter = f"obs_{name}"
            if parameter in used:
                parameter += "_value"
            used.add(parameter)
            observation_parameters.append(parameter)
            observation_parameter_map[name] = parameter
        parameters = action_arguments + observation_parameters
        lines.extend([f"  (:action {node}", f"    :parameters ({' '.join('?' + name for name in parameters)})"])

        def observation_expression(name):
            if arities.get(name, 0):
                return f"({name} ?{observation_parameter_map.get(name, 'obs_' + name)})"
            return f"({name})"

        preconditions = []
        if len(clauses) == 1:
            preconditions.extend(observation_expression(name) for name in sorted(clauses[0]))
        elif clauses:
            groups = ["(and " + " ".join(observation_expression(name) for name in sorted(clause)) + ")" for clause in clauses if clause]
            if groups:
                preconditions.append("(or " + " ".join(groups) + ")")
        predecessors = sorted(prior_actions.get(node, set()))
        if predecessors:
            preconditions.append("(or " + " ".join(f"(done_{name})" for name in predecessors) + ")")
        if preconditions:
            lines.append("    :precondition (and " + " ".join(preconditions) + ")")

        lines.append("    :effect")
        grounded_keys = [key for key in generative_conditioned if key[0] == node]
        fallback = generative_unconditioned.get(node, [])

        def emit(outcomes, indent):
            lines.append(f"{indent}(probabilistic)")
            # Replace the opening line after collecting outcomes so each
            # probability appears inside the probabilistic form.
            lines.pop()
            lines.append(f"{indent}(probabilistic")
            for outcome, probability in outcomes:
                effects = [f"(done_{node})"] + [_grounded_predicate(name, args) for name, args in sorted(outcome)]
                if node in sinks:
                    effects.append("(finished)")
                lines.append(f"{indent}  {_format_probability(probability)} (and {' '.join(effects)})")
            lines.append(f"{indent})")

        if grounded_keys:
            lines.append("      (and")
            conditions = []
            for key in sorted(grounded_keys):
                arguments = key[1]
                if len(arguments) != len(action_arguments):
                    continue
                tests = [f"(= ?{name} {value})" for name, value in zip(action_arguments, arguments)]
                condition = tests[0] if len(tests) == 1 else "(and " + " ".join(tests) + ")"
                lines.append(f"        (when {condition}")
                emit(generative_conditioned[key], "          ")
                lines.append("        )")
                conditions.append(condition)
            lines.append("        (when (not (or " + " ".join(conditions) + "))")
            emit(fallback or [(frozenset(), 1.0)], "          ")
            lines.extend(["        )", "      )"])
        elif fallback:
            emit(fallback, "      ")
        else:
            effects = [f"(done_{node})"] + (["(finished)"] if node in sinks else [])
            lines.append("      (and " + " ".join(effects) + ")")
        lines.append("  )")
    lines.append(")")
    return "\n".join(lines)


# A compact parser is sufficient for validating action presence in the domain
# just emitted.  It understands balanced parentheses and the action symbol.
def find_emitted_action_names(text: str) -> set[str]:
    return {match.group(1) for match in re.finditer(r"\(\s*:action\s+([^\s()]+)", text)}


def load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_aligned_sequences(path: Path, predicate_key: str) -> dict[str, dict]:
    """Load aligned cases and retain records with a usable sequence."""
    # The aligned file is keyed by case ID.  We preserve the entire case
    # record because the later PPDDL stage needs the original ``merged`` list,
    # not only the sequence used for fold filtering.
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object keyed by case ID: {path}")

    result: dict[str, dict] = {}
    for case_id, record in data.items():
        if not isinstance(record, dict):
            continue
        sequence = record.get(predicate_key)
        if not isinstance(sequence, list):
            continue
        result[str(case_id)] = record
    return result


def load_folds(path: Path) -> list[tuple[list[str], list[str]]]:
    """Read both rich and simple folds.json formats."""
    # folds.json may contain either case-ID strings or records containing a
    # ``case_id`` field.  Normalize both formats into the same representation.
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a fold object: {path}")

    def ids(entries: object) -> list[str]:
        if not isinstance(entries, list):
            raise ValueError("Fold train/test entries must be lists")
        if entries and isinstance(entries[0], dict):
            return [str(entry["case_id"]) for entry in entries]
        return [str(entry) for entry in entries]

    folds: list[tuple[list[str], list[str]]] = []
    for key in sorted(data, key=lambda value: int(value)):
        fold = data[key]
        if not isinstance(fold, dict):
            raise ValueError(f"Invalid fold {key}")
        folds.append((ids(fold.get("train", [])), ids(fold.get("test", []))))
    return folds


def subset_cases(
    data: dict[str, dict],
    case_ids: Iterable[str],
    predicate_key: str,
    min_sequence_length: int,
) -> dict[str, dict]:
    """Select available cases and apply the same length policy to each fold."""
    # Filtering is performed separately for every fold so that short cases do
    # not accidentally leak into either the training or test split.
    selected: dict[str, dict] = {}
    missing: list[str] = []
    for case_id in case_ids:
        record = data.get(case_id)
        if record is None:
            missing.append(case_id)
            continue
        sequence = record.get(predicate_key, [])
        if len(sequence) >= min_sequence_length:
            selected[case_id] = record
    if missing:
        print(f"  skipped {len(missing)} fold case IDs absent from sequence data")
    return selected


def predicate_base(predicate: str) -> str:
    return predicate.split("(", 1)[0].strip()


def action_sequences(
    cases: dict[str, dict],
    predicate_key: str,
    action_names: set[str],
) -> dict[str, list[str]]:
    """Keep only base action names for the action-only graph."""
    # Grounded arguments are intentionally removed here.  The action workflow graph represents
    # workflow-level action transitions; argument-specific observation models
    # are learned later from the original grounded sequences.
    result: dict[str, list[str]] = {}
    for case_id, record in cases.items():
        sequence = record.get(predicate_key, [])
        result[case_id] = [
            predicate_base(str(item))
            for item in sequence
            if predicate_base(str(item)) in action_names
        ]
    return result



def build_action_only_graph(
    sequences: dict[str, list[str]],
    min_edge_count: int,
    min_edge_fraction: float,
) -> dict:
    """Build the action-only JSON graph consumed by the local compiler."""
    # PM4Py provides the directly-follows discovery implementation.  Only
    # action names enter this log; observations are retained separately in the
    # original grounded sequences for PPDDL preconditions and effects.
    log = EventLog()
    for case_id, sequence in sequences.items():
        trace = Trace()
        trace.attributes["concept:name"] = case_id
        for action in sequence:
            trace.append(Event({"concept:name": action}))
        log.append(trace)
    raw = algorithm.apply(log)

    # The edge-fraction threshold is based on the number of traces containing
    # an edge, rather than the number of adjacent occurrences. 
    # This prevents long traces dominating the retained graph.
    trace_edge_counts: dict[tuple[str, str], int] = defaultdict(int)
    for sequence in sequences.values():
        for edge in set(zip(sequence, sequence[1:])):
            trace_edge_counts[edge] += 1

    # Retain only sufficiently common edges.  Nodes that survive only through
    # filtered edges will be restored later by the augmentation stage when
    # they are present in the classification file.
    filtered: dict[tuple[str, str], int] = {}
    for edge, count in raw.items():
        if count < min_edge_count:
            continue
        if min_edge_fraction > 0:
            fraction = trace_edge_counts[edge] / max(len(sequences), 1)
            if fraction < min_edge_fraction:
                continue
        filtered[edge] = int(count)

    edges = [
        {"from": source, "to": target, "count": count}
        for (source, target), count in filtered.items()
    ]
    edges.sort(key=lambda edge: (-edge["count"], edge["from"], edge["to"]))
    nodes = sorted({name for edge in edges for name in (edge["from"], edge["to"])})
    return {
        "nodes": nodes,
        "edges": edges,
        "use_base_predicates": True,
        "min_edge_count": min_edge_count,
        "min_edge_fraction": min_edge_fraction,
    }


def balanced_block(text: str, start: int) -> tuple[int, int]:
    """Return the span of the parenthesized form beginning at ``start``."""
    if start >= len(text) or text[start] != "(":
        raise ValueError("Expected an opening parenthesis")
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return start, index + 1
    raise ValueError("Unbalanced PPDDL parentheses")


def section(text: str, name: str) -> tuple[int, int]:
    match = re.search(r"\(\s*:" + re.escape(name) + r"\b", text)
    if match is None:
        return -1, -1
    return balanced_block(text, text.find("(", match.start()))


def top_level_forms(block: str) -> list[str]:
    """Extract direct child forms from a PPDDL section."""
    first = block.find("(")
    last = block.rfind(")")
    if first < 0 or last <= first:
        return []
    body = block[first + 1:last]
    forms: list[str] = []
    index = 0
    while index < len(body):
        if body[index] != "(":
            index += 1
            continue
        start, end = balanced_block(body, index)
        forms.append(body[start:end].strip())
        index = end
    return forms


def form_name(form: str) -> str:
    match = re.match(r"\(\s*([^\s()]+)", form)
    if match is None:
        raise ValueError(f"Invalid PPDDL form: {form[:80]}")
    return match.group(1)


def action_blocks(text: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    for match in re.finditer(r"\(\s*:action\s+([^\s()]+)", text):
        start = text.find("(", match.start())
        begin, end = balanced_block(text, start)
        blocks[match.group(1)] = text[begin:end].strip()
    return blocks


def merge_fragment(domain: str, fragment: str) -> str:
    """Merge new constants, predicates, and action blocks safely."""
    # Constants are merged by symbol.  The compiler uses object-typed
    # constants, so preserving the existing declaration style is sufficient.
    d_start, d_end = section(domain, "constants")
    f_start, f_end = section(fragment, "constants")
    if f_start >= 0:
        if d_start < 0:
            raise ValueError("Cannot augment a domain without :constants")
        existing = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_-]*\b", domain[d_start:d_end]))
        additions = [
            token
            for token in re.findall(r"\b[A-Za-z][A-Za-z0-9_-]*\b", fragment[f_start:f_end])
            if token != "object" and token not in existing
        ]
        additions = sorted(set(additions))
        if additions:
            insertion = "\n" + "\n".join(f"    {item} - object" for item in additions) + "\n  "
            close = d_end - 1
            domain = domain[:close] + insertion + domain[close:]

    # Predicate declarations are compared by name and arity.  A conflicting
    # arity is unsafe to merge, so fail instead of emitting ambiguous PPDDL.
    d_start, d_end = section(domain, "predicates")
    f_start, f_end = section(fragment, "predicates")
    if f_start >= 0:
        if d_start < 0:
            raise ValueError("Cannot augment a domain without :predicates")
        existing_forms = {form_name(form): form for form in top_level_forms(domain[d_start:d_end])}
        additions: list[str] = []
        for form in top_level_forms(fragment[f_start:f_end]):
            name = form_name(form)
            if name not in existing_forms:
                additions.append(form)
            elif existing_forms[name].count("?") != form.count("?"):
                raise ValueError(f"Predicate arity conflict for {name}")
        if additions:
            insertion = "\n" + "\n".join(f"    {form}" for form in additions) + "\n  "
            close = d_end - 1
            domain = domain[:close] + insertion + domain[close:]

    # Action blocks are appended only after declarations have been merged.
    # Existing action text is deliberately never replaced: the augmentation
    # stage is additive and must not silently change learned schemas.
    existing_actions = action_blocks(domain)
    additions = action_blocks(fragment)
    duplicate = sorted(set(existing_actions) & set(additions))
    if duplicate:
        raise ValueError("Refusing to replace existing actions: " + ", ".join(duplicate))
    if additions:
        close = domain.rstrip().rfind(")")
        rendered = "\n\n".join(additions[name] for name in sorted(additions))
        domain = domain.rstrip()[:close] + "\n" + rendered + "\n)\n"
    return domain


def learn_missing_fragment(
    train_path: Path,
    existing_action_names: set[str],
    classification: dict,
    groundings: dict,
    args: argparse.Namespace,
) -> tuple[str, list[str], dict[str, int]]:
    """Build a PPDDL fragment for every classified action not in the domain."""
    # The action workflow graph supplies the initial action inventory, 
    # while the classification file is the complete inventory used to discover what must be added.
    sequences = load_merged_sequences(train_path)
    action_set = set(classification.get("action", []))
    observation_set = set(classification.get("observation", []))
    missing = sorted(action_set - existing_action_names)
    occurrence_counts = {name: 0 for name in missing}
    for sequence in sequences:
        for name, _arguments in sequence:
            if name in occurrence_counts:
                occurrence_counts[name] += 1

    # Use the unfiltered training sequences for added-action predecessors.  An
    # action can disappear from the action workflow graph because an edge was pruned, while its
    # raw ordering evidence remains useful here.
    incoming: dict[str, set[str]] = defaultdict(set)
    outgoing: dict[str, set[str]] = defaultdict(set)
    present: set[str] = set()
    for sequence in sequences:
        actions = [fact for fact in sequence if fact[0] in action_set]
        present.update(name for name, _ in actions)
        for previous, current in zip(actions, actions[1:]):
            incoming[current[0]].add(previous[0])
            outgoing[previous[0]].add(current[0])
    sinks = {name for name in present if not outgoing.get(name)}

    # Mine observation-based preconditions from the raw training sequences,
    # rather than from the filtered action workflow graph.  This allows an action whose
    # edge was pruned to retain its observed context.
    obs_sets = collect_action_observation_sets(
        sequences,
        classification,
        obs_window=None if args.obs_window < 0 else args.obs_window,
        overwrite_predicates=parse_overwrite_predicates(args.overwrite_predicates),
        groundings=groundings,
    )
    clauses: dict[str, list[frozenset[str]]] = {}
    for name in missing:
        selected, _coverage = greedy_set_cover_clauses(
            obs_sets.get(name, []),
            coverage_target=args.obs_coverage,
            max_clauses=args.obs_max_clauses,
        )
        clauses[name] = selected

    # Learn both grounded conditional outcomes and action-level fallback
    # outcomes.  An action unseen in training will have no empirical entries
    # and therefore receives only the compiler's minimal fallback behavior.
    conditioned_counts = build_generative_counts(
        sequences, action_set, observation_set, groundings
    )
    unconditioned_counts = build_unconditioned_generative_counts(
        sequences, action_set, observation_set, groundings
    )
    conditioned = compute_generative_probabilities(conditioned_counts, args.alpha)
    unconditioned = compute_unconditioned_generative_probabilities(
        unconditioned_counts, args.alpha
    )
    conditioned = {
        key: filter_and_renormalize(value, args.min_prob)
        for key, value in conditioned.items()
        if key[0] in missing
    }
    unconditioned = {
        key: filter_and_renormalize(value, args.min_prob)
        for key, value in unconditioned.items()
        if key in missing
    }

    fragment = build_domain_text(
        nodes=missing,
        sinks=sinks & set(missing),
        groundings=groundings,
        observation_clauses=clauses,
        prior_actions={name: incoming.get(name, set()) for name in missing},
        generative_conditioned=conditioned,
        generative_unconditioned=unconditioned,
        domain_name="missing_action_schemas",
    )
    return fragment, missing, occurrence_counts


def validate_domain(path: Path, expected_action_names: set[str]) -> None:
    """Parse the final domain and ensure every classified action is present."""
    # Checking the emitted text catches malformed merges and verifies the
    # central guarantee: every classified action has a schema in the final
    # domain.
    actual = find_emitted_action_names(path.read_text(encoding="utf-8"))
    missing = sorted(expected_action_names - actual)
    if missing:
        raise RuntimeError(f"{path} is missing action schemas: {missing}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Learn and augment complete data-driven PPDDL domains without LLMs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--sequences", type=Path, default=DEFAULT_SEQUENCES)
    parser.add_argument("--cv-json", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--classification", type=Path, default=DEFAULT_CLASSIFICATION)
    parser.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES)
    parser.add_argument("--predicate-key", default="merged")
    parser.add_argument("--min-sequence-length", type=int, default=5)
    parser.add_argument("--min-edge-count", type=int, default=0)
    parser.add_argument("--min-edge-fraction", type=float, default=0)
    parser.add_argument("--obs-window", type=int, default=3)
    parser.add_argument("--obs-coverage", type=float, default=0.8)
    parser.add_argument("--obs-max-clauses", type=int, default=None)
    parser.add_argument("--overwrite-predicates", default="")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--min-prob", type=float, default=0.01)
    parser.add_argument("--fold", type=int, default=None, help="Process only one fold")
    args = parser.parse_args()
    if args.obs_coverage is not None and args.obs_max_clauses is not None:
        raise ValueError("Use only one of --obs-coverage or --obs-max-clauses")
    if not 0 <= args.obs_coverage <= 1:
        raise ValueError("--obs-coverage must be between 0 and 1")
    return args


def main() -> None:
    """Learn each requested fold and write its complete PPDDL domain."""
    # ------------------------------------------------------------------
    # Load the shared data/model vocabulary once.  The fold loop below then
    # learns every statistic using training data from only that fold.
    # ------------------------------------------------------------------
    args = parse_args()
    if args.predicate_key != "merged":
        raise ValueError(
            "This pipeline currently requires --predicate-key merged because "
            "the PPDDL statistics loader consumes each fold's merged sequence."
        )
    sequences = load_aligned_sequences(args.sequences, args.predicate_key)
    folds = load_folds(args.cv_json)
    classification = load_classification(args.classification)
    groundings = load_template_groundings(args.templates)
    action_names = set(classification.get("action", []))
    if not action_names:
        raise ValueError("Classification file contains no action names")

    selected_folds = range(len(folds)) if args.fold is None else [args.fold]
    for fold_index in selected_folds:
        # --------------------------------------------------------------
        # 1. Materialize the fold-specific train/test files.  Keeping these
        # files makes the generated PPDDL artifacts reproducible and easy to
        # inspect independently of this script.
        # --------------------------------------------------------------
        if fold_index < 0 or fold_index >= len(folds):
            raise IndexError(f"Fold {fold_index} is outside 0..{len(folds) - 1}")
        train_ids, test_ids = folds[fold_index]
        train = subset_cases(sequences, train_ids, args.predicate_key, args.min_sequence_length)
        test = subset_cases(sequences, test_ids, args.predicate_key, args.min_sequence_length)
        if not train:
            raise ValueError(f"Fold {fold_index} has no usable training cases")

        fold_dir = args.output_root / f"fold_{fold_index}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_path = fold_dir / "train_sequences.json"
        test_path = fold_dir / "test_sequences.json"
        train_path.write_text(json.dumps(train, indent=2), encoding="utf-8")
        test_path.write_text(json.dumps(test, indent=2), encoding="utf-8")

        print(f"Fold {fold_index}: {len(train)} train / {len(test)} test cases")

        # --------------------------------------------------------------
        # 2. Learn the action-only workflow graph.  This captures control-flow evidence;
        # observations are intentionally handled in the next stage.
        # --------------------------------------------------------------
        action_only = action_sequences(train, args.predicate_key, action_names)
        action_only_graph = build_action_only_graph(
            action_only, args.min_edge_count, args.min_edge_fraction
        )
        action_only_graph_path = fold_dir / "action_only_workflow_graph.json"
        action_only_graph_path.write_text(json.dumps(action_only_graph, indent=2), encoding="utf-8")
        if not action_only_graph["nodes"]:
            print("  warning: Action workflow graph has no retained edges; all actions will be augmented")

        validate_action_only_graph(action_only_graph, action_names)

        # --------------------------------------------------------------
        # 3. Learn observation preconditions and probabilistic observation
        # outcomes, then compile the action-only graph plus those statistics into PPDDL.
        # --------------------------------------------------------------
        merged_sequences = load_merged_sequences(train_path)
        obs_window = None if args.obs_window < 0 else args.obs_window
        overwrite = parse_overwrite_predicates(args.overwrite_predicates)
        observation_sets = collect_action_observation_sets(
            merged_sequences,
            classification,
            obs_window=obs_window,
            overwrite_predicates=overwrite,
            groundings=groundings,
        )
        clauses: dict[str, list[frozenset[str]]] = {}
        for name, occurrences in observation_sets.items():
            selected, _ = greedy_set_cover_clauses(
                occurrences,
                coverage_target=args.obs_coverage,
                max_clauses=args.obs_max_clauses,
            )
            if selected:
                clauses[name] = selected

        conditioned_counts = build_generative_counts(
            merged_sequences, action_names, set(classification.get("observation", [])), groundings
        )
        unconditioned_counts = build_unconditioned_generative_counts(
            merged_sequences, action_names, set(classification.get("observation", [])), groundings
        )
        conditioned = compute_generative_probabilities(conditioned_counts, args.alpha)
        unconditioned = compute_unconditioned_generative_probabilities(
            unconditioned_counts, args.alpha
        )
        conditioned = {
            key: filter_and_renormalize(value, args.min_prob)
            for key, value in conditioned.items()
        }
        unconditioned = {
            key: filter_and_renormalize(value, args.min_prob)
            for key, value in unconditioned.items()
        }
        incoming = build_incoming_actions(action_only_graph)
        sinks = set(find_sinks(action_only_graph["nodes"], build_outgoing_counts(action_only_graph)))
        original_text = build_domain_text(
            action_only_graph["nodes"], sinks, groundings, clauses, incoming,
            conditioned, unconditioned,
        )
        # Preserve the unaugmented domain for comparison/debugging.
        original_path = fold_dir / "domain_original.ppddl"
        original_path.write_text(original_text, encoding="utf-8")

        # --------------------------------------------------------------
        # 4. Add classified actions omitted by the filtered action workflow graph.
        # --------------------------------------------------------------
        fragment, missing, counts = learn_missing_fragment(
            train_path, set(action_only_graph["nodes"]), classification, groundings, args
        )
        final_text = merge_fragment(original_text, fragment) if missing else original_text
        final_path = fold_dir / "domain.ppddl"
        final_path.write_text(final_text, encoding="utf-8")
        validate_domain(final_path, action_names)
        print(
            f"  workflow-graph actions: {len(action_only_graph['nodes'])}; "
            f"added schemas: {len(missing)}; total schemas: "
            f"{len(find_emitted_action_names(final_text))}"
        )
        if missing:
            print(f"  added actions: {', '.join(missing)}")


if __name__ == "__main__":
    main()
