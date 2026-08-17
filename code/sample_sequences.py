"""Sample predicate sequences from a learned action model plus learned PPDDL.

The action model proposes the next action.  PPDDL then filters that proposal
using action preconditions and samples the observation-set effect of the
selected action.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# Allow this script to be run directly from the repository root after it has
# been moved into generate_notes/.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ppddl_runtime as ppddl
import learn_action_predictor_generation as action_model
from ppddl_runtime import sanitize_symbol


PredicateAtom = tuple[str, tuple[str, ...]]
ObservationChunk = frozenset[PredicateAtom]
GroundedAction = tuple[str, tuple[str, ...]]


@dataclass
class ObservationDecoder:
    """Map flattened PPDDL observation atoms back to canonical predicates.

    The refined PPDDL domain intentionally represents an observation such as
    ``appendix_appearance(patient, edematous)`` as ``feature(edematous)``.
    That representation is useful for preconditions, but it must not leak
    into generated sequence output.  The decoder learns the inverse mapping
    from the canonical training sequences used to build the domain.
    """

    exact: dict[
        tuple[str, tuple[str, ...], frozenset[PredicateAtom]],
        Counter[tuple[str, ...]],
    ]
    parent_candidates: dict[frozenset[PredicateAtom], Counter[str]]
    predicate_atoms: dict[str, frozenset[PredicateAtom]]

    def decode(
        self,
        action: str | None,
        arguments: tuple[str, ...],
        observations: Iterable[PredicateAtom],
        *,
        only_new: Iterable[PredicateAtom] | None = None,
    ) -> list[str]:
        """Decode a full effect and optionally retain only newly added facts."""
        full_atoms = frozenset(observations)
        target_atoms = set(full_atoms if only_new is None else only_new)
        if not target_atoms:
            return []

        decoded: list[str] = []
        if action is not None:
            candidates = self.exact.get((action, arguments, full_atoms))
            if candidates is None:
                candidates = self.exact.get((action, (), full_atoms))
            if candidates:
                decoded = list(candidates.most_common(1)[0][0])

        if decoded:
            decoded = [
                predicate
                for predicate in decoded
                if self.predicate_atoms.get(predicate, frozenset()) & target_atoms
            ]
            return list(dict.fromkeys(decoded))

        # For unseen outcome sets, greedily recover the largest known parent
        # predicate first (e.g. contamination_type + extent ->
        # contamination_present), then decode any remaining singleton atoms.
        remaining = set(target_atoms)
        while remaining:
            candidates = [
                (len(atom_set), count, predicate, atom_set)
                for atom_set, predicates in self.parent_candidates.items()
                if atom_set <= remaining
                for predicate, count in predicates.items()
            ]
            if not candidates:
                break
            _size, _count, predicate, atom_set = max(
                candidates,
                key=lambda item: (item[0], item[1], item[2]),
            )
            decoded.append(predicate)
            remaining.difference_update(atom_set)

        # Preserve an explicit fallback for atoms never observed in the
        # canonical training sequences, instead of silently dropping facts.
        decoded.extend(
            format_predicate(name, args)
            for name, args in sorted(remaining)
        )
        return list(dict.fromkeys(decoded))


@dataclass(frozen=True)
class BeamNode:
    facts: frozenset[PredicateAtom]
    context_chunks: tuple[ObservationChunk, ...]
    done_actions: tuple[str, ...]
    current_action: str | None
    segments: tuple[dict[str, object], ...]
    score: float


def draw(distribution: list[tuple[object, float]], rng: random.Random) -> object:
    """Draw one item from a normalized weighted distribution."""
    if not distribution:
        raise ValueError("Cannot sample from an empty distribution")
    values, probabilities = zip(*distribution)
    return rng.choices(values, weights=probabilities, k=1)[0]


def normalize_distribution(
    counts: Counter[object],
) -> list[tuple[object, float]]:
    total = sum(counts.values())
    if total <= 0:
        return []
    return sorted(
        [(item, count / total) for item, count in counts.items()],
        key=lambda item: (-item[1], str(item[0])),
    )


def normalize_weighted_distribution(
    items: dict[object, float],
) -> list[tuple[object, float]]:
    total = sum(items.values())
    if total <= 0:
        return []
    return sorted(
        [(item, weight / total) for item, weight in items.items()],
        key=lambda item: (-item[1], str(item[0])),
    )


def format_predicate(name: str, args: tuple[str, ...]) -> str:
    return f"{name}({', '.join(args)})" if args else f"{name}()"


def parse_initial_predicate(raw: str) -> tuple[str, tuple[str, ...]]:
    name, args = ppddl.parse_grounded_predicate(raw.strip())
    return sanitize_symbol(name), tuple(sanitize_symbol(arg) for arg in args)


def load_initial_state(path: Path | None) -> set[tuple[str, tuple[str, ...]]]:
    """Load an optional explicit initial observation state."""
    if path is None:
        return set()
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("Initial-state JSON must be a list of predicates")
    return {parse_initial_predicate(str(item)) for item in data}


def build_empirical_initial_state_distribution(
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    action_names: set[str],
    observation_names: set[str],
    groundings: dict[str, dict[str, list[str]]],
) -> list[tuple[frozenset[tuple[str, tuple[str, ...]]], float]]:
    """Build a distribution over case-level initial observation profiles.

    Only observations before the first action are used.  Using the complete
    sequence here would leak later observations into the initial state and
    would make every fact appear to be known before the procedure starts.
    Profiles are sampled as whole sets rather than predicate-by-predicate so
    correlations between initial observations are retained.
    """
    profiles: Counter[frozenset[tuple[str, tuple[str, ...]]]] = Counter()
    for sequence in sequences.values():
        profile: set[tuple[str, tuple[str, ...]]] = set()
        for name, args in sequence:
            if name in action_names:
                break
            if name in observation_names:
                profile.update(
                    action_model.observation_fact_to_atoms(
                        (name, args), groundings
                    )
                )
        # Keep empty profiles too.  Their frequency is meaningful: it is the
        # empirical probability that the source sequence begins without an
        # explicitly recorded observation.
        profiles[frozenset(profile)] += 1

    return normalize_distribution(profiles)


def sample_empirical_initial_state(
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    action_names: set[str],
    observation_names: set[str],
    groundings: dict[str, dict[str, list[str]]],
    rng: random.Random,
) -> set[tuple[str, tuple[str, ...]]]:
    """Sample one coherent initial observation profile from training cases."""
    distribution = build_empirical_initial_state_distribution(
        sequences,
        action_names,
        observation_names,
        groundings,
    )
    if not distribution:
        return set()
    profile = draw(distribution, rng)
    if not isinstance(profile, frozenset):
        raise TypeError("Initial-state distribution returned a non-set profile")
    return set(profile)


def normalize_action_arguments(
    action_name: str,
    raw_args: tuple[str, ...],
    groundings: dict[str, dict[str, list[str]]],
) -> tuple[str, ...]:
    """Remove the patient ID and retain the action's declared arguments."""
    expected = len(groundings.get(action_name, {}))
    if expected == 0:
        return ()
    if len(raw_args) == expected:
        selected = raw_args
    elif len(raw_args) >= expected + 1:
        selected = raw_args[1 : expected + 1]
    else:
        selected = raw_args
    return tuple(sanitize_symbol(arg) for arg in selected)


def normalize_sequence_symbols(
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
) -> dict[str, list[tuple[str, tuple[str, ...]]]]:
    """Use the same symbol normalization as the PPDDL compiler."""
    return {
        case_id: [
            (
                sanitize_symbol(name),
                tuple(sanitize_symbol(arg) for arg in args),
            )
            for name, args in sequence
        ]
        for case_id, sequence in sequences.items()
    }


def canonical_observation_text(
    observation: PredicateAtom,
    groundings: dict[str, dict[str, list[str]]],
) -> str:
    """Format a canonical observation without its case identifier."""
    name, args = observation
    if args and name in groundings:
        args = args[1:]
    return format_predicate(name, args)


def build_observation_decoder(
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    action_names: set[str],
    observation_names: set[str],
    groundings: dict[str, dict[str, list[str]]],
) -> ObservationDecoder:
    """Learn the inverse of ``observation_fact_to_atoms`` from train data."""
    exact: dict[
        tuple[str, tuple[str, ...], frozenset[PredicateAtom]],
        Counter[tuple[str, ...]],
    ] = defaultdict(Counter)
    parent_candidates: dict[frozenset[PredicateAtom], Counter[str]] = defaultdict(
        Counter
    )
    predicate_atoms: dict[str, frozenset[PredicateAtom]] = {}

    for sequence in sequences.values():
        for observation in sequence:
            name, _args = observation
            if name not in observation_names:
                continue
            atoms = frozenset(
                action_model.observation_fact_to_atoms(observation, groundings)
            )
            if not atoms:
                continue
            text = canonical_observation_text(observation, groundings)
            parent_candidates[atoms][text] += 1
            predicate_atoms[text] = atoms

        segments = action_model.split_action_segments(
            sequence,
            action_names,
            observation_names,
        )
        for action_fact, trailing_observations, _index in segments:
            action_name, raw_arguments = action_fact
            action_arguments = normalize_action_arguments(
                action_name,
                raw_arguments,
                groundings,
            )
            flattened = frozenset(
                atom
                for observation in trailing_observations
                for atom in action_model.observation_fact_to_atoms(
                    observation,
                    groundings,
                )
            )
            if not flattened:
                continue
            canonical = tuple(
                canonical_observation_text(observation, groundings)
                for observation in trailing_observations
            )
            exact[(action_name, action_arguments, flattened)][canonical] += 1

    return ObservationDecoder(
        exact=dict(exact),
        parent_candidates=dict(parent_candidates),
        predicate_atoms=predicate_atoms,
    )


def build_argument_distributions(
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    action_names: set[str],
    groundings: dict[str, dict[str, list[str]]],
) -> dict[str, list[tuple[tuple[str, ...], float]]]:
    counts: dict[str, Counter[tuple[str, ...]]] = defaultdict(Counter)
    for sequence in sequences.values():
        for name, raw_args in sequence:
            if name in action_names:
                args = normalize_action_arguments(name, raw_args, groundings)
                counts[name][args] += 1
    return {
        name: normalize_distribution(counter)
        for name, counter in counts.items()
    }


def build_start_distribution(
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    action_names: set[str],
    alpha: float,
) -> list[tuple[str, float]]:
    counts: Counter[str] = Counter()
    for sequence in sequences.values():
        first_action = next(
            (name for name, _args in sequence if name in action_names),
            None,
        )
        if first_action is not None:
            counts[first_action] += 1
    if not counts:
        raise ValueError("Could not find any initial actions in training sequences")
    return action_model.smoothed_distribution(dict(counts), alpha)


def merge_observation_chunks(
    chunks: Iterable[frozenset[tuple[str, tuple[str, ...]]]],
    overwrite_predicates: set[str],
) -> set[tuple[str, tuple[str, ...]]]:
    """Merge generated observation chunks into the active state."""
    active: set[tuple[str, tuple[str, ...]]] = set()
    latest: dict[str, tuple[str, tuple[str, ...]]] = {}
    for chunk in chunks:
        for atom in chunk:
            name, _args = atom
            if name in overwrite_predicates:
                previous = latest.get(name)
                if previous is not None:
                    active.discard(previous)
                latest[name] = atom
            active.add(atom)
    return active


class ObservationContext:
    def __init__(
        self,
        window: int | None,
        overwrite_predicates: set[str],
    ) -> None:
        self.window = window
        self.overwrite_predicates = overwrite_predicates
        self.chunks: list[frozenset[tuple[str, tuple[str, ...]]]] = []

    def add(self, observations: frozenset[tuple[str, tuple[str, ...]]]) -> None:
        self.chunks.append(observations)
        if self.window is not None:
            self.chunks = self.chunks[-self.window :] if self.window else []

    def active(self) -> set[tuple[str, tuple[str, ...]]]:
        return merge_observation_chunks(self.chunks, self.overwrite_predicates)


class ObservationState:
    """Persistent observation state used by PPDDL condition evaluation.

    Observation effects are additive by default.  For predicates declared in
    ``overwrite_predicates``, a newly emitted value replaces all older values
    of that predicate.  Updates are grouped by predicate so an outcome that
    contains multiple values for one predicate is kept intact.
    """

    def __init__(
        self,
        initial_observations: Iterable[tuple[str, tuple[str, ...]]],
        overwrite_predicates: set[str],
    ) -> None:
        self.overwrite_predicates = overwrite_predicates
        self.facts: set[tuple[str, tuple[str, ...]]] = set()
        self.update(initial_observations)

    def update(
        self,
        observations: Iterable[tuple[str, tuple[str, ...]]],
    ) -> None:
        grouped: dict[str, set[tuple[str, tuple[str, ...]]]] = defaultdict(set)
        for observation in observations:
            grouped[observation[0]].add(observation)

        for name, atoms in grouped.items():
            if name in self.overwrite_predicates:
                self.facts = {
                    fact for fact in self.facts if fact[0] != name
                }
            self.facts.update(atoms)


def contains_positive_finished(node: object) -> bool:
    if not isinstance(node, list) or not node:
        return False
    if node[0] == "not":
        return False
    if node[0] == "finished":
        return True
    return any(contains_positive_finished(child) for child in node)


def strip_at_preconditions(condition: object) -> object:
    """Remove repository-specific ``(at action)`` control atoms.

    Some refined domains contain these atoms even though the sampler uses
    standard PPDDL precondition/effect semantics and does not maintain an
    ``at`` control state.  An ``at`` atom is therefore treated as true and
    removed from the logical expression.
    """
    if not isinstance(condition, list) or not condition:
        return condition
    head = condition[0]
    if head == "at":
        return ["and"]
    if head == "and":
        return ["and", *(strip_at_preconditions(child) for child in condition[1:])]
    if head == "or":
        children = [strip_at_preconditions(child) for child in condition[1:]]
        if any(child == ["and"] for child in children):
            return ["and"]
        return ["or", *children]
    if head == "not" and len(condition) == 2:
        child = strip_at_preconditions(condition[1])
        if child == ["and"]:
            return ["not", ["and"]]
        return ["not", child]
    return [head, *(strip_at_preconditions(child) for child in condition[1:])]


def build_action_model(
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    action_names: set[str],
    observation_names: set[str],
    groundings: dict[str, dict[str, list[str]]],
    *,
    model: str,
    obs_window: int | None,
    overwrite_predicates: set[str],
    alpha: float,
    min_edge_fraction: float,
    min_probability: float,
) -> tuple[
    dict[str, list[tuple[str, float]]],
    dict[action_model.ActionObservationKey, list[tuple[str, float]]],
    list[tuple[str, float]],
]:
    dfg_counts, action_obs_counts, global_counts = action_model.build_counts(
        sequences,
        action_names,
        observation_names,
        groundings,
        obs_window,
        overwrite_predicates,
    )

    dfg_probs = {
        action: action_model.prune_distribution_by_probability(
            action_model.smoothed_distribution(
                action_model.prune_counts_by_fraction(counts, min_edge_fraction),
                alpha,
            ),
            min_probability,
        )
        for action, counts in dfg_counts.items()
    }
    action_obs_probs = {
        key: action_model.prune_distribution_by_probability(
            action_model.smoothed_distribution(
                action_model.prune_counts_by_fraction(counts, min_edge_fraction),
                alpha,
            ),
            min_probability,
        )
        for key, counts in action_obs_counts.items()
    }
    global_probs = action_model.prune_distribution_by_probability(
        action_model.smoothed_distribution(
            action_model.prune_counts_by_fraction(global_counts, min_edge_fraction),
            alpha,
        ),
        min_probability,
    )
    return dfg_probs, action_obs_probs, global_probs


def smooth_grounded_counts(
    counts: dict[object, Counter[GroundedAction]],
    alpha: float,
    min_edge_fraction: float,
    min_probability: float,
) -> dict[GroundedAction, list[tuple[GroundedAction, float]]]:
    """Smooth and prune transitions between grounded action instances."""
    result: dict[object, list[tuple[GroundedAction, float]]] = {}
    for current, raw_targets in counts.items():
        targets = dict(raw_targets)
        if min_edge_fraction > 0:
            total = sum(targets.values())
            kept = {
                target: count
                for target, count in targets.items()
                if count / total >= min_edge_fraction
            }
            targets = kept or targets
        if not targets:
            continue
        outcome_count = len(targets)
        total = sum(targets.values())
        denominator = total + alpha * outcome_count
        distribution = [
            (target, (count + alpha) / denominator)
            for target, count in targets.items()
        ]
        if min_probability > 0:
            kept = [item for item in distribution if item[1] >= min_probability]
            if kept:
                normalization = sum(probability for _target, probability in kept)
                distribution = [
                    (target, probability / normalization)
                    for target, probability in kept
                ]
        result[current] = sorted(
            distribution,
            key=lambda item: (-item[1], str(item[0])),
        )
    return result


def build_grounded_action_model(
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    action_names: set[str],
    observation_names: set[str],
    groundings: dict[str, dict[str, list[str]]],
    *,
    obs_window: int | None,
    overwrite_predicates: set[str],
    alpha: float,
    min_edge_fraction: float,
    min_probability: float,
) -> tuple[
    dict[GroundedAction, list[tuple[GroundedAction, float]]],
    dict[tuple[GroundedAction, ObservationChunk], list[tuple[GroundedAction, float]]],
    list[tuple[GroundedAction, float]],
    list[tuple[GroundedAction, float]],
]:
    """Learn grounded DFG and grounded action-observation transitions.

    Patient IDs are removed, but semantic action arguments are retained.  The
    target is therefore sampled jointly as one grounded action instance rather
    than selecting a name and drawing arguments independently afterward.
    """
    dfg_counts: dict[GroundedAction, Counter[GroundedAction]] = defaultdict(Counter)
    action_obs_counts: dict[
        tuple[GroundedAction, ObservationChunk], Counter[GroundedAction]
    ] = defaultdict(Counter)
    global_counts: Counter[GroundedAction] = Counter()
    start_counts: Counter[GroundedAction] = Counter()

    for sequence in sequences.values():
        segments = action_model.split_action_segments(
            sequence,
            action_names,
            observation_names,
        )
        if not segments:
            continue
        first_name, first_raw_args = segments[0][0]
        start_counts[
            (
                first_name,
                normalize_action_arguments(first_name, first_raw_args, groundings),
            )
        ] += 1
        for index in range(len(segments) - 1):
            current_fact, _current_obs, _current_index = segments[index]
            next_fact, _next_obs, _next_index = segments[index + 1]
            current_name, current_raw_args = current_fact
            next_name, next_raw_args = next_fact
            current = (
                current_name,
                normalize_action_arguments(current_name, current_raw_args, groundings),
            )
            next_grounded = (
                next_name,
                normalize_action_arguments(next_name, next_raw_args, groundings),
            )
            context = action_model.build_active_observation_context(
                segments,
                index,
                obs_window,
                overwrite_predicates,
                groundings,
            )
            dfg_counts[current][next_grounded] += 1
            action_obs_counts[(current, context)][next_grounded] += 1
            global_counts[next_grounded] += 1

    dfg_probs = smooth_grounded_counts(
        dfg_counts,
        alpha,
        min_edge_fraction,
        min_probability,
    )
    action_obs_probs = smooth_grounded_counts(
        {
            key: counts
            for key, counts in action_obs_counts.items()
        },
        alpha,
        min_edge_fraction,
        min_probability,
    )
    # The same smoother is used for the global distribution by treating it as
    # one pseudo-current action key.
    global_key = ("__global__", ())
    global_distribution = smooth_grounded_counts(
        {global_key: global_counts},
        alpha,
        0.0,
        min_probability,
    ).get(global_key, [])
    start_distribution = normalize_weighted_distribution(
        {target: float(count) for target, count in start_counts.items()}
    )
    return dfg_probs, action_obs_probs, global_distribution, start_distribution


def lookup_grounded_distribution(
    model: str,
    current_action: GroundedAction | None,
    context: ObservationChunk,
    grounded_dfg_probs: dict[GroundedAction, list[tuple[GroundedAction, float]]],
    grounded_action_obs_probs: dict[
        tuple[GroundedAction, ObservationChunk],
        list[tuple[GroundedAction, float]],
    ],
    grounded_global_probs: list[tuple[GroundedAction, float]],
    grounded_start_distribution: list[tuple[GroundedAction, float]],
    allow_global_fallback: bool,
) -> list[tuple[GroundedAction, float]]:
    if current_action is None:
        return grounded_start_distribution
    if model == "action_obs":
        specific = grounded_action_obs_probs.get((current_action, context))
        if specific:
            return specific
    fallback = grounded_dfg_probs.get(current_action)
    if fallback:
        return fallback
    return grounded_global_probs if allow_global_fallback else []


def filter_to_applicable(
    distribution: list[tuple[str, float]],
    applicable: set[str],
) -> list[tuple[str, float]]:
    if not applicable:
        return []
    filtered = {
        action: probability
        for action, probability in distribution
        if action in applicable
    }
    return action_model.normalize_distribution(filtered) if filtered else []


def filter_grounded_to_applicable(
    distribution: list[tuple[GroundedAction, float]],
    applicable: set[GroundedAction],
) -> list[tuple[GroundedAction, float]]:
    if not applicable:
        return []
    filtered = {
        grounded_action: probability
        for grounded_action, probability in distribution
        if grounded_action in applicable
    }
    return normalize_weighted_distribution(filtered) if filtered else []


def top_distribution(
    distribution: list[tuple[object, float]],
    limit: int,
) -> list[tuple[object, float]]:
    """Keep the most likely candidates for beam expansion."""
    return sorted(distribution, key=lambda item: -item[1])[:limit]


def blend_distributions(
    primary: list[tuple[str, float]],
    secondary: list[tuple[str, float]],
    secondary_weight: float,
) -> list[tuple[str, float]]:
    """Add a small lower-order proposal without replacing the primary model."""
    if not secondary or secondary_weight <= 0:
        return primary
    combined = {action: probability for action, probability in primary}
    for action, probability in secondary:
        combined[action] = combined.get(action, 0.0) + secondary_weight * probability
    return action_model.normalize_distribution(combined)


def append_context_chunk(
    chunks: tuple[ObservationChunk, ...],
    observations: ObservationChunk,
    window: int | None,
) -> tuple[ObservationChunk, ...]:
    updated = chunks + (observations,)
    return updated if window is None else updated[-window:] if window else ()


def repeat_transition_count(
    node: BeamNode,
    action: str,
    arguments: tuple[str, ...],
    observations: ObservationChunk,
) -> int:
    """Count exact recent transition repeats without forbidding them."""
    count = 0
    for segment in node.segments[-2:]:
        previous = (
            str(segment["action"]),
            tuple(str(argument) for argument in segment["arguments"]),
            tuple(str(observation) for observation in segment["observations"]),
        )
        current_observations = tuple(
            format_predicate(name, args)
            for name, args in sorted(observations)
        )
        if previous == (action, arguments, current_observations):
            count += 1
    return count


def repeat_action_count(node: BeamNode, action: str) -> int:
    return sum(
        1
        for segment in node.segments
        if str(segment["action"]) == action
    )


def repeat_grounded_action_count(
    segments: Iterable[dict[str, object]],
    action: str,
    arguments: tuple[str, ...],
) -> int:
    """Count prior occurrences of one grounded action predicate."""
    return sum(
        1
        for segment in segments
        if str(segment.get("action")) == action
        and tuple(str(argument) for argument in segment.get("arguments", []))
        == arguments
    )


def apply_grounded_repeat_penalty(
    distribution: list[tuple[GroundedAction, float]],
    segments: Iterable[dict[str, object]],
    grounded_repeat_penalty: float,
    predicate_repeat_penalty: float,
) -> list[tuple[GroundedAction, float]]:
    """Downweight grounded-instance and predicate-level repeats."""
    if (
        not distribution
        or (grounded_repeat_penalty <= 0 and predicate_repeat_penalty <= 0)
    ):
        return distribution

    segments = tuple(segments)
    adjusted = {
        grounded_action: probability
        * math.exp(
            -grounded_repeat_penalty
            * repeat_grounded_action_count(
                segments,
                grounded_action[0],
                grounded_action[1],
            )
            -predicate_repeat_penalty
            * sum(
                1
                for segment in segments
                if str(segment.get("action")) == grounded_action[0]
            )
        )
        for grounded_action, probability in distribution
    }
    return normalize_weighted_distribution(adjusted)


def sample_action_and_arguments(
    action_distribution: list[tuple[str, float]],
    argument_distributions: dict[str, list[tuple[tuple[str, ...], float]]],
    segments: Iterable[dict[str, object]],
    repeat_penalty: float,
    rng: random.Random,
) -> tuple[str, tuple[str, ...]]:
    """Sample an action/argument pair with a soft grounded-repeat penalty."""
    segments = tuple(segments)
    action_weights: dict[str, float] = {}
    for action_value, action_probability in action_distribution:
        args_distribution = argument_distributions.get(
            action_value,
            [((), 1.0)],
        )
        adjusted_mass = sum(
            argument_probability
            * math.exp(
                -repeat_penalty
                * repeat_grounded_action_count(segments, action_value, arguments)
            )
            for arguments, argument_probability in args_distribution
        )
        action_weights[action_value] = action_probability * adjusted_mass

    adjusted_actions = normalize_weighted_distribution(action_weights)
    if not adjusted_actions:
        raise ValueError("Cannot sample an action after repeat-penalty adjustment")
    action = str(draw(adjusted_actions, rng))
    raw_arguments = argument_distributions.get(action, [((), 1.0)])
    adjusted_arguments = [
        (
            arguments,
            probability
            * math.exp(
                -repeat_penalty
                * repeat_grounded_action_count(segments, action, arguments)
            ),
        )
        for arguments, probability in raw_arguments
    ]
    arguments = draw(
        normalize_weighted_distribution(dict(adjusted_arguments)),
        rng,
    )
    if not isinstance(arguments, tuple):
        raise TypeError("Action argument distribution returned a non-tuple")
    return action, arguments


def choose_beam_node(
    nodes: list[BeamNode],
    temperature: float,
    rng: random.Random,
) -> BeamNode:
    if not nodes:
        raise ValueError("Cannot choose from an empty beam")
    if temperature <= 0:
        return max(nodes, key=lambda node: node.score)
    best_score = max(node.score for node in nodes)
    weights = [
        math.exp((node.score - best_score) / temperature)
        for node in nodes
    ]
    return rng.choices(nodes, weights=weights, k=1)[0]


def select_diverse_beam(
    nodes: list[BeamNode],
    beam_width: int,
) -> list[BeamNode]:
    """Retain high-scoring branches while preserving action alternatives."""
    ordered = sorted(nodes, key=lambda node: node.score, reverse=True)
    selected: list[BeamNode] = []
    seen_actions: set[str | None] = set()
    for node in ordered:
        if node.current_action in seen_actions:
            continue
        selected.append(node)
        seen_actions.add(node.current_action)
        if len(selected) >= beam_width:
            return selected
    for node in ordered:
        if node in selected:
            continue
        selected.append(node)
        if len(selected) >= beam_width:
            break
    return selected


def sample_sequence_ancestral(
    *,
    actions: list[ppddl.ActionSpec],
    action_names: set[str],
    preconditions: dict[str, object],
    observation_tables: ppddl.TransitionTables,
    argument_distributions: dict[str, list[tuple[tuple[str, ...], float]]],
    start_distribution: list[tuple[str, float]],
    dfg_probs: dict[str, list[tuple[str, float]]],
    action_obs_probs: dict[
        action_model.ActionObservationKey,
        list[tuple[str, float]],
    ],
    global_probs: list[tuple[str, float]],
    grounded_dfg_probs: dict[GroundedAction, list[tuple[GroundedAction, float]]],
    grounded_action_obs_probs: dict[
        tuple[GroundedAction, ObservationChunk],
        list[tuple[GroundedAction, float]],
    ],
    grounded_global_probs: list[tuple[GroundedAction, float]],
    grounded_start_distribution: list[tuple[GroundedAction, float]],
    model: str,
    grounded_repeat_penalty: float,
    predicate_repeat_penalty: float,
    max_steps: int,
    obs_window: int | None,
    overwrite_predicates: set[str],
    observation_decoder: ObservationDecoder,
    initial_state: set[PredicateAtom],
    allow_global_fallback: bool,
    rng: random.Random,
) -> dict[str, object]:
    """Generate one trajectory without beam search or lookahead."""
    finish_actions = {
        action.name
        for action in actions
        if contains_positive_finished(action.effect)
    }
    initial_observations = frozenset(
        fact for fact in initial_state if not fact[0].startswith("done_")
    )
    state = ObservationState(initial_state, overwrite_predicates)
    done_actions = [
        name.removeprefix("done_")
        for name, args in initial_state
        if name.startswith("done_") and not args
    ]
    context_chunks: tuple[ObservationChunk, ...] = (
        (initial_observations,) if initial_observations else ()
    )
    current_action: str | None = None
    current_grounded_action: GroundedAction | None = None
    segments: list[dict[str, object]] = []

    for _step in range(max_steps):
        active_context = merge_observation_chunks(
            context_chunks,
            overwrite_predicates,
        )
        proposed_grounded = lookup_grounded_distribution(
            model,
            current_grounded_action,
            frozenset(active_context),
            grounded_dfg_probs,
            grounded_action_obs_probs,
            grounded_global_probs,
            grounded_start_distribution,
            allow_global_fallback,
        )

        action_specs = {action.name: action for action in actions}
        applicable_grounded = ppddl.legal_grounded_action_facts(
            action_specs,
            {grounded_action for grounded_action, _probability in proposed_grounded},
            set(state.facts),
            done_actions,
        )
        proposed_grounded = filter_grounded_to_applicable(
            proposed_grounded,
            applicable_grounded,
        )
        proposed_grounded = apply_grounded_repeat_penalty(
            proposed_grounded,
            segments,
            grounded_repeat_penalty,
            predicate_repeat_penalty,
        )
        if not proposed_grounded:
            break

        next_action, action_args = draw(proposed_grounded, rng)
        if not isinstance(next_action, str) or not isinstance(action_args, tuple):
            raise TypeError("Grounded action distribution returned an invalid action")

        observation_distribution = ppddl.lookup_distribution(
            observation_tables,
            next_action,
            action_args,
            state.facts,
        )
        observation_set = (
            draw(observation_distribution, rng)
            if observation_distribution
            else frozenset()
        )
        if not isinstance(observation_set, frozenset):
            observation_set = frozenset(observation_set)

        previous_facts = set(state.facts)
        state.update(observation_set)
        new_observations = frozenset(state.facts - previous_facts)
        segment = {
            "action": next_action,
            "arguments": list(action_args),
            "observations": [
                *observation_decoder.decode(
                    next_action,
                    action_args,
                    observation_set,
                    only_new=new_observations,
                )
            ],
        }
        state.facts.add((f"done_{next_action}", ()))
        segments.append(segment)
        done_actions.append(next_action)
        context_chunks = append_context_chunk(
            context_chunks,
            observation_set,
            obs_window,
        )
        current_action = next_action
        current_grounded_action = (next_action, action_args)

        if next_action in finish_actions:
            break

    initial_sequence = observation_decoder.decode(
        None,
        (),
        initial_observations,
    )
    sequence = list(initial_sequence)
    for segment in segments:
        sequence.append(format_predicate(segment["action"], tuple(segment["arguments"])))
        sequence.extend(segment["observations"])
    return {
        "sequence": sequence,
        "segments": segments,
        "terminated": bool(segments and segments[-1]["action"] in finish_actions),
    }


def has_excessive_identical_transition_repetition(
    sample: dict[str, object],
    maximum: int,
) -> bool:
    if maximum < 1:
        return False
    segments = sample.get("segments", [])
    if not isinstance(segments, list):
        return False
    previous_key: tuple[object, ...] | None = None
    run_length = 0
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        # Treat the grounded action predicate as the repeated unit. New
        # observations do not make a repeated action a different predicate.
        key = (
            segment.get("action"),
            tuple(segment.get("arguments", [])),
        )
        if key == previous_key:
            run_length += 1
        else:
            previous_key = key
            run_length = 1
        if run_length > maximum:
            return True
    return False


def sample_with_retries(
    sample_kwargs: dict[str, object],
    *,
    search_mode: str,
    max_attempts: int,
    max_identical_transition_repeats: int,
    rng: random.Random,
) -> dict[str, object]:
    """Retry simple samples that fail generic quality checks."""
    attempts: list[dict[str, object]] = []
    attempt_count = max_attempts if search_mode == "sample" else 1
    for _attempt in range(attempt_count):
        attempt_kwargs = dict(sample_kwargs)
        attempt_kwargs["initial_state"] = sample_kwargs["initial_state_factory"]()
        attempt_kwargs.pop("initial_state_factory", None)
        sample = sample_sequence(**attempt_kwargs, rng=rng)
        attempts.append(sample)
        if sample.get("terminated") and not has_excessive_identical_transition_repetition(
            sample,
            max_identical_transition_repeats,
        ):
            return sample

    return max(
        attempts,
        key=lambda sample: (
            bool(sample.get("terminated")),
            len(sample.get("segments", [])),
            -int(has_excessive_identical_transition_repetition(
                sample,
                max_identical_transition_repeats,
            )),
        ),
    )


def sample_sequence(
    *,
    actions: list[ppddl.ActionSpec],
    action_names: set[str],
    preconditions: dict[str, object],
    observation_tables: ppddl.TransitionTables,
    argument_distributions: dict[str, list[tuple[tuple[str, ...], float]]],
    start_distribution: list[tuple[str, float]],
    dfg_probs: dict[str, list[tuple[str, float]]],
    action_obs_probs: dict[
        action_model.ActionObservationKey,
        list[tuple[str, float]],
    ],
    global_probs: list[tuple[str, float]],
    grounded_dfg_probs: dict[GroundedAction, list[tuple[GroundedAction, float]]],
    grounded_action_obs_probs: dict[
        tuple[GroundedAction, ObservationChunk],
        list[tuple[GroundedAction, float]],
    ],
    grounded_global_probs: list[tuple[GroundedAction, float]],
    grounded_start_distribution: list[tuple[GroundedAction, float]],
    model: str,
    search_mode: str,
    beam_width: int,
    candidate_width: int,
    beam_temperature: float,
    grounded_repeat_penalty: float,
    predicate_repeat_penalty: float,
    observation_gain_bonus: float,
    max_steps: int,
    obs_window: int | None,
    overwrite_predicates: set[str],
    observation_decoder: ObservationDecoder,
    initial_state: set[tuple[str, tuple[str, ...]]],
    allow_global_fallback: bool,
    rng: random.Random,
) -> dict[str, object]:
    if search_mode == "sample":
        return sample_sequence_ancestral(
            actions=actions,
            action_names=action_names,
            preconditions=preconditions,
            observation_tables=observation_tables,
            argument_distributions=argument_distributions,
            start_distribution=start_distribution,
            dfg_probs=dfg_probs,
            action_obs_probs=action_obs_probs,
            global_probs=global_probs,
            grounded_dfg_probs=grounded_dfg_probs,
            grounded_action_obs_probs=grounded_action_obs_probs,
            grounded_global_probs=grounded_global_probs,
            grounded_start_distribution=grounded_start_distribution,
            model=model,
            grounded_repeat_penalty=grounded_repeat_penalty,
            predicate_repeat_penalty=predicate_repeat_penalty,
            max_steps=max_steps,
            obs_window=obs_window,
            overwrite_predicates=overwrite_predicates,
            observation_decoder=observation_decoder,
            initial_state=initial_state,
            allow_global_fallback=allow_global_fallback,
            rng=rng,
        )
    finish_actions = {
        action.name
        for action in actions
        if contains_positive_finished(action.effect)
    }
    initial_observations = frozenset(
        fact for fact in initial_state if not fact[0].startswith("done_")
    )
    initial_done_actions = tuple(
        name.removeprefix("done_")
        for name, args in initial_state
        if name.startswith("done_") and not args
    )
    initial_context_chunks = (initial_observations,) if initial_observations else ()
    initial_node = BeamNode(
        facts=frozenset(initial_state),
        context_chunks=initial_context_chunks,
        done_actions=initial_done_actions,
        current_action=None,
        segments=(),
        score=0.0,
    )
    beam = [initial_node]
    finished: list[BeamNode] = []

    for _step in range(max_steps):
        expanded: list[BeamNode] = []
        for node in beam:
            active_context = merge_observation_chunks(
                node.context_chunks,
                overwrite_predicates,
            )
            current_grounded_action = None
            if node.segments:
                latest = node.segments[-1]
                current_grounded_action = (
                    str(latest["action"]),
                    tuple(str(argument) for argument in latest["arguments"]),
                )
            proposed_grounded = lookup_grounded_distribution(
                model,
                current_grounded_action,
                frozenset(active_context),
                grounded_dfg_probs,
                grounded_action_obs_probs,
                grounded_global_probs,
                grounded_start_distribution,
                allow_global_fallback,
            )

            action_specs = {action.name: action for action in actions}
            applicable_grounded = ppddl.legal_grounded_action_facts(
                action_specs,
                {grounded_action for grounded_action, _probability in proposed_grounded},
                set(node.facts),
                node.done_actions,
            )
            if not applicable_grounded:
                continue
            proposed_grounded = filter_grounded_to_applicable(
                proposed_grounded,
                applicable_grounded,
            )
            if not proposed_grounded:
                continue

            for grounded_action, action_probability in top_distribution(
                proposed_grounded,
                candidate_width,
            ):
                next_action, args_value = grounded_action
                observation_distribution = ppddl.lookup_distribution(
                    observation_tables,
                    next_action,
                    args_value,
                    set(node.facts),
                )
                if not observation_distribution:
                    observation_distribution = [(frozenset(), 1.0)]
                for observation_value, observation_probability in top_distribution(
                    observation_distribution,
                    candidate_width,
                ):
                        if not isinstance(observation_value, frozenset):
                            observation_value = frozenset(observation_value)
                        next_state = ObservationState(
                            node.facts,
                            overwrite_predicates,
                        )
                        next_state.update(observation_value)
                        new_observations = frozenset(
                            next_state.facts - set(node.facts)
                        )
                        next_state.facts.add((f"done_{next_action}", ()))
                        next_done_actions = node.done_actions + (next_action,)
                        next_context = append_context_chunk(
                            node.context_chunks,
                            observation_value,
                            obs_window,
                        )
                        segment = {
                            "action": next_action,
                            "arguments": list(args_value),
                            "observations": [
                                *observation_decoder.decode(
                                    next_action,
                                    args_value,
                                    observation_value,
                                    only_new=new_observations,
                                )
                            ],
                        }
                        new_observation_count = len(new_observations)
                        grounded_repeat_count = repeat_grounded_action_count(
                            node.segments,
                            next_action,
                            args_value,
                        )
                        repeated_action_count = repeat_action_count(
                            node,
                            next_action,
                        )
                        transition_score = (
                            math.log(max(float(action_probability), 1e-12))
                            + math.log(max(float(observation_probability), 1e-12))
                            + observation_gain_bonus * new_observation_count
                            - grounded_repeat_penalty * grounded_repeat_count
                            - predicate_repeat_penalty * repeated_action_count
                        )
                        child = BeamNode(
                            facts=frozenset(next_state.facts),
                            context_chunks=next_context,
                            done_actions=next_done_actions,
                            current_action=next_action,
                            segments=node.segments + (segment,),
                            score=node.score + transition_score,
                        )
                        if next_action in finish_actions:
                            finished.append(child)
                        else:
                            expanded.append(child)

        if not expanded:
            break
        beam = select_diverse_beam(expanded, beam_width)

    candidates = finished or beam
    if not candidates:
        candidates = [initial_node]
    selected = choose_beam_node(candidates, beam_temperature, rng)

    initial_sequence = observation_decoder.decode(
        None,
        (),
        initial_observations,
    )
    sequence: list[str] = list(initial_sequence)
    for segment in selected.segments:
        sequence.append(format_predicate(segment["action"], tuple(segment["arguments"])))
        sequence.extend(segment["observations"])

    return {
        "sequence": sequence,
        "segments": [
            {
                key: value
                for key, value in segment.items()
            }
            for segment in selected.segments
        ],
        "terminated": bool(
            selected.segments
            and selected.segments[-1]["action"] in finish_actions
        ),
    }


def load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample ordered actions and PPDDL observation sets."
    )
    parser.add_argument("--domain", type=Path, required=True)
    parser.add_argument("--train-sequences", type=Path, required=True)
    parser.add_argument("--classification", type=Path, default=Path(
        "predicate_templates/appendectomy/template_classification.json"
    ))
    parser.add_argument("--templates", type=Path, default=Path(
        "predicate_templates/appendectomy/template_groundings_dict.json"
    ))
    parser.add_argument("--predicate-key", default="merged")
    parser.add_argument("--model", choices=["dfg", "action_obs"], default="action_obs")
    parser.add_argument(
        "--search-mode",
        choices=["beam", "sample"],
        default="beam",
        help="Use beam search or one-step ancestral sampling.",
    )
    parser.add_argument("--num-sequences", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--obs-window", type=int, default=3)
    parser.add_argument(
        "--beam-width",
        type=int,
        default=8,
        help="Number of partial sequences retained during generation.",
    )
    parser.add_argument(
        "--candidate-width",
        type=int,
        default=12,
        help="Number of action, argument, and observation candidates expanded.",
    )
    parser.add_argument(
        "--beam-temperature",
        type=float,
        default=2.0,
        help="Sampling temperature over final beam candidates; 0 selects the best.",
    )
    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=0.5,
        help="Soft penalty for repeating the same grounded action instance.",
    )
    parser.add_argument(
        "--predicate-repeat-penalty",
        type=float,
        default=0.25,
        help=(
            "Soft penalty for repeating an action predicate, even with "
            "different arguments."
        ),
    )
    parser.add_argument(
        "--observation-gain-bonus",
        type=float,
        default=3.0,
        help="Score bonus per newly generated persistent observation fact.",
    )
    parser.add_argument("--overwrite-predicates", default="")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--min-edge-fraction", type=float, default=0.0)
    parser.add_argument("--min-probability", type=float, default=0.0)
    parser.add_argument("--allow-global-fallback", action="store_true")
    parser.add_argument("--initial-state", type=Path, default=None)
    parser.add_argument(
        "--max-sampling-attempts",
        type=int,
        default=5,
        help="Retries for simple samples that are incomplete or overly repetitive.",
    )
    parser.add_argument(
        "--max-identical-transition-repeats",
        type=int,
        default=2,
        help="Maximum consecutive repeats of one grounded action predicate in simple mode.",
    )
    parser.add_argument(
        "--initial-state-mode",
        choices=["empirical", "empty"],
        default="empirical",
        help=(
            "How to initialize observations when --initial-state is absent: "
            "sample a coherent empirical leading-observation profile or use "
            "an empty state (default: empirical)."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Load models, generate samples, and write the output JSON."""
    args = parse_args()
    if args.num_sequences < 1 or args.max_steps < 1:
        raise ValueError("--num-sequences and --max-steps must be positive")
    if args.max_sampling_attempts < 1:
        raise ValueError("--max-sampling-attempts must be positive")
    if args.max_identical_transition_repeats < 1:
        raise ValueError("--max-identical-transition-repeats must be positive")
    if args.beam_width < 1 or args.candidate_width < 1:
        raise ValueError("--beam-width and --candidate-width must be positive")
    if args.alpha < 0 or args.min_edge_fraction < 0 or args.min_probability < 0:
        raise ValueError("smoothing and pruning values must be non-negative")
    if (
        args.beam_temperature < 0
        or args.repeat_penalty < 0
        or args.predicate_repeat_penalty < 0
        or args.observation_gain_bonus < 0
    ):
        raise ValueError(
            "--beam-temperature, --repeat-penalty, "
            "--predicate-repeat-penalty, and "
            "--observation-gain-bonus "
            "must be non-negative"
        )

    classification = load_json(args.classification)
    groundings = load_json(args.templates)
    if not isinstance(classification, dict) or not isinstance(groundings, dict):
        raise ValueError("Classification and grounding files must contain JSON objects")

    action_names = set(classification.get("action", []))
    observation_names = set(classification.get("observation", []))
    sequences = action_model.load_sequences(args.train_sequences, args.predicate_key)
    sequences = normalize_sequence_symbols(sequences)
    observation_decoder = build_observation_decoder(
        sequences,
        action_names,
        observation_names,
        groundings,
    )

    domain_tree = ppddl.load_ppddl_domain(args.domain)
    actions = ppddl.find_action_specs(domain_tree)
    domain_action_names = {action.name for action in actions}
    action_names &= domain_action_names
    if not action_names:
        raise ValueError("No overlap between classified actions and PPDDL actions")

    preconditions = {
        name: strip_at_preconditions(condition)
        for name, condition in ppddl.build_precondition_map(actions).items()
    }
    observation_tables = ppddl.build_transition_tables(actions, mode="observation")
    obs_window = None if args.obs_window < 0 else args.obs_window
    overwrite_predicates = {
        item.strip() for item in args.overwrite_predicates.split(",") if item.strip()
    }

    dfg_probs, action_obs_probs, global_probs = build_action_model(
        sequences,
        action_names,
        observation_names,
        groundings,
        model=args.model,
        obs_window=obs_window,
        overwrite_predicates=overwrite_predicates,
        alpha=args.alpha,
        min_edge_fraction=args.min_edge_fraction,
        min_probability=args.min_probability,
    )
    start_distribution = build_start_distribution(sequences, action_names, args.alpha)
    argument_distributions = build_argument_distributions(
        sequences,
        action_names,
        groundings,
    )
    (
        grounded_dfg_probs,
        grounded_action_obs_probs,
        grounded_global_probs,
        grounded_start_distribution,
    ) = build_grounded_action_model(
        sequences,
        action_names,
        observation_names,
        groundings,
        obs_window=obs_window,
        overwrite_predicates=overwrite_predicates,
        alpha=args.alpha,
        min_edge_fraction=args.min_edge_fraction,
        min_probability=args.min_probability,
    )
    rng = random.Random(args.seed)
    if args.initial_state is not None:
        initial_state_factory = lambda: load_initial_state(args.initial_state)
        initial_state_source = "file"
    elif args.initial_state_mode == "empirical":
        initial_state_factory = lambda: sample_empirical_initial_state(
            sequences,
            action_names,
            observation_names,
            groundings,
            rng,
        )
        initial_state_source = "empirical"
    else:
        initial_state_factory = set
        initial_state_source = "empty"

    sample_kwargs = {
        "actions": actions,
        "action_names": action_names,
        "preconditions": preconditions,
        "observation_tables": observation_tables,
        "argument_distributions": argument_distributions,
        "start_distribution": start_distribution,
        "dfg_probs": dfg_probs,
        "action_obs_probs": action_obs_probs,
        "global_probs": global_probs,
        "grounded_dfg_probs": grounded_dfg_probs,
        "grounded_action_obs_probs": grounded_action_obs_probs,
        "grounded_global_probs": grounded_global_probs,
        "grounded_start_distribution": grounded_start_distribution,
        "model": args.model,
        "search_mode": args.search_mode,
        "beam_width": args.beam_width,
        "candidate_width": args.candidate_width,
        "beam_temperature": args.beam_temperature,
        "grounded_repeat_penalty": args.repeat_penalty,
        "predicate_repeat_penalty": args.predicate_repeat_penalty,
        "observation_gain_bonus": args.observation_gain_bonus,
        "max_steps": args.max_steps,
        "obs_window": obs_window,
        "overwrite_predicates": overwrite_predicates,
        "observation_decoder": observation_decoder,
        "initial_state_factory": initial_state_factory,
        "allow_global_fallback": args.allow_global_fallback,
    }
    samples = [
        sample_with_retries(
            sample_kwargs,
            search_mode=args.search_mode,
            max_attempts=args.max_sampling_attempts,
            max_identical_transition_repeats=args.max_identical_transition_repeats,
            rng=rng,
        )
        for _ in range(args.num_sequences)
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(samples, handle, indent=2, ensure_ascii=False)
    print(
        f"Wrote {len(samples)} samples to {args.output} "
        f"(initial state: {initial_state_source})"
    )


if __name__ == "__main__":
    main()
