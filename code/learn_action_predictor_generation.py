"""Learn action-transition predictors for synthetic sequence generation.

The action-observation model is the same first-order model used by the
evaluation pipeline. If an exact action/context key is unseen, lookup backs
off to the action-only DFG distribution.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

# PPDDL parsing and precondition checks are shared with the TADR sampler and
# evaluator.

import ppddl_runtime as ppddl_eval


DEFAULT_CLASSIFICATION_PATH = Path(
    "predicate_templates/appendectomy/template_classification.json"
)
DEFAULT_TEMPLATES_PATH = Path(
    "predicate_templates/appendectomy/template_groundings_dict.json"
)

ObservationAtom = tuple[str, tuple[str, ...]]
# Historical name retained for callers; the key now contains one action and
# one observation context rather than a multi-step action-observation history.
ActionObservationKey = tuple[str, frozenset[ObservationAtom]]
ActionObservationHistory = ActionObservationKey


@dataclass(frozen=True)
class SequenceMetrics:
    case_id: str
    steps: int
    skipped_steps: int
    log_likelihood: float
    avg_neg_log_prob: float
    mean_next_prob: float
    predicted_disallowed_rate: float
    gold_disallowed_rate: float
    gold_disallowed_new_rate: float
    top_k_accuracy: dict[int, float]
    calibrated_avg_neg_log_prob: float
    calibrated_top_k_accuracy: dict[int, float]


@dataclass(frozen=True)
class StepMetrics:
    case_id: str
    step_index: int
    current_action: str
    next_action: str
    probability: float
    rank: Optional[int]
    predicted_action: str
    predicted_disallowed: bool
    gold_disallowed: bool
    gold_disallowed_new: bool
    top_k_hits: dict[int, bool]
    calibrated_probability: float
    calibrated_rank: Optional[int]
    calibrated_top_k_hits: dict[int, bool]


def load_classification(path: Path) -> dict:
    """Load the JSON action and observation predicate lists."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_template_groundings(path: Path) -> dict[str, dict[str, list[str]]]:
    """Load observation argument names used for PPDDL feature flattening."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_sequences(
    path: Path,
    predicate_key: str,
) -> dict[str, list[tuple[str, tuple[str, ...]]]]:
    """Load cases and parse their grounded predicate strings."""
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for case_id, case_data in raw.items():
        merged = case_data.get(predicate_key, [])
        sequences[str(case_id)] = [
            ppddl_eval.parse_grounded_predicate(item) for item in merged
        ]
    return sequences


def parse_overwrite_predicates(raw: str) -> set[str]:
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def split_action_segments(
    sequence: list[tuple[str, tuple[str, ...]]],
    action_set: set[str],
    obs_set: set[str],
) -> list[tuple[tuple[str, tuple[str, ...]], list[tuple[str, tuple[str, ...]]], int]]:
    """Return [(action_fact, trailing_observations, action_index_in_sequence), ...]."""
    segments: list[tuple[tuple[str, tuple[str, ...]], list[tuple[str, tuple[str, ...]]], int]] = []
    index = 0
    while index < len(sequence):
        predicate = sequence[index]
        name, _args = predicate
        if name not in action_set:
            index += 1
            continue
        start_index = index
        trailing_obs: list[tuple[str, tuple[str, ...]]] = []
        index += 1
        while index < len(sequence) and sequence[index][0] not in action_set:
            obs_name, obs_args = sequence[index]
            if obs_name in obs_set:
                trailing_obs.append((obs_name, obs_args))
            index += 1
        segments.append((predicate, trailing_obs, start_index))
    return segments


def strip_patient_id_fact(
    fact: tuple[str, tuple[str, ...]],
) -> tuple[str, tuple[str, ...]]:
    name, args = fact
    if not args:
        return fact
    return name, args[1:]


def observation_fact_to_atoms(
    fact: tuple[str, tuple[str, ...]],
    groundings: dict[str, dict[str, list[str]]],
) -> list[tuple[str, tuple[str, ...]]]:
    """Map one sequence observation to flattened PPDDL feature atoms."""
    obs_name, obs_args = strip_patient_id_fact(fact)
    argument_names = [
        arg_name
        for arg_name in groundings.get(obs_name, {}).keys()
        if arg_name != "patient_id"
    ]
    if not argument_names:
        return [(obs_name, ())]
    atoms: list[tuple[str, tuple[str, ...]]] = []
    for arg_name, arg_value in zip(argument_names, obs_args):
        atoms.append((arg_name, (arg_value,)))
    return atoms


def normalize_observation_chunk(
    observations: Iterable[tuple[str, tuple[str, ...]]],
    groundings: dict[str, dict[str, list[str]]],
) -> frozenset[tuple[str, tuple[str, ...]]]:
    """Normalize observations into a hashable PPDDL context."""
    return frozenset(
        atom
        for observation in observations
        for atom in observation_fact_to_atoms(observation, groundings)
    )


def build_active_observation_context(
    segments: list[tuple[tuple[str, tuple[str, ...]], list[tuple[str, tuple[str, ...]]], int]],
    index: int,
    obs_window: Optional[int],
    overwrite_predicates: set[str],
    groundings: dict[str, dict[str, list[str]]],
) -> frozenset[tuple[str, tuple[str, ...]]]:
    """Return the PPDDL-style rolling observation context up to segment *index*.

    This mirrors the PPDDL precondition evaluation state for the next action:
    it merges observations from the recent action segments, including the
    current action's trailing observations, while respecting overwrite rules.
    """
    start = 0 if obs_window is None else max(0, index - obs_window + 1)
    context_chunks = [chunk for _action, chunk, _step in segments[start : index + 1]]
    active_context = merge_context_observations(
        context_chunks,
        overwrite_predicates,
        groundings,
    )
    return frozenset(active_context)


def merge_context_observations(
    chunks: Iterable[list[tuple[str, tuple[str, ...]]]],
    overwrite_predicates: set[str],
    groundings: dict[str, dict[str, list[str]]],
) -> set[tuple[str, tuple[str, ...]]]:
    """Merge recent observations while applying overwrite rules."""
    active: set[tuple[str, tuple[str, ...]]] = set()
    latest_by_predicate: dict[str, tuple[str, tuple[str, ...]]] = {}
    for chunk in chunks:
        for observation in chunk:
            for normalized in observation_fact_to_atoms(observation, groundings):
                obs_name, _obs_args = normalized
                if obs_name in overwrite_predicates:
                    previous = latest_by_predicate.get(obs_name)
                    if previous is not None:
                        active.discard(previous)
                    latest_by_predicate[obs_name] = normalized
                active.add(normalized)
    return active


def build_counts(
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    action_set: set[str],
    obs_set: set[str],
    groundings: dict[str, dict[str, list[str]]],
    obs_window: Optional[int],
    overwrite_predicates: set[str],
) -> tuple[
    dict[str, dict[str, int]],
    dict[ActionObservationKey, dict[str, int]],
    dict[str, int],
]:
    """Count DFG and observation-conditioned action transitions."""
    dfg_counts: dict[str, dict[str, int]] = {}
    action_obs_counts: dict[ActionObservationKey, dict[str, int]] = {}
    global_counts: dict[str, int] = {}

    for sequence in sequences.values():
        segments = split_action_segments(sequence, action_set, obs_set)
        for index in range(len(segments) - 1):
            current_action, _trailing_obs, _step_index = segments[index]
            next_action, _next_obs, _next_step_index = segments[index + 1]
            current_name = current_action[0]
            next_target = next_action[0]
            observation_context = build_active_observation_context(
                segments,
                index,
                obs_window,
                overwrite_predicates,
                groundings,
            )
            action_observation_key = (current_name, observation_context)

            dfg_counts.setdefault(current_name, {})[next_target] = (
                dfg_counts.setdefault(current_name, {}).get(next_target, 0) + 1
            )
            action_obs_counts.setdefault(action_observation_key, {})[next_target] = (
                action_obs_counts.setdefault(action_observation_key, {}).get(next_target, 0) + 1
            )
            global_counts[next_target] = global_counts.get(next_target, 0) + 1

    return dfg_counts, action_obs_counts, global_counts


def smoothed_distribution(
    counts: dict[str, int],
    alpha: float,
) -> list[tuple[str, float]]:
    if not counts:
        return []
    outcome_count = len(counts)
    total = sum(counts.values())
    denominator = total + alpha * outcome_count
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [(name, (count + alpha) / denominator) for name, count in ordered]


def prune_counts_by_fraction(
    counts: dict[str, int],
    min_edge_fraction: float,
) -> dict[str, int]:
    if not counts or min_edge_fraction <= 0:
        return counts
    total = sum(counts.values())
    if total <= 0:
        return counts
    pruned = {
        name: count
        for name, count in counts.items()
        if (count / total) >= min_edge_fraction
    }
    return pruned or counts


def normalize_distribution(items: dict[str, float]) -> list[tuple[str, float]]:
    total = sum(items.values())
    if total <= 0:
        return []
    return sorted(
        [(name, prob / total) for name, prob in items.items()],
        key=lambda item: (-item[1], item[0][0], item[0][1]),
    )


def prune_distribution_by_probability(
    distribution: list[tuple[str, float]],
    min_prob: float,
) -> list[tuple[str, float]]:
    if not distribution or min_prob <= 0:
        return distribution
    kept = {name: prob for name, prob in distribution if prob >= min_prob}
    return normalize_distribution(kept) if kept else distribution


def lookup_distribution(
    model: str,
    current_action: str,
    obs_chunk: frozenset[tuple[str, tuple[str, ...]]],
    dfg_probs: dict[str, list[tuple[str, float]]],
    action_obs_probs: dict[ActionObservationKey, list[tuple[str, float]]],
    global_probs: list[tuple[str, float]],
    allow_global_fallback: bool,
) -> list[tuple[str, float]]:
    """Retrieve a context distribution, backing off to the action DFG."""
    if model == "action_obs":
        specific = action_obs_probs.get((current_action, obs_chunk))
        if specific:
            return specific
    fallback = dfg_probs.get(current_action)
    if fallback:
        return fallback
    if allow_global_fallback:
        return global_probs
    return []


def rank_next_action(
    ordered: list[tuple[str, float]],
    next_action: str,
) -> Optional[int]:
    for idx, (name, _prob) in enumerate(ordered, start=1):
        if name == next_action:
            return idx
    return None


def build_ppddl_precondition_map(domain_path: Optional[Path]) -> dict[str, object]:
    """Load PPDDL preconditions for optional predictor filtering."""
    if domain_path is None:
        return {}
    domain_tree = ppddl_eval.load_ppddl_domain(domain_path)
    actions = ppddl_eval.find_action_specs(domain_tree)
    return ppddl_eval.build_precondition_map(actions)


def applicable_actions(
    precondition_map: dict[str, object],
    action_vocabulary: set[str],
    active_context: set[tuple[str, tuple[str, ...]]],
    done_actions: Iterable[str],
    current_action_fact: Optional[tuple[str, tuple[str, ...]]] = None,
) -> set[str]:
    """Return lifted schemas whose existential preconditions are satisfied."""
    if not precondition_map:
        return set(action_vocabulary)
    state = set(active_context)
    for action_name in done_actions:
        state.add((f"done_{action_name}", ()))
    if current_action_fact is not None:
        current_name, current_args = current_action_fact
        state.add(("at", (current_name,)))
        stripped_args = current_args[1:] if current_args else current_args
        state.add((current_name, stripped_args))

    applicable: set[str] = set()
    for action_name in action_vocabulary:
        condition = precondition_map.get(action_name)
        if condition is None or ppddl_eval.eval_precondition_existential(condition, state):
            applicable.add(action_name)
    return applicable


def filter_distribution_by_applicability(
    distribution: list[tuple[str, float]],
    applicable: set[str],
) -> list[tuple[str, float]]:
    if not applicable:
        return distribution
    filtered = {
        target: prob
        for target, prob in distribution
        if target in applicable
    }
    if not filtered:
        return distribution
    return normalize_distribution(filtered)


def reweight_distribution_by_applicability(
    distribution: list[tuple[str, float]],
    applicable: set[str],
    inapplicable_penalty: float,
) -> list[tuple[str, float]]:
    if not distribution or not applicable:
        return distribution
    weighted = {
        target: prob * (1.0 if target in applicable else inapplicable_penalty)
        for target, prob in distribution
    }
    if not any(value > 0 for value in weighted.values()):
        return distribution
    return normalize_distribution(weighted)


def calibrate_distribution_for_applicability(
    distribution: list[tuple[str, float]],
    applicable: Optional[set[str]],
    floor: float,
) -> list[tuple[str, float]]:
    """Force inapplicable actions to a tiny probability, then renormalize."""
    if not distribution or applicable is None:
        return distribution
    calibrated = {
        target: (prob if target in applicable else floor)
        for target, prob in distribution
    }
    if not any(value > 0 for value in calibrated.values()):
        return distribution
    return normalize_distribution(calibrated)


def score_sequences(
    sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    action_set: set[str],
    obs_set: set[str],
    groundings: dict[str, dict[str, list[str]]],
    dfg_probs: dict[str, list[tuple[str, float]]],
    action_obs_probs: dict[ActionObservationKey, list[tuple[str, float]]],
    global_probs: list[tuple[str, float]],
    model: str,
    epsilon: float,
    top_ks: list[int],
    obs_window: Optional[int],
    overwrite_predicates: set[str],
    ppddl_preconditions: dict[str, object],
    use_ppddl_filter: bool,
    ppddl_filter_mode: str,
    ppddl_soft_penalty: float,
    allow_global_fallback: bool,
    calibrated_inapplicable_prob: float,
) -> tuple[list[SequenceMetrics], list[StepMetrics]]:
    """Score next-action predictions and optional PPDDL filtering metrics."""
    # Keep the historical vocabulary for the original metrics.  It is based on
    # the pruned probability distribution and can omit rare next actions.
    action_vocabulary = {target for target, _prob in global_probs}
    # The corrected applicability metric must consider every known action,
    # independently of whether its probability was pruned from the model.
    action_vocabulary_new = set(action_set)
    sequence_metrics: list[SequenceMetrics] = []
    step_metrics: list[StepMetrics] = []

    for case_id, sequence in sequences.items():
        segments = split_action_segments(sequence, action_set, obs_set)
        log_likelihood = 0.0
        sum_neg_log = 0.0
        sum_prob = 0.0
        calibrated_sum_neg_log = 0.0
        steps = 0
        predicted_disallowed_count = 0
        gold_disallowed_count = 0
        gold_disallowed_new_count = 0
        top_k_hits = {k: 0 for k in top_ks}
        calibrated_top_k_hits = {k: 0 for k in top_ks}
        done_actions: list[str] = []

        for index in range(len(segments) - 1):
            current_action, trailing_obs, step_index = segments[index]
            next_action, _next_obs, _next_step = segments[index + 1]
            current_name = current_action[0]
            next_target = next_action[0]
            obs_chunk = build_active_observation_context(
                segments,
                index,
                obs_window,
                overwrite_predicates,
                groundings,
            )
            distribution = lookup_distribution(
                model,
                current_name,
                obs_chunk,
                dfg_probs,
                action_obs_probs,
                global_probs,
                allow_global_fallback,
            )

            if use_ppddl_filter and ppddl_preconditions:
                active_context = set(obs_chunk)
                applicable = applicable_actions(
                    ppddl_preconditions,
                    action_vocabulary,
                    active_context,
                    [action[0][0] for action in segments[: index + 1]],
                    current_action,
                )
                applicable_new = applicable_actions(
                    ppddl_preconditions,
                    action_vocabulary_new,
                    active_context,
                    [action[0][0] for action in segments[: index + 1]],
                    current_action,
                )
                if ppddl_filter_mode == "soft":
                    distribution = reweight_distribution_by_applicability(
                        distribution,
                        applicable,
                        ppddl_soft_penalty,
                    )
                else:
                    distribution = filter_distribution_by_applicability(distribution, applicable)
            elif ppddl_preconditions:
                active_context = set(obs_chunk)
                applicable = applicable_actions(
                    ppddl_preconditions,
                    action_vocabulary,
                    active_context,
                    [action[0][0] for action in segments[: index + 1]],
                    current_action,
                )
                applicable_new = applicable_actions(
                    ppddl_preconditions,
                    action_vocabulary_new,
                    active_context,
                    [action[0][0] for action in segments[: index + 1]],
                    current_action,
                )
            else:
                applicable = None
                applicable_new = None

            calibrated_distribution = calibrate_distribution_for_applicability(
                distribution,
                applicable,
                calibrated_inapplicable_prob,
            )

            prob_lookup = dict(distribution)
            probability = max(prob_lookup.get(next_target, epsilon), epsilon)
            log_prob = math.log(probability)
            log_likelihood += log_prob
            sum_neg_log += -log_prob
            sum_prob += probability
            steps += 1

            calibrated_prob_lookup = dict(calibrated_distribution)
            calibrated_probability = max(
                calibrated_prob_lookup.get(next_target, epsilon),
                epsilon,
            )
            calibrated_log_prob = math.log(calibrated_probability)
            calibrated_sum_neg_log += -calibrated_log_prob

            rank = rank_next_action(distribution, next_target)
            calibrated_rank = rank_next_action(calibrated_distribution, next_target)
            step_hits: dict[int, bool] = {}
            calibrated_step_hits: dict[int, bool] = {}
            for k in top_ks:
                hit = rank is not None and rank <= k
                step_hits[k] = hit
                if hit:
                    top_k_hits[k] += 1
                calibrated_hit = calibrated_rank is not None and calibrated_rank <= k
                calibrated_step_hits[k] = calibrated_hit
                if calibrated_hit:
                    calibrated_top_k_hits[k] += 1

            predicted_action = distribution[0][0] if distribution else ""
            predicted_disallowed = (
                bool(applicable is not None)
                and bool(predicted_action)
                and predicted_action not in applicable
            )
            gold_disallowed = bool(applicable is not None) and next_target not in applicable
            gold_disallowed_new = (
                bool(applicable_new is not None)
                and next_target not in applicable_new
            )
            if predicted_disallowed:
                predicted_disallowed_count += 1
            if gold_disallowed:
                gold_disallowed_count += 1
            if gold_disallowed_new:
                gold_disallowed_new_count += 1

            step_metrics.append(
                StepMetrics(
                    case_id=case_id,
                    step_index=step_index,
                    current_action=current_name,
                    next_action=next_target,
                    probability=probability,
                    rank=rank,
                    predicted_action=predicted_action,
                    predicted_disallowed=predicted_disallowed,
                    gold_disallowed=gold_disallowed,
                    gold_disallowed_new=gold_disallowed_new,
                    top_k_hits=step_hits,
                    calibrated_probability=calibrated_probability,
                    calibrated_rank=calibrated_rank,
                    calibrated_top_k_hits=calibrated_step_hits,
                )
            )
            done_actions.append(current_name)

        avg_neg_log_prob = sum_neg_log / steps if steps else 0.0
        calibrated_avg_neg_log_prob = calibrated_sum_neg_log / steps if steps else 0.0
        mean_next_prob = sum_prob / steps if steps else 0.0
        predicted_disallowed_rate = predicted_disallowed_count / steps if steps else 0.0
        gold_disallowed_rate = gold_disallowed_count / steps if steps else 0.0
        gold_disallowed_new_rate = (
            gold_disallowed_new_count / steps if steps else 0.0
        )
        top_k_accuracy = {k: (top_k_hits[k] / steps if steps else 0.0) for k in top_ks}
        calibrated_top_k_accuracy = {
            k: (calibrated_top_k_hits[k] / steps if steps else 0.0)
            for k in top_ks
        }
        sequence_metrics.append(
            SequenceMetrics(
                case_id=case_id,
                steps=steps,
                skipped_steps=0,
                log_likelihood=log_likelihood,
                avg_neg_log_prob=avg_neg_log_prob,
                mean_next_prob=mean_next_prob,
                predicted_disallowed_rate=predicted_disallowed_rate,
                gold_disallowed_rate=gold_disallowed_rate,
                gold_disallowed_new_rate=gold_disallowed_new_rate,
                top_k_accuracy=top_k_accuracy,
                calibrated_avg_neg_log_prob=calibrated_avg_neg_log_prob,
                calibrated_top_k_accuracy=calibrated_top_k_accuracy,
            )
        )

    return sequence_metrics, step_metrics


def write_sequence_metrics_csv(
    metrics: list[SequenceMetrics],
    output_csv: Path,
    top_ks: list[int],
) -> None:
    fields = [
        "case_id",
        "steps",
        "skipped_steps",
        "log_likelihood",
        "avg_neg_log_prob",
        "calibrated_avg_neg_log_prob",
        "mean_next_prob",
        "predicted_disallowed_rate",
        "gold_disallowed_rate",
        "gold_disallowed_new_rate",
    ]
    fields.extend([f"top_{k}_acc" for k in top_ks])
    fields.extend([f"calibrated_top_{k}_acc" for k in top_ks])
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in metrics:
            row = {
                "case_id": item.case_id,
                "steps": item.steps,
                "skipped_steps": item.skipped_steps,
                "log_likelihood": f"{item.log_likelihood:.6f}",
                "avg_neg_log_prob": f"{item.avg_neg_log_prob:.6f}",
                "calibrated_avg_neg_log_prob": f"{item.calibrated_avg_neg_log_prob:.6f}",
                "mean_next_prob": f"{item.mean_next_prob:.6f}",
                "predicted_disallowed_rate": f"{item.predicted_disallowed_rate:.6f}",
                "gold_disallowed_rate": f"{item.gold_disallowed_rate:.6f}",
                "gold_disallowed_new_rate": f"{item.gold_disallowed_new_rate:.6f}",
            }
            for k in top_ks:
                row[f"top_{k}_acc"] = f"{item.top_k_accuracy[k]:.6f}"
                row[f"calibrated_top_{k}_acc"] = (
                    f"{item.calibrated_top_k_accuracy[k]:.6f}"
                )
            writer.writerow(row)


def write_step_metrics_csv(
    metrics: list[StepMetrics],
    output_csv: Path,
    top_ks: list[int],
) -> None:
    fields = [
        "case_id",
        "step_index",
        "current_action",
        "next_action",
        "probability",
        "calibrated_probability",
        "rank",
        "calibrated_rank",
        "predicted_action",
        "predicted_disallowed",
        "gold_disallowed",
        "gold_disallowed_new",
    ]
    fields.extend([f"top_{k}_hit" for k in top_ks])
    fields.extend([f"calibrated_top_{k}_hit" for k in top_ks])
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in metrics:
            row = {
                "case_id": item.case_id,
                "step_index": item.step_index,
                "current_action": item.current_action,
                "next_action": item.next_action,
                "probability": f"{item.probability:.6f}",
                "calibrated_probability": f"{item.calibrated_probability:.6f}",
                "rank": item.rank if item.rank is not None else "",
                "calibrated_rank": item.calibrated_rank if item.calibrated_rank is not None else "",
                "predicted_action": item.predicted_action,
                "predicted_disallowed": str(item.predicted_disallowed),
                "gold_disallowed": str(item.gold_disallowed),
                "gold_disallowed_new": str(item.gold_disallowed_new),
            }
            for k in top_ks:
                row[f"top_{k}_hit"] = str(item.top_k_hits[k])
                row[f"calibrated_top_{k}_hit"] = str(item.calibrated_top_k_hits[k])
            writer.writerow(row)


def parse_top_ks(raw: str) -> list[int]:
    values = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    return sorted(set(values))


def parse_args() -> argparse.Namespace:
    """Parse standalone action-predictor evaluation options."""
    parser = argparse.ArgumentParser(
        description="Learn and evaluate action-transition predictors.",
    )
    parser.add_argument("--train-sequences", type=Path, required=True)
    parser.add_argument("--test-sequences", type=Path, required=True)
    parser.add_argument(
        "--classification",
        type=Path,
        default=DEFAULT_CLASSIFICATION_PATH,
    )
    parser.add_argument(
        "--templates",
        type=Path,
        default=DEFAULT_TEMPLATES_PATH,
    )
    parser.add_argument("--predicate-key", type=str, default="merged")
    parser.add_argument(
        "--model",
        type=str,
        choices=["dfg", "action_obs"],
        required=True,
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=1e-9)
    parser.add_argument("--min-edge-fraction", type=float, default=0.0)
    parser.add_argument("--min-prob", type=float, default=0.0)
    parser.add_argument(
        "--allow-global-fallback",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "When a current action has no learned outgoing distribution, back off "
            "to the global next-action prior instead of penalizing with epsilon."
        ),
    )
    parser.add_argument("--top-k", type=str, default="1,3,5")
    parser.add_argument("--obs-window", type=int, default=3)
    parser.add_argument("--overwrite-predicates", type=str, default="")
    parser.add_argument("--ppddl-domain", type=Path, default=None)
    parser.add_argument(
        "--calibrated-inapplicable-prob",
        type=float,
        default=1e-9,
        help=(
            "Probability floor assigned to inapplicable next actions for the "
            "additional calibrated action metrics."
        ),
    )
    parser.add_argument(
        "--use-ppddl-filter",
        action="store_true",
        help="Require PPDDL precondition satisfaction when scoring next actions.",
    )
    parser.add_argument(
        "--ppddl-filter-mode",
        choices=["hard", "soft"],
        default="hard",
        help="Apply PPDDL as a hard action filter or a soft probability penalty.",
    )
    parser.add_argument(
        "--ppddl-soft-penalty",
        type=float,
        default=0.2,
        help="Penalty multiplier for inapplicable actions when using soft PPDDL filtering.",
    )
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--per-step-csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Train, score, and write action-prediction metrics."""
    args = parse_args()
    classification = load_classification(args.classification)
    template_groundings = load_template_groundings(args.templates)
    action_set = set(classification.get("action", []))
    obs_set = set(classification.get("observation", []))

    train_sequences = load_sequences(args.train_sequences, args.predicate_key)
    test_sequences = load_sequences(args.test_sequences, args.predicate_key)
    obs_window = None if args.obs_window < 0 else args.obs_window
    overwrite_predicates = parse_overwrite_predicates(args.overwrite_predicates)

    dfg_counts, action_obs_counts, global_counts = build_counts(
        train_sequences,
        action_set,
        obs_set,
        template_groundings,
        obs_window,
        overwrite_predicates,
    )
    dfg_probs = {
        action_name: prune_distribution_by_probability(
            smoothed_distribution(
                prune_counts_by_fraction(counts, args.min_edge_fraction),
                args.alpha,
            ),
            args.min_prob,
        )
        for action_name, counts in dfg_counts.items()
    }
    action_obs_probs = {
        key: prune_distribution_by_probability(
            smoothed_distribution(
                prune_counts_by_fraction(counts, args.min_edge_fraction),
                args.alpha,
            ),
            args.min_prob,
        )
        for key, counts in action_obs_counts.items()
    }
    global_probs = prune_distribution_by_probability(
        smoothed_distribution(
            prune_counts_by_fraction(global_counts, args.min_edge_fraction),
            args.alpha,
        ),
        args.min_prob,
    )

    ppddl_preconditions = {}
    if args.use_ppddl_filter:
        if args.ppddl_domain is None:
            raise ValueError("--use-ppddl-filter requires --ppddl-domain")
        ppddl_preconditions = build_ppddl_precondition_map(args.ppddl_domain)

    top_ks = parse_top_ks(args.top_k)

    sequence_metrics, step_metrics = score_sequences(
        test_sequences,
        action_set,
        obs_set,
        template_groundings,
        dfg_probs,
        action_obs_probs,
        global_probs,
        args.model,
        args.epsilon,
        top_ks,
        obs_window,
        overwrite_predicates,
        ppddl_preconditions,
        args.use_ppddl_filter,
        args.ppddl_filter_mode,
        args.ppddl_soft_penalty,
        args.allow_global_fallback,
        args.calibrated_inapplicable_prob,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_sequence_metrics_csv(sequence_metrics, args.output_csv, top_ks)
    if args.per_step_csv is not None:
        args.per_step_csv.parent.mkdir(parents=True, exist_ok=True)
        write_step_metrics_csv(step_metrics, args.per_step_csv, top_ks)

    print(f"Model: {args.model}")
    print(f"PPDDL filter: {args.use_ppddl_filter}")
    if args.use_ppddl_filter:
        print(f"PPDDL filter mode: {args.ppddl_filter_mode}")
        if args.ppddl_filter_mode == "soft":
            print(f"PPDDL soft penalty: {args.ppddl_soft_penalty}")
    print(f"Train cases: {len(train_sequences)}")
    print(f"Test cases:  {len(test_sequences)}")
    print(f"Wrote sequence metrics: {args.output_csv}")
    if args.per_step_csv is not None:
        print(f"Wrote step metrics:     {args.per_step_csv}")


if __name__ == "__main__":
    main()
