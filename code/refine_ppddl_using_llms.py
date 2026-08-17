"""Refine PPDDL preconditions or effects with Anthropic models.

Candidate edits are checked against held-out sequence contexts using the
shared PPDDL runtime before an edit is accepted.
"""

import argparse
import math
import os
import random
import re
import json
import time
from pathlib import Path
from collections import Counter
import anthropic

import load_and_evaluate_ppddl_obs_actions as evaluator
import ppddl_runtime as runtime


PROMPT_PRECONDITIONS_ONLY = """Refine the `(:precondition ...)`  for action `{ACTION_NAME}`.
Current Block:
```lisp
{CURRENT_ACTION_BLOCK}
```
Available Predicates:
{PREDICATE_TEMPLATES}

Success Cases (Must evaluate to true):
{SUCCESS_CONTEXTS_LIST}

Fail Cases (Must evaluate to true):
{FAILURE_CONTEXTS_LIST}

Instructions:
1. Rewrite `:precondition` to cover both Success and Fail cases logically and medically.
2. Do NOT change effects, probabilities, predicate names, or variable names.
3. Output ONLY the updated `(:precondition ...)` block in LISP syntax. Do NOT output the `(:action ...)` wrapper or any `(:effect ...)` block.
"""

def parse_args():
    parser = argparse.ArgumentParser(description="Iteratively refine a PPDDL domain using Claude.")
    parser.add_argument("--domain", required=True, help="Path to initial PPDDL domain file.")
    parser.add_argument("--sequences", required=True, help="Path to aligned sequences JSON.")
    parser.add_argument("--templates", required=True, help="Path to predicate templates text file.")
    parser.add_argument(
        "--evaluation-templates",
        type=Path,
        default=None,
        help=(
            "Path to predicate groundings JSON used for observation-mode evaluation. "
            "Defaults to the standard template groundings file."
        ),
    )
    parser.add_argument("--output", required=True, help="Path to save refined PPDDL domain.")
    parser.add_argument("--refine-effects", action="store_true", help="Refine effects/probabilities.")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation fraction (default 0.1).")
    parser.add_argument("--attempts", type=int, default=3, help="Max LLM attempts per failing action.")
    parser.add_argument("--model", default="claude-sonnet-4-6", help="Claude model to use.")
    parser.add_argument("--api-key-file", type=Path, default=None, help="Path to a file containing the Anthropic API key.")
    parser.add_argument("--target-action", default=None, help="Specific action to optimize (for testing).")
    parser.add_argument("--max-degradation", type=float, default=1.0, help="Maximum allowed increase in avg_neg_log_prob to accept a robust precondition (default 1.0).")
    parser.add_argument("--obs-window", type=int, default=3, help="Number of prior actions to look backward for LLM context generation (default 3).")
    parser.add_argument(
        "--overwrite-predicates",
        type=str,
        default="",
        help=(
            "Comma-separated observation predicates whose older grounded values "
            "are forgotten when newer values appear within the active context."
        ),
    )
    parser.add_argument(
        "--prompt-preconditions-only",
        action="store_true",
        help="Pass only the current :precondition block to the LLM to save tokens.",
    )
    parser.add_argument(
        "--api-max-retries",
        type=int,
        default=5,
        help="Maximum retries for transient Anthropic API failures such as overloads.",
    )
    parser.add_argument(
        "--api-backoff-seconds",
        type=float,
        default=2.0,
        help="Base backoff in seconds for Anthropic API retries.",
    )
    return parser.parse_args()

def split_sequence_into_action_segments(
    sequence: list[tuple[str, tuple[str, ...]]],
    action_names: set[str],
) -> list[tuple[tuple[str, tuple[str, ...]], list[tuple[str, tuple[str, ...]]]]]:
    """Split each sequence into actions and their trailing observations."""
    segments: list[tuple[tuple[str, tuple[str, ...]], list[tuple[str, tuple[str, ...]]]]] = []
    current_action: tuple[str, tuple[str, ...]] | None = None
    trailing_obs: list[tuple[str, tuple[str, ...]]] = []
    for predicate in sequence:
        name, _args = predicate
        if name in action_names:
            if current_action is not None:
                segments.append((current_action, trailing_obs))
            current_action = predicate
            trailing_obs = []
        elif current_action is not None:
            trailing_obs.append(predicate)
    if current_action is not None:
        segments.append((current_action, trailing_obs))
    return segments


def merge_context_observations(
    chunks: list[list[tuple[str, tuple[str, ...]]]],
    overwrite_predicates: set[str],
    template_groundings: dict[str, dict[str, list[str]]],
) -> set[tuple[str, tuple[str, ...]]]:
    """Build a flattened refinement context with overwrite handling."""
    active: set[tuple[str, tuple[str, ...]]] = set()
    latest_by_predicate: dict[str, tuple[str, tuple[str, ...]]] = {}
    for chunk in chunks:
        for observation in chunk:
            for atom in evaluator.observation_to_atoms(observation, template_groundings):
                obs_name, _obs_args = atom
                if obs_name in overwrite_predicates:
                    previous = latest_by_predicate.get(obs_name)
                    if previous is not None:
                        active.discard(previous)
                    latest_by_predicate[obs_name] = atom
                active.add(atom)
    return active


def build_segment_state(
    segments: list[tuple[tuple[str, tuple[str, ...]], list[tuple[str, tuple[str, ...]]]]],
    segment_index: int,
    obs_window: int | None,
    overwrite_predicates: set[str],
    template_groundings: dict[str, dict[str, list[str]]],
) -> set[tuple[str, tuple[str, ...]]]:
    start = 0 if obs_window is None else max(0, segment_index - obs_window)
    prior_chunks = [chunk for _action, chunk in segments[start:segment_index]]
    state = merge_context_observations(prior_chunks, overwrite_predicates, template_groundings)
    for prior_action, _chunk in segments[:segment_index]:
        state.add((f"done_{prior_action[0]}", ()))
    return state


def build_refinement_precondition_state(
    state: set[tuple[str, tuple[str, ...]]],
    current_action: str,
    current_args: tuple[str, ...],
) -> set[tuple[str, tuple[str, ...]]]:
    """Build a precondition state for refinement-time checks.

    Unlike the evaluator's runtime helper, the observation facts in *state*
    are already flattened to PPDDL atom form and no longer contain patient_id,
    so they must not be stripped again.
    """
    prec_state = set(state)
    prec_state.add(("at", (current_action,)))
    stripped = current_args[1:] if current_args else current_args
    prec_state.add((current_action, stripped))
    return prec_state


def collect_action_contexts(
    domain_path: str,
    sequences: dict,
    template_groundings: dict[str, dict[str, list[str]]],
    obs_window: int = 3,
    overwrite_predicates: set[str] | None = None,
    predicate_key: str = "merged",
) -> tuple:
    """Collect successful and failing precondition contexts by action."""
    domain_content = runtime.load_ppddl_domain(Path(domain_path))
    action_specs = runtime.find_action_specs(domain_content)
    action_names = {spec.name for spec in action_specs}
    precondition_map = runtime.build_precondition_map(action_specs)
    overwrite_predicates = overwrite_predicates or set()
    
    contexts = {name: {"success": [], "failure": []} for name in action_names}
    
    for case_id, record in sequences.items():
        if predicate_key not in record:
            continue
        sequence = [runtime.parse_grounded_predicate(p) for p in record[predicate_key]]
        segments = split_sequence_into_action_segments(sequence, action_names)

        for segment_index, (action, _trailing_obs) in enumerate(segments):
            current_name, current_args = action
            state = build_segment_state(
                segments,
                segment_index,
                obs_window,
                overwrite_predicates,
                template_groundings,
            )
            if current_name in precondition_map:
                prec_state = build_refinement_precondition_state(
                    state,
                    current_name,
                    tuple(current_args),
                )
                context_strs = sorted([f"{p[0]}({', '.join(p[1])})" if p[1] else p[0] for p in prec_state])
                context_str = ", ".join(context_strs)
                
                if runtime.eval_precondition_existential(precondition_map[current_name], prec_state):
                    contexts[current_name]["success"].append(context_str)
                else:
                    contexts[current_name]["failure"].append(context_str)
            
    return domain_content, action_specs, contexts

def find_action_block(text: str, action_name: str) -> tuple[int, int]:
    pattern = re.compile(r'\(\s*:action\s+' + re.escape(action_name) + r'\b')
    match = pattern.search(text)
    if not match:
        return -1, -1
    start_idx = match.start()
    
    open_count = 0
    for i in range(start_idx, len(text)):
        if text[i] == '(':
            open_count += 1
        elif text[i] == ')':
            open_count -= 1
            if open_count == 0:
                return start_idx, i + 1
    return -1, -1

def replace_action_block(text: str, action_name: str, new_block: str) -> str:
    start, end = find_action_block(text, action_name)
    if start == -1:
        return text
    return text[:start] + new_block + text[end:]

def compute_precondition_satisfaction(
    parsed_sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    actions: list[runtime.ActionSpec],
    template_groundings: dict[str, dict[str, list[str]]],
    obs_window: int | None,
    overwrite_predicates: set[str],
) -> float:
    action_names = {action.name for action in actions}
    precondition_map = runtime.build_precondition_map(actions)

    satisfied = 0
    total = 0
    for sequence in parsed_sequences.values():
        segments = split_sequence_into_action_segments(sequence, action_names)
        for segment_index, (action, _trailing_obs) in enumerate(segments):
            current_name, current_args = action
            state = build_segment_state(
                segments,
                segment_index,
                obs_window,
                overwrite_predicates,
                template_groundings,
            )
            if current_name in precondition_map:
                prec_state = build_refinement_precondition_state(
                    state,
                    current_name,
                    current_args,
                )
                if runtime.eval_precondition_existential(
                    precondition_map[current_name],
                    prec_state,
                ):
                    satisfied += 1
                total += 1

    return satisfied / total if total > 0 else 0.0


def flatten_observations(
    observations: list[tuple[str, tuple[str, ...]]],
    template_groundings: dict[str, dict[str, list[str]]],
) -> frozenset[tuple[str, tuple[str, ...]]]:
    """Convert sequence observations into the atom representation used by PPDDL."""
    return frozenset(
        atom
        for observation in observations
        for atom in evaluator.observation_to_atoms(observation, template_groundings)
    )


def score_observation_sequences(
    parsed_sequences: dict[str, list[tuple[str, tuple[str, ...]]]],
    actions: list[runtime.ActionSpec],
    transitions: runtime.TransitionTables,
    template_groundings: dict[str, dict[str, list[str]]],
    epsilon: float = 1e-9,
) -> float:
    """Score PPDDL observation outcomes without invoking the legacy evaluator.

    Refinement only needs observation negative log-likelihood.  This scorer
    follows the shared runtime semantics: the current action queries its
    transition distribution using the state accumulated before that action;
    its trailing observations are then compared with the sampled outcome and
    added to the state for the next action.
    """
    action_names = {action.name for action in actions}
    total_negative_log_likelihood = 0.0
    total_steps = 0

    for sequence in parsed_sequences.values():
        segments = split_sequence_into_action_segments(sequence, action_names)
        state: set[tuple[str, tuple[str, ...]]] = set()

        # Preserve any leading observations before the first recognized action.
        if segments:
            first_action_index = sequence.index(segments[0][0])
            state.update(flatten_observations(sequence[:first_action_index], template_groundings))

        for index, (current_action, trailing_observations) in enumerate(segments[:-1]):
            current_name, current_args = current_action
            observed = flatten_observations(trailing_observations, template_groundings)
            distribution = runtime.lookup_distribution(
                transitions,
                current_name,
                current_args,
                state,
            )
            probability = max(dict(distribution).get(observed, 0.0), epsilon)
            total_negative_log_likelihood += -math.log(probability)
            total_steps += 1

            state.update(observed)
            state.add((f"done_{current_name}", ()))

    return total_negative_log_likelihood / total_steps if total_steps else 0.0


def evaluate_domain_text(
    domain_text: str,
    sequences: dict,
    template_groundings: dict[str, dict[str, list[str]]],
    obs_window: int | None,
    overwrite_predicates: set[str],
    predicate_key: str = "merged",
) -> tuple[float, float]:
    parsed_domain = runtime.parse_sexpr(runtime.tokenize_ppddl(domain_text))
    domain_tree = parsed_domain[0] if len(parsed_domain) == 1 else parsed_domain
    actions = runtime.find_action_specs(domain_tree)
    transitions = runtime.build_transition_tables(actions, mode="observation")
    
    parsed_sequences = {}
    for case_id, record in sequences.items():
        if predicate_key in record:
            parsed_sequences[case_id] = [runtime.parse_grounded_predicate(p) for p in record[predicate_key]]

    average_negative_log_likelihood = score_observation_sequences(
        parsed_sequences,
        actions,
        transitions,
        template_groundings,
    )
    total_prec_sat = compute_precondition_satisfaction(
        parsed_sequences,
        actions,
        template_groundings=template_groundings,
        obs_window=obs_window,
        overwrite_predicates=overwrite_predicates,
    )
    return average_negative_log_likelihood, total_prec_sat

def extract_subblock(text: str, keyword: str) -> tuple[int, int]:
    pattern = re.compile(r':' + re.escape(keyword) + r'\s*\(')
    match = pattern.search(text)
    if not match:
        return -1, -1
    start_idx = match.start()
    paren_start = match.end() - 1
    
    open_count = 0
    for i in range(paren_start, len(text)):
        if text[i] == '(':
            open_count += 1
        elif text[i] == ')':
            open_count -= 1
            if open_count == 0:
                return start_idx, i + 1
    return -1, -1

def extract_llm_action_block(llm_output: str) -> str:
    pattern = re.compile(r'\(\s*:action\b')
    match = pattern.search(llm_output)
    if not match:
        return ""
    start_idx = match.start()
    open_count = 0
    for i in range(start_idx, len(llm_output)):
        if llm_output[i] == '(':
            open_count += 1
        elif llm_output[i] == ')':
            open_count -= 1
            if open_count == 0:
                return llm_output[start_idx:i+1]
    return ""

def extract_llm_precondition_block(llm_output: str) -> str:
    start, end = extract_subblock(llm_output, "precondition")
    if start == -1:
        return ""
    return llm_output[start:end]


def extract_parameter_variables(parameters: object) -> set[str]:
    variables: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, str):
            if node.startswith("?"):
                variables.add(node)
            return
        if isinstance(node, list):
            for child in node:
                walk(child)

    walk(parameters)
    return variables


def extract_precondition_variables(condition: object) -> set[str]:
    variables: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, str):
            if node.startswith("?"):
                variables.add(node)
            return
        if isinstance(node, list):
            for child in node:
                walk(child)

    walk(condition)
    return variables


def validate_precondition_block(
    precondition_block: str,
    declared_variables: set[str],
) -> tuple[bool, str]:
    """Validate syntax and variable declarations in an LLM block."""
    try:
        parsed = runtime.parse_sexpr(runtime.tokenize_ppddl(precondition_block))
    except Exception as exc:
        return False, f"parse error: {exc}"

    if len(parsed) != 2 or parsed[0] != ":precondition":
        return False, "output is not a single (:precondition ...) block"

    condition = parsed[1]
    used_variables = extract_precondition_variables(condition)
    undeclared = sorted(used_variables - declared_variables)
    if undeclared:
        return False, f"undeclared variables used: {', '.join(undeclared)}"

    return True, ""


def request_llm_with_retries(
    client: anthropic.Anthropic,
    model: str,
    prompt: str,
    max_retries: int,
    backoff_seconds: float,
):
    """Call Anthropic and retry transient failures with backoff."""
    attempt = 0
    while True:
        try:
            return client.messages.create(
                model=model,
                max_tokens=10000,
                messages=[{"role": "user", "content": prompt}],
            )
        except:
            attempt += 1
            if attempt > max_retries:
                raise
            wait_time = backoff_seconds * (2 ** (attempt - 1))
            print(
                f"    Anthropic API transient error. "
                f"Retrying in {wait_time:.1f}s..."
            )
            time.sleep(wait_time)

def main():
    """Refine eligible action blocks and write the best domain."""
    args = parse_args()
    print(f"Loading domain: {args.domain}")
    print(f"Loading sequences: {args.sequences}")
    
    with open(args.templates, "r") as f:
        predicate_templates_text = f.read()

    evaluation_templates_path = (
        args.evaluation_templates
        or Path("predicate_templates/appendectomy/template_groundings_dict.json")
    )
    template_groundings = evaluator.load_groundings(evaluation_templates_path)
    overwrite_predicates = {
        item.strip()
        for item in args.overwrite_predicates.split(",")
        if item.strip()
    }
    obs_window = None if args.obs_window < 0 else args.obs_window

    with open(args.sequences, "r") as f:
        data = json.load(f)

    with open(args.domain, "r") as f:
        domain_text = f.read()

    case_ids = list(data.keys())
    random.seed(42)  # For reproducible train/val splits
    random.shuffle(case_ids)
    split_idx = int(len(case_ids) * (1 - args.val_split))
    train_ids = case_ids[:split_idx]
    val_ids = case_ids[split_idx:]
    
    train_sequences = {k: data[k] for k in train_ids}
    val_sequences = {k: data[k] for k in val_ids}
    print(f"Splitting data: {len(train_ids)} train cases, {len(val_ids)} val cases")

    _, action_specs, contexts = collect_action_contexts(
        args.domain,
        train_sequences,
        template_groundings=template_groundings,
        obs_window=obs_window,
        overwrite_predicates=overwrite_predicates,
    )
    
    best_domain_text = domain_text
    best_val_score, best_prec_sat = evaluate_domain_text(
        best_domain_text,
        val_sequences,
        template_groundings=template_groundings,
        obs_window=obs_window,
        overwrite_predicates=overwrite_predicates,
    )
    print(f"Initial Validation Score (avg_neg_log_prob): {best_val_score:.6f} | Prec Sat: {best_prec_sat:.6f}")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        key_path = args.api_key_file or Path("api_key")
        try:
            with key_path.open("r", encoding="utf-8") as f:
                api_key = f.read().strip()
        except Exception:
            pass
    client = anthropic.Anthropic(api_key=api_key)

    # Calculate sequence coverage and sort action_specs
    coverage_data = []
    for spec in action_specs:
        s_count = len(contexts[spec.name]["success"])
        f_count = len(contexts[spec.name]["failure"])
        total = s_count + f_count
        coverage = s_count / total if total > 0 else 1.0
        coverage_data.append((coverage, total, spec))
        
    sorted_specs = [spec for _, _, spec in sorted(coverage_data, key=lambda x: (x[0], -x[1]))]

    for spec in sorted_specs:
        if args.target_action and spec.name != args.target_action:
            continue
            
        s_count = len(contexts[spec.name]["success"])
        f_count = len(contexts[spec.name]["failure"])
        
        if f_count == 0:
            continue
            
        print(f"\nOptimizing Action '{spec.name}': {s_count} successes, {f_count} failures")
        
        success_counter = Counter(contexts[spec.name]["success"])
        failure_counter = Counter(contexts[spec.name]["failure"])
        
        top_successes = [k for k, _ in success_counter.most_common(3)]
        top_failures = [k for k, _ in failure_counter.most_common(5)]
        
        success_str = "\n".join(f"- {s}" for s in top_successes) if top_successes else "None"
        failure_str = "\n".join(f"- {f}" for f in top_failures)

        start, end = find_action_block(best_domain_text, spec.name)
        if start == -1:
            print(f"Warning: Could not find domain block for {spec.name}. Skipping.")
            continue
            
        current_action_block = best_domain_text[start:end]

        if not args.refine_effects:
            p_start, p_end = extract_subblock(current_action_block, "parameters")
            pr_start, pr_end = extract_subblock(current_action_block, "precondition")
            param_str = current_action_block[p_start:p_end] if p_start != -1 else ""
            prec_str = current_action_block[pr_start:pr_end] if pr_start != -1 else ""
            if args.prompt_preconditions_only:
                prompt_context_block = prec_str
            else:
                prompt_context_block = f"(:action {spec.name}\n  {param_str}\n  {prec_str}\n)"
            declared_variables = extract_parameter_variables(spec.parameters)
        else:
            prompt_context_block = current_action_block

        prompt_template = PROMPT_PRECONDITIONS_ONLY
        prompt = prompt_template.format(
            ACTION_NAME=spec.name,
            CURRENT_ACTION_BLOCK=prompt_context_block,
            CURRENT_PRECONDITION_BLOCK=prompt_context_block,
            PREDICATE_TEMPLATES=predicate_templates_text,
            SUCCESS_CONTEXTS_LIST=success_str,
            FAILURE_CONTEXTS_LIST=failure_str
        )

        candidates = []
        for attempt in range(args.attempts):
            print(f"  Attempt {attempt + 1}/{args.attempts}...")
            
            response = request_llm_with_retries(
                client=client,
                model=args.model,
                prompt=prompt,
                max_retries=args.api_max_retries,
                backoff_seconds=args.api_backoff_seconds,
            )
            llm_reply = response.content[0].text
            
            if not args.refine_effects:
                new_prec_block = extract_llm_precondition_block(llm_reply)
                if not new_prec_block:
                    print("    Failed to extract balanced (:precondition ...) block. LLM output was:")
                    print("---")
                    print(llm_reply)
                    print("---")
                    print("    Retrying.")
                    continue

                is_valid, validation_error = validate_precondition_block(
                    new_prec_block,
                    declared_variables,
                )
                if not is_valid:
                    print(f"    Rejected invalid precondition block: {validation_error}")
                    continue
                    
                pr_start, pr_end = extract_subblock(current_action_block, "precondition")
                if pr_start == -1:
                    print("    Warning: original block has no precondition. Cannot splice.")
                    continue
                new_action_block = current_action_block[:pr_start] + new_prec_block + current_action_block[pr_end:]
            else:
                new_action_block = extract_llm_action_block(llm_reply)
                if not new_action_block:
                    print("    Failed to extract balanced (:action ...) block. LLM output was:")
                    print("---")
                    print(llm_reply)
                    print("---")
                    print("    Retrying.")
                    continue
                
            candidate_domain_text = replace_action_block(best_domain_text, spec.name, new_action_block)
            
            try:
                c_score, c_prec_sat = evaluate_domain_text(
                    candidate_domain_text,
                    val_sequences,
                    template_groundings=template_groundings,
                    obs_window=obs_window,
                    overwrite_predicates=overwrite_predicates,
                )
            except Exception as e:
                print(f"    Domain evaluation crashed: {e}")
                continue
                
            print(f"    Candidate Loss: {c_score:.6f} | Prec Sat: {c_prec_sat:.6f}")
            candidates.append({
                "domain_text": candidate_domain_text,
                "loss": c_score,
                "prec_sat": c_prec_sat,
            })
            
        # Acceptance logic
        valid_candidates = []
        for c in candidates:
            if c["loss"] <= best_val_score + args.max_degradation and c["prec_sat"] >= best_prec_sat:
                valid_candidates.append(c)
                
        if valid_candidates:
            # Pick best candidate by primarily maximizing prec_sat, then minimizing loss
            best_cand = max(valid_candidates, key=lambda x: (x["prec_sat"], -x["loss"]))
            if best_cand["prec_sat"] > best_prec_sat or best_cand["loss"] < best_val_score:
                print(f"  [ACCEPT] Improvement found! Best Loss: {best_cand['loss']:.6f} | Prec Sat: {best_cand['prec_sat']:.6f}")
                best_val_score = best_cand["loss"]
                best_prec_sat = best_cand["prec_sat"]
                best_domain_text = best_cand["domain_text"]
            else:
                print(f"  [RETAIN] No strict improvement found. Baseline kept.")
        else:
            print(f"  [REJECT] All 3 attempts severely degraded performance or worsened preconditions. Rolling back to baseline.")
            
    print(f"\nFinal Validation Score (avg_neg_log_prob): {best_val_score:.6f} | Prec Sat: {best_prec_sat:.6f}")
    with open(args.output, "w") as f:
        f.write(best_domain_text)
    print(f"Saved refined domain to {args.output}")

if __name__ == "__main__":
    main()
