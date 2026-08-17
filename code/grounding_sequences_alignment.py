"""Align multiple predicate-grounding runs into a consensus sequence.

Clingo resolves predicate and argument correspondences using
``alignment_rules.lp``; the remaining structural metrics are computed in
Python and written with the aligned output.
"""

import os
import json
import argparse
import re
import clingo
import concurrent.futures
from collections import Counter
from tqdm import tqdm

def parse_predicate(pred_string):
    """Extracts predicate name and arguments. e.g., 'cut(skin)' -> 'cut', ['skin']"""
    match = re.match(r"([a-zA-Z0-9_]+)\((.*)\)", pred_string.strip())
    if not match:
        return pred_string, []
    name = match.group(1)
    args = [arg.strip() for arg in match.group(2).split(',')] if match.group(2) else []
    return name, args

def resolve_arguments(sequences):
    """Groups identical occurrences and runs a majority vote on arguments."""
    argument_tracker = {}
    tokenized_sequences = []
    
    for seq in sequences:
        current_seq_tokens = []
        counts = Counter()
        
        for pred_string in seq:
            name, args = parse_predicate(pred_string)
            counts[name] += 1
            token_id = f"{name}#{counts[name]}"
            current_seq_tokens.append(token_id)
            
            if token_id not in argument_tracker:
                argument_tracker[token_id] = []
            argument_tracker[token_id].append(args)
            
        tokenized_sequences.append(current_seq_tokens)

    resolved_mapping = {}
    for token_id, list_of_arg_lists in argument_tracker.items():
        max_args = max(len(args) for args in list_of_arg_lists) if list_of_arg_lists else 0
        consensus_args = []
        
        for slot_idx in range(max_args):
            slot_values = [args[slot_idx] for args in list_of_arg_lists if slot_idx < len(args)]
            if slot_values:
                winner = Counter(slot_values).most_common(1)[0][0]
                consensus_args.append(winner)
        
        name = token_id.split('#')[0]
        resolved_mapping[token_id] = f"{name}({', '.join(consensus_args)})" if consensus_args else name

    return tokenized_sequences, resolved_mapping

# =============================================================================
# 2. ANSWER SET PROGRAMMING (ASP) INTEGRATION
# =============================================================================

def generate_asp_facts(seq_list):
    """Converts Python token lists into logical ASP facts."""
    facts = []
    for run_id, sequence in enumerate(seq_list, start=1):
        for position, token in enumerate(sequence, start=1):
            facts.append(f'obs({run_id}, {position}, "{token}").')
    return "\n".join(facts)

def solve_asp_consensus(patient_facts, rules_file="alignment_rules.lp", time_limit=None):
    """Loads the external .lp file and runs Clingo."""
    if not os.path.exists(rules_file):
        raise FileNotFoundError(f"Cannot find the ASP logic file: {rules_file}")

    ctl_args = ["--opt-mode=opt", "0"]
    if time_limit is not None and time_limit > 0:
        ctl_args.append(f"--time-limit={time_limit}")
    ctl = clingo.Control(ctl_args)
    ctl.load(rules_file)
    ctl.add("base", [], patient_facts)
    ctl.ground([("base", [])])
    
    optimal_positions = {}
    def on_model(model):
        optimal_positions.clear()
        for symbol in model.symbols(shown=True):
            if symbol.name == "final_position":
                token = symbol.arguments[0].string
                position = symbol.arguments[1].number
                optimal_positions[token] = position

    ctl.solve(on_model=on_model)
    return sorted(optimal_positions.keys(), key=lambda t: optimal_positions[t])



def calculate_edit_distance(run_tokens, consensus_tokens):
    """Levenshtein distance for lists."""
    m, n = len(run_tokens), len(consensus_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
        
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if run_tokens[i - 1] == consensus_tokens[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]

def calculate_structural_metrics(run_tokens, consensus_tokens):
    """Calculates Jaccard, Kendall Tau, and Mean Absolute Positional Error."""
    set_run, set_cons = set(run_tokens), set(consensus_tokens)
    intersection = set_run.intersection(set_cons)
    union = set_run.union(set_cons)
    
    jaccard_dist = 1.0 - (len(intersection) / len(union)) if union else 0.0
    
    run_shared = [t for t in run_tokens if t in intersection]
    cons_shared = [t for t in consensus_tokens if t in intersection]
    
    n = len(intersection)
    discordant_pairs = total_pos_error = 0
    
    if n > 0:
        for i in range(n):
            token_a = run_shared[i]
            total_pos_error += abs(run_tokens.index(token_a) - consensus_tokens.index(token_a))
            for j in range(i + 1, n):
                if cons_shared.index(token_a) > cons_shared.index(run_shared[j]):
                    discordant_pairs += 1
                    
        total_possible_pairs = (n * (n - 1)) / 2
        kendall_dist = discordant_pairs / total_possible_pairs if total_possible_pairs > 0 else 0.0
        mae_pos = total_pos_error / n
    else:
        kendall_dist = mae_pos = 0.0
        
    return {"jaccard": round(jaccard_dist, 4), "kendall": round(kendall_dist, 4), "mae_pos": round(mae_pos, 4)}

def calculate_argument_error(raw_run_sequence, tokenized_run, resolved_mapping):
    total_args, mismatched_args = 0, 0
    for idx, token in enumerate(tokenized_run):
        if token in resolved_mapping:
            run_args = parse_predicate(raw_run_sequence[idx])[1]
            cons_args = parse_predicate(resolved_mapping[token])[1]
            for i in range(max(len(run_args), len(cons_args))):
                total_args += 1
                r_arg = run_args[i] if i < len(run_args) else None
                c_arg = cons_args[i] if i < len(cons_args) else None
                if r_arg != c_arg: mismatched_args += 1
    return round(mismatched_args / total_args, 4) if total_args > 0 else 0.0



def process_patient(patient_id, seq_list, rules_file="alignment_rules.lp", time_limit=None):
    """Processes a single patient: resolves, sequences via ASP, and evaluates."""
    # 1. Prepare Data
    tokenized_seqs, resolved_mapping = resolve_arguments(seq_list)
    
    # 2. Filter out hallucinated tokens (must appear in majority of runs)
    majority_threshold = len(seq_list) / 2
    token_counts = Counter(tok for seq in tokenized_seqs for tok in seq)
    consensus_universe = {tok for tok, count in token_counts.items() if count > majority_threshold}
    
    filtered_tokenized_seqs = [[t for t in seq if t in consensus_universe] for seq in tokenized_seqs]
    
    # 3. ASP Sequencing
    patient_facts = generate_asp_facts(filtered_tokenized_seqs)
    ordered_tokens = solve_asp_consensus(patient_facts, rules_file=rules_file, time_limit=time_limit)
    final_consensus = [resolved_mapping[t] for t in ordered_tokens]
    
    # 4. Evaluate Runs
    report = []
    for i, tokenized_run in enumerate(tokenized_seqs):
        metrics = calculate_structural_metrics(tokenized_run, ordered_tokens)
        metrics["edit_dist"] = calculate_edit_distance(tokenized_run, ordered_tokens)
        metrics["arg_error"] = calculate_argument_error(seq_list[i], tokenized_run, resolved_mapping)
        metrics["stutter"] = round(max(0, len(tokenized_run) - len(ordered_tokens)) / max(1, len(ordered_tokens)), 4)
        report.append(metrics)
        
    averages = {k: round(sum(r[k] for r in report) / len(report), 4) for k in report[0].keys()}
    
    return final_consensus, report, averages

def load_sequences(data_path):
    sequences = {}
    for root, _, files in os.walk(data_path):
        for file in files:
            if file.endswith(".jsonl"):
                with open(os.path.join(root, file), "r") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        sequences.setdefault(k, []).append(v["predicates"])
    return sequences

def process_patient_worker(args_tuple):
    """
    Worker function to process a single patient in parallel.
    Returns the processed data and a pre-formatted string for safe terminal printing.
    """
    patient_id, seq_list, rules_file, time_limit = args_tuple
    
    # Run the core logic
    consensus, report, avgs = process_patient(patient_id, seq_list, rules_file=rules_file, time_limit=time_limit)
    
    # Build the terminal output string (avoids interleaved print statements in stdout)
    out_str = f"\n{'='*60}\nPATIENT: {patient_id}\n{'='*60}\n"
    out_str += f"FINAL CONSENSUS ({len(consensus)} steps):\n"
    for i, step in enumerate(consensus, 1):
        out_str += f"  {i:02}. {step}\n"
        
    out_str += f"\nEVALUATION METRICS:\n"
    out_str += f"{'Run':<5} | {'Jaccard':<8} | {'Kendall':<8} | {'Edit Dist':<10} | {'MAE Pos':<8} | {'Arg Error':<10} | {'Stutter'}\n"
    out_str += "-" * 75 + "\n"
    for i, r in enumerate(report, 1):
        out_str += f"{i:<5} | {r['jaccard']:<8.4f} | {r['kendall']:<8.4f} | {r['edit_dist']:<10} | {r['mae_pos']:<8.4f} | {r['arg_error']:<10.4f} | {r['stutter']:.4f}\n"
    out_str += "-" * 75 + "\n"
    out_str += f"{'AVG':<5} | {avgs['jaccard']:<8.4f} | {avgs['kendall']:<8.4f} | {avgs['edit_dist']:<10.1f} | {avgs['mae_pos']:<8.4f} | {avgs['arg_error']:<10.4f} | {avgs['stutter']:.4f}\n"

    return patient_id, seq_list, consensus, report, avgs, out_str

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="", help="Path to JSONL files")
    parser.add_argument("--rules_file", type=str, default="alignment_rules.lp", help="Path to the ASP logic file")  
    parser.add_argument("--output_file", type=str, default="", help="Filepath to save the final JSON")
    parser.add_argument("--workers", type=int, default=16, help="Number of worker processes to use")
    parser.add_argument("--asp_time_limit", type=int, default=0, help="Max seconds per ASP solve (0 means no limit)")

    args = parser.parse_args()

    # Load the raw sequences
    print(f"Loading sequences from {args.data_path}...")
    sequences = load_sequences(args.data_path)
    
    # Dictionary to hold the final structured JSON
    final_output = {}
    
    total_patients = len(sequences)
    print(f"Found {total_patients} patients. Processing them in parallel with {min(args.workers, os.cpu_count())} workers...\n")

    # 1. Prepare the arguments for the pool
    time_limit = args.asp_time_limit if args.asp_time_limit > 0 else None
    tasks = [(patient_id, seq_list, args.rules_file, time_limit) for patient_id, seq_list in sequences.items()]
    
    # 2. Execute in parallel using a Process Pool
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, os.cpu_count())) as executor:
        # Submit all tasks
        future_to_patient = {executor.submit(process_patient_worker, task): task for task in tasks}
        completed_count = 0
        
        # Use tqdm to wrap the as_completed iterator for a progress bar
        for future in tqdm(concurrent.futures.as_completed(future_to_patient), total=total_patients, desc="Processing Patients"):
            try:
                # Retrieve the results from the worker
                patient_id, seq_list, consensus, report, avgs, log_string = future.result()
                
                # Print the safely constructed string to the terminal/log
                print(log_string)
                
                # Build the JSON Structure
                patient_data = {
                    "merged": consensus
                }
                
                for i, raw_seq in enumerate(seq_list):
                    run_key = f"s{i+1}"
                    patient_data[run_key] = {
                        "seq": raw_seq,
                        "mets": report[i]
                    }
                    
                patient_data["averages"] = avgs
                final_output[patient_id] = patient_data

                completed_count += 1
                if completed_count % 10 == 0:
                    with open(args.output_file, "w") as f:
                        json.dump(final_output, f, indent=4)
                    print(f"\n[CHECKPOINT] Saved {completed_count} patients to {args.output_file}")
                
            except Exception as exc:
                # Catch and print any errors that occur inside the parallel workers
                failed_patient = future_to_patient[future][0]
                print(f"\n[ERROR] Patient {failed_patient} generated an exception: {exc}")

    # Save the results
    with open(args.output_file, "w") as f:
        json.dump(final_output, f, indent=4)
        
    print(f"\nProcessing complete. Structured results saved to {args.output_file}")
