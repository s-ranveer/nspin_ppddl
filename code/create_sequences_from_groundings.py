"""Clean raw predicate groundings into ordered predicate sequences.

The script supports both raw JSONL grounding output and completed predicate
JSON files, while removing repeated predicates and short looping patterns.
"""
import os
import json
import argparse
import re
import time
from typing import List, Tuple, Dict, Any, Iterable
from tqdm import tqdm

parser = argparse.ArgumentParser(description="Process Predicate Groundings")
parser.add_argument(
    "--input_path",
    type=str,
    default="",
    help="Path to a predicate groundings file OR a directory (processed recursively) containing .json/.jsonl files",
)
parser.add_argument(
    "--output_path",
    type=str,
    default="",
    help=(
        "Output file path (when input_path is a file) OR output directory root (when input_path is a directory). "
        "If input_path is a directory and output_path looks like a file, its parent directory will be used as the output root."
    ),
)
parser.add_argument("--max_consecutive_repeats", type=int, default=1, help="Max times same predicate can repeat consecutively")
parser.add_argument("--max_pattern_repeats", type=int, default=2, help="Max times a short pattern (2-5 predicates) can repeat")
parser.add_argument("--pattern_length_range", type=str, default="2,5", help="Range of pattern lengths to check (min,max)")
parser.add_argument("--max_iterations", type=int, default=3, help="Max iterations for pattern detection to prevent infinite loops")
parser.add_argument("--remove-all-duplicates", action="store_true", help="Remove all duplicate predicates (keep only first occurrence of each)")
parser.add_argument("--input_mode", type=str, default="groundings", choices=["groundings", "completed"], help="Input type: groundings jsonl or completed predicates json")
args = parser.parse_args()


def iter_grounding_files(input_path: str, allowed_exts: Tuple[str, ...] = (".jsonl", ".json")) -> Iterable[str]:
    """Yield grounding files from input_path.

    - If input_path is a file: yields that file (if extension matches)
    - If input_path is a directory: yields all matching files recursively
    """
    if os.path.isfile(input_path):
        if input_path.lower().endswith(allowed_exts):
            yield input_path
        return

    for root, _, files in os.walk(input_path):
        for name in files:
            lower_name = name.lower()
            if not lower_name.endswith(allowed_exts):
                continue
            if lower_name.endswith(".diff.json"):
                continue
            yield os.path.join(root, name)


def process_groundings_file(
    input_file: str,
    output_file: str,
    *,
    max_consecutive_repeats: int,
    max_pattern_repeats: int,
    pattern_len_range: Tuple[int, int],
    max_iterations: int,
    remove_all_duplicates: bool,
) -> Dict[str, Any]:
    """Process a single json/jsonl groundings file and write outputs.

    Returns a small summary dict for logging/aggregation.
    """
    preds_dict: Dict[str, Any] = {}
    hallucination_stats: Dict[str, Any] = {}

    if args.input_mode == "groundings":
        with open(input_file, "r") as f:
            lines = f.readlines()

        for line in tqdm(lines, desc=f"Processing {os.path.basename(input_file)}", unit="patient"):
            p_dict = json.loads(line)
            output_text = p_dict["output"].split("\n")
            preds_dict[p_dict["patient_id"]] = {"predicates": [], "output_text": ""}

            # Find all such matches in the output text using regex. Match the entire text at once
            pattern = r"(\w+\([^()]*\))"
            matches = re.findall(pattern, p_dict["output"])

            preds_dict[p_dict["patient_id"]]["output_text"] = output_text
            preds_dict[p_dict["patient_id"]]["predicates"].extend(matches)

            # Replace first argument of each predicate with patient_id
            for i in range(len(preds_dict[p_dict["patient_id"]]["predicates"])):
                pred = preds_dict[p_dict["patient_id"]]["predicates"][i]
                pred_name, arguments = pred.split("(", 1)
                arguments = arguments[:-1]  # Remove the closing parenthesis
                args_list = [arg.strip() for arg in arguments.split(",")]
                if len(args_list) > 0:
                    args_list[0] = p_dict["patient_id"]
                new_pred = f"{pred_name}({', '.join(args_list)})"
                preds_dict[p_dict["patient_id"]]["predicates"][i] = new_pred
    else:
        with open(input_file, "r") as f:
            completed_data = json.load(f)

        for patient_id, payload in tqdm(completed_data.items(), desc=f"Processing {os.path.basename(input_file)}", unit="patient"):
            completed_preds = payload.get("completed_predicates", [])
            preds_dict[patient_id] = {
                "predicates": completed_preds,
                "output_text": [],
            }

            original_preds = preds_dict[patient_id]["predicates"].copy()
            preds_dict[patient_id]["original_predicates"] = original_preds

            cleaned_preds, stats = clean_hallucinated_repetitions(
                original_preds,
                max_consecutive=max_consecutive_repeats,
                max_pattern_repeats=max_pattern_repeats,
                pattern_len_range=pattern_len_range,
                max_iterations=max_iterations,
                remove_all_duplicates=remove_all_duplicates,
            )
            preds_dict[patient_id]["predicates"] = cleaned_preds

            if (
                stats["consecutive_removed"] > 0
                or stats["total_pattern_removed"] > 0
                or stats["duplicates_removed"] > 0
            ):
                hallucination_stats[patient_id] = stats

    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    with open(output_file, "w") as f:
        json.dump(preds_dict, f, indent=4)

    base = os.path.splitext(os.path.basename(output_file))[0]
    stats_path = os.path.join(output_dir or ".", f"{base}_hallucination_stats.json")
    with open(stats_path, "w") as f:
        json.dump(hallucination_stats, f, indent=4)

    return {
        "input_file": input_file,
        "output_file": output_file,
        "patients": len(preds_dict),
        "patients_with_hallucinations": len(hallucination_stats),
        "stats_file": stats_path,
    }


def get_predicate_base(pred: str) -> str:
    """Extract base predicate name (without arguments) for comparison"""
    return pred.split('(')[0] if '(' in pred else pred


def detect_consecutive_repeats(predicates: List[str], max_repeats: int = 3) -> Tuple[List[str], int]:
    """
    Remove consecutive repetitions of the exact same predicate (with same arguments) beyond max_repeats.
    Returns cleaned predicates and count of removed items.
    """
    if not predicates:
        return predicates, 0
    
    cleaned = []
    removed_count = 0
    consecutive_count = 1
    prev_pred = predicates[0]
    cleaned.append(predicates[0])
    
    for i in range(1, len(predicates)):
        curr_pred = predicates[i]
        
        # Compare full predicate (including arguments), not just base name
        if curr_pred == prev_pred:
            consecutive_count += 1
            if consecutive_count <= max_repeats:
                cleaned.append(predicates[i])
            else:
                removed_count += 1
        else:
            consecutive_count = 1
            cleaned.append(predicates[i])
            prev_pred = curr_pred
    
    return cleaned, removed_count


def detect_pattern_repetition(predicates: List[str], min_pattern_len: int = 2, 
                               max_pattern_len: int = 5, max_repeats: int = 2, max_iterations: int = 3) -> Tuple[List[str], List[dict]]:
    """
    Detect when a short pattern of predicates starts repeating (hallucination).
    Compares exact predicates (with arguments), not just base names.
    Removes excess repetitions but keeps processing the rest of the sequence.
    
    This version detects both consecutive and non-consecutive repetitions.
    
    Args:
        predicates: List of predicate strings
        min_pattern_len: Minimum pattern length to check
        max_pattern_len: Maximum pattern length to check  
        max_repeats: Maximum times a pattern can repeat before excess is removed
        max_iterations: Maximum number of passes to avoid infinite loops
    
    Returns: (cleaned_predicates, list of detected_patterns_info)
    """
    if len(predicates) < min_pattern_len:
        return predicates, []
    
    cleaned = list(predicates)
    detected_patterns = []
    iteration_count = 0
    
    # Keep processing until no more patterns found or max iterations reached
    while iteration_count < max_iterations:
        changed = False
        iteration_count += 1
        
        # Check for repeating patterns of various lengths (using full predicates)
        for pattern_len in range(min_pattern_len, min(max_pattern_len + 1, len(cleaned) // 2 + 1)):
            # Find all occurrences of each possible pattern
            pattern_positions = {}
            
            # Slide through the sequence to find pattern occurrences
            for start_idx in range(len(cleaned) - pattern_len + 1):
                pattern = tuple(cleaned[start_idx:start_idx + pattern_len])
                if pattern not in pattern_positions:
                    pattern_positions[pattern] = []
                pattern_positions[pattern].append(start_idx)
            
            # Check which patterns repeat too many times
            for pattern, positions in pattern_positions.items():
                if len(positions) > max_repeats:
                    # Remove excess occurrences, keeping only the first max_repeats
                    positions_to_remove = sorted(positions[max_repeats:], reverse=True)  # Remove from end
                    
                    pattern_str = " -> ".join(get_predicate_base(p) for p in pattern)
                    detected_patterns.append({
                        'pattern': pattern_str,
                        'repeat_count': len(positions),
                        'removed_count': len(positions_to_remove),
                        'position': positions[0],
                        'iteration': iteration_count
                    })
                    
                    # Remove the excess occurrences (from end to avoid index shifting issues)
                    for pos in positions_to_remove:
                        del cleaned[pos:pos + pattern_len]
                    
                    changed = True
                    break  # Process one pattern at a time per iteration
            
            if changed:
                break
        
        # If no changes in this iteration, we're done
        if not changed:
            break
    
    return cleaned, detected_patterns


def clean_hallucinated_repetitions(predicates: List[str], max_consecutive: int = 3,
                                    max_pattern_repeats: int = 2, 
                                    pattern_len_range: Tuple[int, int] = (2, 5),
                                    max_iterations: int = 3,
                                    remove_all_duplicates: bool = False) -> Tuple[List[str], dict]:
    """
    Main function to clean hallucinated repetitions from predicate sequences.
    
    Args:
        predicates: List of predicate strings
        max_consecutive: Max times same predicate can repeat consecutively
        max_pattern_repeats: Max times a pattern can repeat
        pattern_len_range: Range of pattern lengths to check
        max_iterations: Max iterations for pattern detection
        remove_all_duplicates: If True, remove all duplicate predicates (keep only first occurrence)
    
    Returns: (cleaned_predicates, stats_dict)
    """
    original_len = len(predicates)
    stats = {
        'original_length': original_len,
        'consecutive_removed': 0,
        'patterns_removed': [],
        'total_pattern_removed': 0,
        'duplicates_removed': 0,
        'final_length': 0
    }
    
    # Step 0: Remove all duplicate predicates if requested
    if remove_all_duplicates:
        seen = set()
        deduplicated = []
        duplicates_removed = 0
        
        for pred in predicates:
            if pred not in seen:
                seen.add(pred)
                deduplicated.append(pred)
            else:
                duplicates_removed += 1
        
        predicates = deduplicated
        stats['duplicates_removed'] = duplicates_removed
    
    # Step 1: Remove excessive consecutive repeats
    cleaned, consecutive_removed = detect_consecutive_repeats(predicates, max_consecutive)
    stats['consecutive_removed'] = consecutive_removed
    
    # Step 2: Detect and remove repeating patterns (without truncating)
    min_len, max_len = pattern_len_range
    cleaned, detected_patterns = detect_pattern_repetition(
        cleaned, min_len, max_len, max_pattern_repeats, max_iterations
    )
    
    if detected_patterns:
        stats['patterns_removed'] = detected_patterns
        stats['total_pattern_removed'] = sum(p['removed_count'] for p in detected_patterns)
    
    stats['final_length'] = len(cleaned)
    
    return cleaned, stats

if __name__ == "__main__":
    # Parse pattern length range
    pattern_min, pattern_max = map(int, args.pattern_length_range.split(','))
    
    print(f"Starting processing with settings:")
    print(f"  Max consecutive repeats: {args.max_consecutive_repeats}")
    print(f"  Max pattern repeats: {args.max_pattern_repeats}")
    print(f"  Pattern length range: {pattern_min}-{pattern_max}")
    print(f"  Max iterations: {args.max_iterations}")
    print(f"  Remove all duplicates: {args.remove_all_duplicates}")
    print()
    
    start_time = time.time()
    
    input_path = args.input_path
    if not os.path.exists(input_path):
        print(f"Input path {input_path} does not exist. Please check the path and try again.")
        exit(1)

    # Determine output root
    output_path = args.output_path
    if os.path.isdir(input_path):
        if output_path.lower().endswith((".json", ".jsonl")):
            output_root = os.path.dirname(output_path) or "."
            print(
                f"[warn] input_path is a directory but output_path looks like a file; using output root: {output_root}"
            )
        else:
            output_root = output_path
    else:
        output_root = None  # single-file mode uses output_path as-is

    input_files = sorted(list(iter_grounding_files(input_path)))
    if not input_files:
        print(f"No .json/.jsonl files found under {input_path}")
        exit(1)

    aggregate = {
        "files_processed": 0,
        "total_patients": 0,
        "total_patients_with_hallucinations": 0,
        "per_file": [],
    }

    for input_file in input_files:
        if output_root is None:
            output_file = output_path
        else:
            rel = os.path.relpath(input_file, input_path)
            output_file = os.path.join(output_root, rel)

        summary = process_groundings_file(
            input_file,
            output_file,
            max_consecutive_repeats=args.max_consecutive_repeats,
            max_pattern_repeats=args.max_pattern_repeats,
            pattern_len_range=(pattern_min, pattern_max),
            max_iterations=args.max_iterations,
            remove_all_duplicates=args.remove_all_duplicates,
        )

        aggregate["files_processed"] += 1
        aggregate["total_patients"] += summary["patients"]
        aggregate["total_patients_with_hallucinations"] += summary["patients_with_hallucinations"]
        aggregate["per_file"].append(summary)

        if summary.get("stats_file"):
            print(f"Hallucination stats saved to {summary['stats_file']}")
    
    end_time = time.time()
    total_time = end_time - start_time
    print(f"Total processing time: {total_time:.2f} seconds")
    print(
        f"Processed {aggregate['total_patients']} patients across {aggregate['files_processed']} file(s) "
        f"({aggregate['total_patients_with_hallucinations']} patients had cleaning applied)"
    )
            
