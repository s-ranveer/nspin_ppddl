"""Complete cleaned predicate sequences with missing predicates using vLLM.

This optional preprocessing stage reads cleaned sequences, asks a language
model to fill likely missing predicates, and writes completed sequences plus
diff information.
"""

import argparse
import json
import os
import re
from typing import Any, Dict, Iterable, List, Tuple

from vllm import LLM, SamplingParams


def load_json(path: str) -> Any:
    """Load a JSON object from disk."""
    with open(path, "r") as f:
        return json.load(f)


def load_text(path: str) -> str:
    """Read a UTF-8 text file."""
    with open(path, "r") as f:
        return f.read()


def iter_grounding_files(input_folder: str, allowed_exts: Tuple[str, ...] = (".jsonl", ".json")) -> Iterable[str]:
    """Yield grounding files recursively from a directory."""
    for root, _dirs, files in os.walk(input_folder):
        for name in files:
            if name.lower().endswith(allowed_exts):
                yield os.path.join(root, name)


def format_prompt_for_vllm(messages: List[Dict[str, str]]) -> str:
    """Convert chat messages into a vLLM-formatted prompt."""
    prompt = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            prompt += f"<start_of_turn>user\n{content}\n"
        elif role == "user":
            prompt += f"{content}<end_of_turn>\n<start_of_turn>model\n"
        elif role == "assistant":
            prompt += f"{content}<end_of_turn>\n"
    return prompt


def create_dataset(input_file: str, grounding_dictionary_text: str, system_prompt: str, user_prompt: str, debug_patient_id: str | None = None,) -> List[Dict[str, Any]]:
    """Create completion prompts for one predicate-sequence file."""
    data = load_json(input_file)
    dataset: List[Dict[str, Any]] = []
    for patient_id, payload in data.items():
        if debug_patient_id and patient_id != debug_patient_id:
            continue
        predicates = payload.get("predicates", [])
        if not predicates:
            continue
        predicate_sequence_text = "\n".join(predicates)
        user_filled = (
            user_prompt
            .replace("{predicate_templates}", grounding_dictionary_text)
            .replace("{predicate_sequence}", predicate_sequence_text)
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_filled},
        ]
        dataset.append({
            "patient_id": patient_id,
            "predicates": predicates,
            "messages": messages,
        })
    return dataset


def extract_json_object(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in model output")
    return json.loads(match.group(0))


def load_grounding_dictionary_text(templates_path: str) -> str:
    return load_text(templates_path)


def build_added_predicates_info(partial_predicates: List[str], completed_predicates: List[str]) -> Dict[str, Any]:
    added: List[Dict[str, Any]] = []
    remaining: Dict[str, int] = {}
    for pred in partial_predicates:
        remaining[pred] = remaining.get(pred, 0) + 1

    partial_positions: Dict[str, List[int]] = {}
    for idx, pred in enumerate(partial_predicates):
        partial_positions.setdefault(pred, []).append(idx)

    seen_partial_index = -1
    order_changed = False
    for completed_idx, pred in enumerate(completed_predicates):
        if remaining.get(pred, 0) > 0:
            remaining[pred] -= 1
            expected_positions = partial_positions.get(pred, [])
            if expected_positions:
                next_pos = expected_positions.pop(0)
                if next_pos < seen_partial_index:
                    order_changed = True
                else:
                    seen_partial_index = next_pos
            continue
        added.append({"predicate": pred, "index": completed_idx})

    return {"added_predicates": added, "added_count": len(added), "added_present": len(added) > 0,"order_changed": order_changed}


def complete_sequences_for_file(
    *,
    input_file: str,
    output_file: str,
    llm: LLM,
    sampling_params: SamplingParams,
    grounding_dictionary_text: str,
    system_prompt: str,
    user_prompt: str,
    batch_size: int,
    debug: bool,
    debug_patient_id: str | None,
    diff_output_file: str,
) -> None:
    dataset = create_dataset(input_file,grounding_dictionary_text,system_prompt,user_prompt,debug_patient_id=debug_patient_id)
    if not dataset:
        return
    if debug and not debug_patient_id:
        dataset = dataset[:1]

    results: Dict[str, Any] = {}
    diff_results: Dict[str, Any] = {}
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i:i + batch_size]
        prompts = [format_prompt_for_vllm(item["messages"]) for item in batch]
        outputs = llm.generate(prompts, sampling_params)

        for item, output in zip(batch, outputs):
            generated_text = output.outputs[0].text
            try:
                parsed = extract_json_object(generated_text)
                completed_seq = parsed.get("seq", [])
            except Exception:
                parsed = {"seq": []}
                completed_seq = []

            results[item["patient_id"]] = {
                "partial_predicates": item["predicates"],
                "completed_predicates": completed_seq,
            }
            diff_results[item["patient_id"]] = build_added_predicates_info(
                item["predicates"],
                completed_seq,
            )

    if debug:
        print(json.dumps(results, indent=2, ensure_ascii=True))
        print(json.dumps(diff_results, indent=2, ensure_ascii=True))
        return

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=True)
    with open(diff_output_file, "w") as f:
        json.dump(diff_results, f, indent=2, ensure_ascii=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Complete the cleaned predicate sequences")
    parser.add_argument("--input_folder", type=str, default="", help="Path to the input folder containing cleaned predicate sequences")
    parser.add_argument("--output_folder", type=str, default="", help="Path to the output folder to save completed predicate sequences")
    parser.add_argument("--predicate_templates", type=str, default="", help="Path to the predicate templates file")
    parser.add_argument("--prompt_dir", type=str, default="", help="Path to the prompt directory")
    parser.add_argument("--model_name", type=str, default="google/medgemma-27b-text-it", help="vLLM model name")
    parser.add_argument("--vllm_seed", type=int, default=0, help="Random seed for vLLM sampling")
    parser.add_argument("--max_total_tokens", type=int, default=6144)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--tensor_parallel_size", type=int, default=4, help="Number of GPUs for tensor parallelism")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
    parser.add_argument("--resume", action="store_true", help="Skip files that already exist in output folder")
    parser.add_argument("--debug", action="store_true", help="Process only one patient and print to console")
    parser.add_argument("--debug_patient_id", type=str, default="", help="Specific patient_id to debug")
    parser.add_argument("--diff_suffix", type=str, default=".diff.json", help="Suffix for diff output files")
    args = parser.parse_args()

    grounding_dictionary_text = load_grounding_dictionary_text(args.predicate_templates)
    system_prompt = load_text(os.path.join(args.prompt_dir, "system_sequence_completion.txt"))
    user_prompt = load_text(os.path.join(args.prompt_dir, "user_sequence_completion.txt"))

    print(f"Loading model with vLLM across {args.tensor_parallel_size} GPUs...")
    llm = LLM(
        model=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_total_tokens,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.7,
        max_num_seqs=max(args.batch_size, 1),
        enforce_eager=True,
    )
    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=args.max_new_tokens,
        top_p=1.0,
        seed=args.vllm_seed,
    )

    # Recursively walk through the input folder and process each JSONL file. The output will be saved in the output folder with the same structure as the input folder.
    for input_file in iter_grounding_files(args.input_folder):
        rel_path = os.path.relpath(input_file, args.input_folder)
        output_file = os.path.join(args.output_folder, rel_path)
        diff_output_file = output_file + args.diff_suffix
        if args.resume and os.path.exists(output_file):
            continue

        complete_sequences_for_file(
            input_file=input_file,
            output_file=output_file,
            llm=llm,
            sampling_params=sampling_params,
            grounding_dictionary_text=grounding_dictionary_text,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            batch_size=args.batch_size,
            debug=args.debug,
            debug_patient_id=args.debug_patient_id or None,
            diff_output_file=diff_output_file,
        )
        if args.debug:
            break

    print(f"Completed predicate sequences have been saved to {args.output_folder}")

    del llm
