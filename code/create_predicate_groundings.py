"""Extract grounded predicates from operation notes with vLLM.

The script reads processed note CSV files, formats the extraction prompts, and
writes one JSONL grounding file for each requested surgeon.
"""

import os
import time
import argparse
import json
import pandas as pd
from tqdm import tqdm
from vllm import LLM, SamplingParams

# ---------------------------
# Arguments
# ---------------------------
parser = argparse.ArgumentParser(description="Create Predicate Groundings from Operation Notes using vLLM")
parser.add_argument("--predicate_templates", type=str, default="",)
parser.add_argument("--operation_notes_dir", type=str, default="")
parser.add_argument("--prompt_dir", type=str, default="")
parser.add_argument("--model_name", type=str, default="google/medgemma-27b-text-it")
parser.add_argument("--surgeon", type=str, default="")
parser.add_argument("--procedure", type=str, default="")
parser.add_argument("--vllm_seed", type=int, default=0, help="Random seed for vLLM sampling")
parser.add_argument("--max_total_tokens", type=int, default=6144)
parser.add_argument("--max_new_tokens", type=int, default=2048)
parser.add_argument("--output_dir", type=str, default="")
parser.add_argument("--debug", type=bool, default=False, help="Run in debug mode (process only 10 examples)")
parser.add_argument("--tensor_parallel_size", type=int, default=4, help="Number of GPUs for tensor parallelism")
parser.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
args = parser.parse_args()

def create_dataset(notes, user_prompt, predicate_templates, system_prompt):
    """Build vLLM extraction prompts from processed note rows."""
    dataset = []
    for idx, row in notes.iterrows():
        try:
            patient_id = f"{idx}_{row['surgeon']}"
        except:
            patient_id = f"{idx}_{row['procedure']}"
        user_filled = (
            user_prompt
            .replace("{operation_note}", row["note"])
            .replace("{predicate_templates}", predicate_templates)
            .replace("{patient_id}", patient_id)
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_filled},
        ]
        dataset.append({
            "patient_id": patient_id,
            "surgeon": row.get('surgeon', None),
            "procedure": row.get('procedure', None),
            "messages": messages
        })
    return dataset

def load_processed_ids(path):
    """Read patient IDs already written to a grounding JSONL file."""
    processed = set()
    if os.path.exists(path):
        with open(path, "r") as f:
            for line in f:
                try:
                    processed.add(json.loads(line)["patient_id"])
                except:
                    pass
    return processed

def format_prompt_for_vllm(messages):
    """Convert chat messages into the model's vLLM prompt format."""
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


def main():
    """Load notes, run batched extraction, and write grounding JSONL."""
    print(f"Loading model with vLLM across {args.tensor_parallel_size} GPUs...")
    llm = LLM(
        model=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_total_tokens,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.7,
        max_num_seqs=8,
        enforce_eager=True
    )

    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=args.max_new_tokens,
        top_p=1.0,
        seed =args.vllm_seed
    )

    print(f"Model loaded successfully!")

    with open(args.predicate_templates) as f:
        predicate_templates = f.read()
    with open(os.path.join(args.prompt_dir, "system_information_extraction.txt")) as f:
        system_prompt = f.read()
    with open(os.path.join(args.prompt_dir, "user_information.txt")) as f:
        user_prompt = f.read()


    operation_notes = pd.concat([
        pd.read_csv(os.path.join(args.operation_notes_dir, "train.csv")),
        pd.read_csv(os.path.join(args.operation_notes_dir, "test.csv"))
    ], ignore_index=True)
    if args.surgeon:
        operation_notes = operation_notes[operation_notes["surgeon"] == args.surgeon]
        print(f"Filtered to surgeon '{args.surgeon}': {len(operation_notes)} notes")
    if args.procedure:
        operation_notes = operation_notes[operation_notes["procedure"] == args.procedure]
        print(f"Filtered to procedure '{args.procedure}': {len(operation_notes)} notes")

    # Prepare dataset
    dataset = create_dataset(operation_notes, user_prompt, predicate_templates, system_prompt)
    surgeon_dir = os.path.join(args.output_dir, args.surgeon if args.surgeon else "unknown_surgeon")
    os.makedirs(surgeon_dir, exist_ok=True)
    output_path = os.path.join(surgeon_dir, f"{args.surgeon if args.surgeon else 'unknown_surgeon'}.jsonl")

    print("Checking the output path for already processed examples...", output_path)
    processed_ids = load_processed_ids(output_path)
    remaining = [d for d in dataset if d["patient_id"] not in processed_ids]

    if args.debug:
        remaining = remaining[:8]
        print(f"Debug mode: limited to {len(remaining)} examples")

    print(f"Remaining examples to process: {len(remaining)}")

    if not remaining:
        print("No remaining examples to process.")
        return

    start = time.time()
    with open(output_path, "a") as fout:
        for i in tqdm(range(0, len(remaining), args.batch_size), desc="Processing batches"):
            batch = remaining[i:i + args.batch_size]
            
            # Prepare prompts for the batch
            prompts = [format_prompt_for_vllm(item["messages"]) for item in batch]
            
            # Generate outputs for the batch
            outputs = llm.generate(prompts, sampling_params)
            
            # Process and save results
            for item, output in zip(batch, outputs):
                generated_text = output.outputs[0].text
                prompt_tokens = len(output.prompt_token_ids)
                
                fout.write(json.dumps({
                    "patient_id": item["patient_id"],
                    "surgeon": item.get("surgeon", None),
                    "procedure": item.get("procedure", None),
                    "prompt_tokens": prompt_tokens,
                    "output": generated_text
                }) + "\n")
            
            fout.flush()

    print(f"Done! Runtime: {(time.time()-start)/60:.2f} minutes")


if __name__ == "__main__":
    main()
