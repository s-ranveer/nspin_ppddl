"""Generate a PPDDL domain using Claude and the ppddl_generation prompt."""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path
from typing import Optional

import anthropic
import json
import random
import edit_distance
from itertools import combinations


DEFAULT_PROMPT = Path("")
DEFAULT_OUTPUT = Path("")
DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_RUNS = 5

def representative_sequence_selector(sequences: dict, available_ids: list[str], key: str = "merged") -> str:
	"""Select a representative sequence from the available IDs."""
	# We convert sequences into structured tokens, compute pairwise edit distances,
	# and return the sequence with the minimum average distance (medoid).

	def split_predicates(s):
		parts = []
		current = []
		depth = 0
		
		for char in s:
			if char == ',' and depth == 0:
				parts.append(''.join(current).strip())
				current = []
			else:
				if char == '(':
					depth += 1
				elif char == ')':
					depth -= 1
				current.append(char)
		
		if current:
			parts.append(''.join(current).strip())
		
		return parts

	def tokenize_predicates(predicate_string, sep_token="|"):
		"""
		Convert a predicate string into structured tokens.
		
		Example:
		"likes(A,B), visits(C,D)" ->
		["likes", "arg1:A", "arg2:B", "|", "visits", "arg1:C", "arg2:D"]
		"""
		
		tokens = []
		predicates = split_predicates(predicate_string)
		
		for i, pred in enumerate(predicates):
			match = re.match(r"(\w+)\((.*?)\)", pred)
			if not match:
				raise ValueError(f"Invalid predicate format: {pred}")
			
			name, args_str = match.groups()
			args = [a.strip() for a in args_str.split(",") if a.strip()]
			
			tokens.append(name)
			
			for idx, arg in enumerate(args, start=1):
				tokens.append(f"arg{idx}:{arg}")
			
			if i < len(predicates) - 1:
				tokens.append(sep_token)
		
		return tokens

	# Edge case: only one sequence
	if len(available_ids) == 1:
		return available_ids[0]

	# Tokenize all sequences
	token_map = {
		case_id: tokenize_predicates(sequences[case_id][key])
		for case_id in available_ids
	}

	# Compute pairwise distances (avoid duplicate work)
	distance_matrix = {cid: {} for cid in available_ids}

	for id1, id2 in combinations(available_ids, 2):
		d = edit_distance.eval(token_map[id1], token_map[id2])
		distance_matrix[id1][id2] = d
		distance_matrix[id2][id1] = d

	# Compute average edit distance
	sequences_distances = {}
	for cid in available_ids:
		total_distance = sum(distance_matrix[cid].values())
		sequences_distances[cid] = total_distance / (len(available_ids) - 1)

	# Select the sequence with the minimum average edit distance
	representative_sequence_id = min(sequences_distances, key=sequences_distances.get)
	return representative_sequence_id

def load_prompt(prompt_path: Path, extra: Optional[str]) -> str:
	text = prompt_path.read_text(encoding="utf-8")
	if extra:
		text = f"{text}\n\n{extra.strip()}\n"
	return text


def load_incontext_sequence(
	path: Path,
	train_ids: list[str],
	key: str = "merged",
	selector: str = "random",
) -> tuple[str, list]:
	"""Load one in-context example from the train split of aligned_sequences.json.

	Args:
		path: Path to aligned_sequences.json.
		train_ids: Case IDs belonging to the training fold.
		key: The sequence key to extract (e.g. 'merged').
		selector: 'random' for uniform random, 'representative' for medoid selection.

	Returns:
		(case_id, sequence_steps) where sequence_steps is a list of strings.
	"""
	with path.open("r", encoding="utf-8") as handle:
		data = json.load(handle)
	# Restrict to train split
	available = [cid for cid in train_ids if cid in data]
	if not available:
		raise ValueError("No matching train case IDs found in the sequences file.")
	if selector == "representative":
		print(f"Computing representative sequence over {len(available)} train cases (may be slow)...")
		case_id = representative_sequence_selector(data, available, key=key)
	else:
		case_id = random.choice(available)
	sequence = data[case_id].get(key, [])
	if not sequence:
		raise ValueError(f"Empty or missing '{key}' sequence for case '{case_id}'.")
	return case_id, sequence


def _strip_patient_id(predicate: str) -> str:
	"""Remove the first argument (patient ID) from a predicate string.

	E.g. 'incision_made(52_bliss jr, port, umbilicus)'
	  -> 'incision_made(port, umbilicus)'
	"""
	return re.sub(r"\(([^,]+),\s*", "(", predicate, count=1)


def format_incontext_sequence(sequence: list) -> str:
	"""Render a sequence as a numbered list with patient IDs stripped.

	This string is inserted into the prompt at the <INSERT SEQUENCE HERE>
	placeholder.
	"""
	return "\n".join(
		f"{i+1}. {_strip_patient_id(step)}" for i, step in enumerate(sequence)
	)


def strip_code_fence(text: str) -> str:
	"""Remove markdown code fences (e.g. ```lisp ... ```) from LLM output."""
	# Remove opening fence: ```<lang> or just ```
	text = re.sub(r"^```[a-zA-Z]*\s*\n?", "", text.strip())
	# Remove closing fence
	text = re.sub(r"\n?```\s*$", "", text)
	return text.strip()


def load_api_key(api_key_file: Optional[Path]) -> str:
	key_path = api_key_file or Path("api_key")
	if key_path.exists():
		key = key_path.read_text(encoding="utf-8").splitlines()[0].strip()
		if not key:
			raise RuntimeError("API key file is empty")
		return key
	api_key = os.getenv("ANTHROPIC_API_KEY")
	if not api_key:
		raise RuntimeError("ANTHROPIC_API_KEY is not set")
	return api_key


def call_claude(
	prompt: str,
	model: str,
	max_tokens: int,
	temperature: float,
	api_key_file: Optional[Path],
	max_retries: int,
	backoff_seconds: float,
) -> str:
	api_key = load_api_key(api_key_file)
	client = anthropic.Anthropic(api_key=api_key)
	attempt = 0
	while True:
		try:
			text_parts: list[str] = []
			with client.messages.stream(
				model=model,
				max_tokens=max_tokens,
				temperature=temperature,
				messages=[{"role": "user", "content": prompt}],
			) as stream:
				for text in stream.text_stream:
					text_parts.append(text)
			return "".join(text_parts).strip()
		except (anthropic.RateLimitError, anthropic.APIError) as exc:
			attempt += 1
			if attempt > max_retries:
				raise
			wait_time = backoff_seconds * (2 ** (attempt - 1))
			print(f"Retrying after error: {exc}. Waiting {wait_time:.1f}s...")
			time.sleep(wait_time)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Generate a PPDDL domain using Claude.",
	)
	parser.add_argument(
		"--prompt-file",
		type=Path,
		default=DEFAULT_PROMPT,
		help="Path to the PPDDL generation prompt markdown.",
	)
	parser.add_argument(
		"--extra",
		type=str,
		default=None,
		help="Additional instructions appended to the prompt.",
	)
	parser.add_argument(
		"--model",
		type=str,
		default=DEFAULT_MODEL,
		help="Claude model name.",
	)
	parser.add_argument(
		"--api-key-file",
		type=Path,
		default=None,
		help="Path to a file containing the API key on the first line.",
	)
	parser.add_argument(
		"--max-tokens",
		type=int,
		default=100000,
		help="Maximum tokens to generate.",
	)
	parser.add_argument(
		"--temperature",
		type=float,
		default=0.2,
		help="Sampling temperature.",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=DEFAULT_OUTPUT,
		help="Output PPDDL domain path.",
	)
	parser.add_argument(
		"--runs",
		type=int,
		default=DEFAULT_RUNS,
		help="Number of generations to run.",
	)
	parser.add_argument(
		"--max-retries",
		type=int,
		default=5,
		help="Max retries for rate limit or transient API errors.",
	)
	parser.add_argument(
		"--retry-backoff",
		type=float,
		default=5.0,
		help="Initial backoff in seconds for retries.",
	)
	parser.add_argument(
		"--incontext_sequences",
		action="store_true",
		help="Append a random train-split sequence as an in-context example to the prompt.",
	)
	parser.add_argument(
		"--incontext_sequences_path",
		type=Path,
		default=None,
		help="Path to aligned_sequences.json used to draw in-context examples.",
	)
	parser.add_argument(
		"--incontext_sequences_key",
		type=str,
		default="merged",
		help="Key inside each case entry to use as the sequence (default: 'merged').",
	)
	parser.add_argument(
		"--cv-json",
		type=Path,
		default=Path("folds.json"),
		help="Pre-computed CV folds JSON (required with --incontext_sequences).",
	)
	parser.add_argument(
		"--selector",
		type=str,
		choices=["random", "representative"],
		default="random",
		help="How to select the in-context example: 'random' (uniform) or 'representative' (medoid by edit distance).",
	)
	parser.add_argument(
		"--fold_idx",
		type=int,
		default=None,
		help="Which fold's train split to sample the in-context sequence from (0-indexed).",
	)
	return parser.parse_args()


def load_folds(cv_json: Path) -> list[tuple[list[str], list[str]]]:
	"""Load pre-computed CV splits. Returns list of (train_ids, test_ids).

	Supports both the rich format (list of dicts with 'case_id')
	and the plain format (list of strings).
	"""
	with cv_json.open("r", encoding="utf-8") as handle:
		data = json.load(handle)

	def _extract_ids(entries: list) -> list[str]:
		if entries and isinstance(entries[0], dict):
			return [e["case_id"] for e in entries]
		return list(entries)

	splits = []
	for k in sorted(data.keys(), key=lambda x: int(x)):
		splits.append((_extract_ids(data[k]["train"]), _extract_ids(data[k]["test"])))
	return splits


def main() -> None:
	args = parse_args()
	if not args.prompt_file.exists():
		raise FileNotFoundError(f"Prompt file not found: {args.prompt_file}")

	# Resolve in-context sequence once per invocation (same fold = same train split).
	incontext_block: Optional[str] = None
	if args.incontext_sequences:
		if args.incontext_sequences_path is None:
			raise ValueError(
				"--incontext_sequences_path is required when --incontext_sequences is set."
			)
		splits = load_folds(args.cv_json)
		if args.fold_idx is None:
			raise ValueError(
				"--fold_idx is required when --incontext_sequences is set."
			)
		train_ids, _ = splits[args.fold_idx]
		case_id, sequence = load_incontext_sequence(
			Path(args.incontext_sequences_path),
			train_ids,
			key=args.incontext_sequences_key,
			selector=args.selector,
		)
		incontext_block = format_incontext_sequence(sequence)
		print(f"In-context example: case '{case_id}' ({len(sequence)} steps)")

	prompt = load_prompt(args.prompt_file, args.extra)
	if incontext_block:
		if "<INSERT_SAMPLE_SEQUENCE_HERE>" in prompt:
			prompt = prompt.replace("<INSERT_SAMPLE_SEQUENCE_HERE>", incontext_block)
		else:
			# Fallback: append if placeholder is absent
			prompt = f"{prompt}\n\n{incontext_block}"

	args.output.parent.mkdir(parents=True, exist_ok=True)
	for idx in range(1, max(1, args.runs) + 1):
		ppddl = call_claude(
			prompt,
			args.model,
			args.max_tokens,
			args.temperature,
			args.api_key_file,
			args.max_retries,
			args.retry_backoff,
		)
		output_path = args.output
		if args.runs > 1:
			output_path = args.output.with_name(
				f"{args.output.stem}_{idx}{args.output.suffix}"
			)
		ppddl = strip_code_fence(ppddl)
		output_path.write_text(ppddl, encoding="utf-8")
		print(f"Wrote PPDDL to {output_path}")


if __name__ == "__main__":
	main()
