"""Generate one operative note from one generated predicate sequence.

The sequence input may be:

* a JSON list of predicate strings;
* one object containing ``sequence`` or ``seq``;
* the list-of-sample-objects written by ``sample_sequences.py``.

The script sends the predicate templates and one sequence to Anthropic using
the repository's sequence-to-note prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any
import anthropic


DEFAULT_SEQUENCE_PATH = Path(
    "outputs/generated_notes/sampled_sequences_refined_action_obs.json"
)
DEFAULT_TEMPLATE_PATH = Path("predicate_templates/appendectomy/templates.txt")
DEFAULT_PROMPT_PATH = Path("prompts/sequence_to_note.md")
DEFAULT_OUTPUT_PATH = Path("outputs/generated_notes/operative_note.txt")
DEFAULT_API_KEY_PATH = Path("api_key")
DEFAULT_MODEL = "claude-sonnet-4-6"


def load_json(path: Path) -> Any:
    """Load a generated sequence JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_sequence(data: Any, index: int) -> list[str]:
    """Extract one predicate sequence from supported JSON layouts."""
    candidate = data
    if isinstance(data, list):
        if not data:
            raise ValueError("The sequence JSON is empty")
        if all(isinstance(item, str) for item in data):
            candidate = data
        else:
            if index < 0 or index >= len(data):
                raise IndexError(
                    f"--index {index} is outside the sequence list "
                    f"(0 through {len(data) - 1})"
                )
            candidate = data[index]

    if isinstance(candidate, dict):
        if "sequence" in candidate:
            candidate = candidate["sequence"]
        elif "seq" in candidate:
            candidate = candidate["seq"]
        else:
            raise ValueError("Sequence object must contain 'sequence' or 'seq'")

    if not isinstance(candidate, list) or not all(
        isinstance(item, str) for item in candidate
    ):
        raise ValueError("The selected instance must contain a list of predicate strings")
    if not candidate:
        raise ValueError("The selected predicate sequence is empty")
    return candidate


def load_templates(path: Path) -> str:
    """Load either the human-readable templates file or a JSON schema."""
    if path.suffix.lower() == ".json":
        return json.dumps(load_json(path), indent=2, ensure_ascii=False)
    return path.read_text(encoding="utf-8")


def render_prompt(prompt_path: Path, templates: str, sequence: list[str]) -> str:
    """Fill the prompt's schema and sequence placeholders."""
    prompt = prompt_path.read_text(encoding="utf-8")
    required_placeholders = ("{predicate_templates}", "{predicate_sequence}")
    missing_placeholders = [
        placeholder
        for placeholder in required_placeholders
        if placeholder not in prompt
    ]
    if missing_placeholders:
        missing = ", ".join(missing_placeholders)
        raise ValueError(
            f"Prompt file {prompt_path} must contain these placeholders: {missing}"
        )
    rendered_sequence = "\n".join(
        f"{position}. {predicate}"
        for position, predicate in enumerate(sequence, start=1)
    )
    return (
        prompt.replace("{predicate_templates}", templates)
        .replace("{predicate_sequence}", rendered_sequence)
    )


def load_api_key(api_key_file: Path | None) -> str:
    """Read the first non-empty line from a key file, then try the environment."""
    key_path = api_key_file or DEFAULT_API_KEY_PATH
    if key_path.exists():
        for line in key_path.read_text(encoding="utf-8").splitlines():
            key = line.strip()
            if key:
                return key
        raise RuntimeError(f"Anthropic API key file is empty: {key_path}")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        return api_key.strip()
    raise RuntimeError(
        f"No Anthropic API key found. Add one to {key_path} or set ANTHROPIC_API_KEY."
    )


def extract_response_text(response: Any) -> str:
    """Extract visible text and explain responses with no text block."""
    content = getattr(response, "content", None) or []
    text_parts = [
        getattr(block, "text", "")
        for block in content
        if getattr(block, "type", None) == "text"
    ]
    text = "".join(part for part in text_parts if part).strip()
    if text:
        return text

    block_types = [getattr(block, "type", type(block).__name__) for block in content]
    stop_reason = getattr(response, "stop_reason", None)
    raise RuntimeError(
        "Anthropic returned no visible text. "
        f"stop_reason={stop_reason!r}; content_block_types={block_types!r}. "
        "Try increasing --max-tokens if stop_reason is 'max_tokens'."
    )


def generate_note(
    prompt: str,
    *,
    model: str,
    api_key: str,
    max_tokens: int,
    temperature: float | None,
    max_retries: int,
    retry_delay: float,
) -> str:
    """Ask Anthropic to render one predicate sequence as an operative note."""
    if anthropic is None:
        raise RuntimeError(
            "The anthropic package is required. Install it with: pip install anthropic"
        )
    client = anthropic.Anthropic(api_key=api_key)
    for attempt in range(max_retries + 1):
        try:
            request: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "system": prompt,
                "messages": [
                    {
                        "role": "user",
                        "content": "Generate the operative note now.",
                    }
                ],
            }
            # Sonnet 5 rejects the legacy temperature field. Keep support for
            # older model IDs while leaving it out for Sonnet 5 and later.
            if temperature is not None and "sonnet-5" not in model.lower():
                request["temperature"] = temperature
            response = client.messages.create(
                **request,
            )
            return extract_response_text(response)
        except (anthropic.RateLimitError, anthropic.APIError, anthropic.APIConnectionError):
            if attempt >= max_retries:
                raise
            delay = retry_delay * (2**attempt)
            time.sleep(delay)
    raise RuntimeError("Note generation failed without an exception")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one operative note from one predicate sequence."
    )
    parser.add_argument(
        "--sequence-file",
        type=Path,
        default=DEFAULT_SEQUENCE_PATH,
        help="Generated sequence JSON or a JSON file containing one sequence.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Instance index when --sequence-file contains multiple samples.",
    )
    parser.add_argument(
        "--templates",
        type=Path,
        default=DEFAULT_TEMPLATE_PATH,
        help="Predicate template/schema file (.txt or .json).",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=DEFAULT_PROMPT_PATH,
        help="Sequence-to-note prompt template.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Anthropic model identifier. Default: claude-sonnet-4-6.",
    )
    parser.add_argument(
        "--api-key-file",
        type=Path,
        default=None,
        help="File containing the Anthropic API key; defaults to ./api_key.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8000,
        help="Maximum output tokens, including any model reasoning tokens.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Legacy temperature setting; omitted for Sonnet 5 models.",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Text file to receive the generated operative note.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.index < 0:
        raise ValueError("--index must be non-negative")
    if args.max_tokens < 1 or args.max_retries < 0 or args.retry_delay < 0:
        raise ValueError("Token, retry, and delay values are invalid")
    if args.temperature is not None and not 0 <= args.temperature <= 1:
        raise ValueError("--temperature must be between 0 and 1")

    sequence = extract_sequence(load_json(args.sequence_file), args.index)
    templates = load_templates(args.templates)
    prompt = render_prompt(args.prompt_file, templates, sequence)
    note = generate_note(
        prompt,
        model=args.model,
        api_key=load_api_key(args.api_key_file),
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(note + "\n", encoding="utf-8")
    print(f"Wrote operative note to {args.output}")


if __name__ == "__main__":
    main()
