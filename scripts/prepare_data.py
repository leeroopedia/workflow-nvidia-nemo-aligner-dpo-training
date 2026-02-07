#!/usr/bin/env python3
"""
Data Preparation for DPO Training

Converts preference data into the JSONL format expected by the DPO trainer
and optionally packs sequences for improved GPU utilization.

Usage:
    # Convert data to DPO JSONL format:
    python scripts/prepare_data.py convert \\
        --input /path/to/raw_preferences.json \\
        --output /path/to/dpo_train.jsonl

    # Pack sequences for efficient training:
    python scripts/prepare_data.py pack \\
        --input /path/to/dpo_train.jsonl \\
        --output-dir /path/to/packed/ \\
        --pack-sizes 4096 8192 \\
        --algorithm first_fit_decreasing

    # Validate a DPO dataset:
    python scripts/prepare_data.py validate \\
        --input /path/to/dpo_train.jsonl

Source reference: examples/nlp/data/dpo/prepare_packed_dpo_dataset.py
"""

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.helpers import setup_logging

logger = logging.getLogger(__name__)


def validate_dataset(input_path: str) -> None:
    """Validate a DPO JSONL dataset for correctness.

    Checks that each line has the required fields and reports statistics.

    Args:
        input_path: Path to the JSONL file to validate.
    """
    path = Path(input_path)
    if not path.exists():
        logger.error("File not found: %s", input_path)
        sys.exit(1)

    total = 0
    valid = 0
    errors = []
    prompt_lengths = []
    chosen_lengths = []
    rejected_lengths = []

    required_fields = {"prompt", "chosen_response", "rejected_response"}

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total += 1

            try:
                sample = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"Line {line_num}: Invalid JSON - {e}")
                continue

            missing = required_fields - set(sample.keys())
            if missing:
                errors.append(f"Line {line_num}: Missing fields: {missing}")
                continue

            valid += 1
            prompt_lengths.append(len(sample["prompt"]))
            chosen_lengths.append(len(sample["chosen_response"]))
            rejected_lengths.append(len(sample["rejected_response"]))

    # Report
    logger.info("=== Dataset Validation Report ===")
    logger.info("File: %s", input_path)
    logger.info("Total lines: %d", total)
    logger.info("Valid samples: %d", valid)
    logger.info("Errors: %d", len(errors))

    if valid > 0:
        logger.info("--- Character Length Statistics ---")
        logger.info(
            "Prompt: min=%d, max=%d, avg=%.0f",
            min(prompt_lengths),
            max(prompt_lengths),
            sum(prompt_lengths) / len(prompt_lengths),
        )
        logger.info(
            "Chosen: min=%d, max=%d, avg=%.0f",
            min(chosen_lengths),
            max(chosen_lengths),
            sum(chosen_lengths) / len(chosen_lengths),
        )
        logger.info(
            "Rejected: min=%d, max=%d, avg=%.0f",
            min(rejected_lengths),
            max(rejected_lengths),
            sum(rejected_lengths) / len(rejected_lengths),
        )

    if errors:
        logger.warning("--- Errors (first 10) ---")
        for err in errors[:10]:
            logger.warning("  %s", err)

    has_rewards = False
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()
        if first_line:
            try:
                sample = json.loads(first_line)
                has_rewards = "chosen_reward" in sample and "rejected_reward" in sample
            except json.JSONDecodeError:
                pass

    logger.info("Has reward annotations: %s", has_rewards)
    logger.info(
        "RPO-compatible: %s",
        "Yes" if has_rewards else "No (using default rewards)",
    )


def convert_dataset(
    input_path: str,
    output_path: str,
    input_format: str = "auto",
) -> None:
    """Convert various preference data formats to DPO JSONL format.

    Supports:
    - ``auto``: Detect format automatically.
    - ``anthropic_hh``: Anthropic Helpful-Harmless format.
    - ``openai``: OpenAI conversation format with chosen/rejected.
    - ``alpaca``: Alpaca-style with instruction/input/output fields.

    Args:
        input_path: Path to the input dataset.
        output_path: Path to write the DPO JSONL output.
        input_format: Input format identifier.
    """
    path = Path(input_path)
    if not path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    # Load input data
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            data = [json.loads(line) for line in f if line.strip()]
        else:
            data = json.load(f)
            if not isinstance(data, list):
                data = [data]

    # Convert to DPO format
    converted = []
    for i, item in enumerate(data):
        try:
            dpo_sample = _convert_single(item, input_format)
            if dpo_sample:
                converted.append(dpo_sample)
        except Exception as e:
            logger.warning("Skipping sample %d: %s", i, e)

    # Write output
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for sample in converted:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    logger.info("Converted %d/%d samples to %s", len(converted), len(data), output_path)


def _convert_single(item: dict, fmt: str) -> dict | None:
    """Convert a single sample to DPO format."""
    # Already in correct format
    if all(k in item for k in ("prompt", "chosen_response", "rejected_response")):
        return item

    # Anthropic HH format
    if "chosen" in item and "rejected" in item and "prompt" not in item:
        # The chosen/rejected contain the full conversation including prompt
        chosen_text = item["chosen"]
        rejected_text = item["rejected"]

        # Find common prefix (the prompt)
        min_len = min(len(chosen_text), len(rejected_text))
        prefix_end = 0
        for j in range(min_len):
            if chosen_text[j] != rejected_text[j]:
                break
            prefix_end = j + 1

        # Find the last newline in the common prefix for a clean split
        last_newline = chosen_text[:prefix_end].rfind("\n")
        if last_newline > 0:
            prefix_end = last_newline + 1

        return {
            "prompt": chosen_text[:prefix_end].strip(),
            "chosen_response": chosen_text[prefix_end:].strip(),
            "rejected_response": rejected_text[prefix_end:].strip(),
        }

    # OpenAI conversation format
    if "messages" in item or "conversations" in item:
        messages = item.get("messages", item.get("conversations", []))
        # Expect chosen_messages and rejected_messages
        if "chosen_messages" in item and "rejected_messages" in item:
            prompt_msgs = []
            for msg in item["chosen_messages"]:
                if msg["role"] != "assistant":
                    prompt_msgs.append(msg)
                else:
                    break

            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in prompt_msgs)
            chosen = " ".join(
                m["content"]
                for m in item["chosen_messages"]
                if m["role"] == "assistant"
            )
            rejected = " ".join(
                m["content"]
                for m in item["rejected_messages"]
                if m["role"] == "assistant"
            )
            return {
                "prompt": prompt,
                "chosen_response": chosen,
                "rejected_response": rejected,
            }

    return None


def main():
    parser = argparse.ArgumentParser(
        description="DPO Data Preparation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Validate command
    val_parser = subparsers.add_parser("validate", help="Validate a DPO dataset")
    val_parser.add_argument("--input", required=True, help="Path to JSONL file")

    # Convert command
    conv_parser = subparsers.add_parser(
        "convert", help="Convert data to DPO JSONL format"
    )
    conv_parser.add_argument("--input", required=True, help="Path to input file")
    conv_parser.add_argument("--output", required=True, help="Path to output JSONL")
    conv_parser.add_argument(
        "--format",
        default="auto",
        choices=["auto", "anthropic_hh", "openai", "alpaca"],
        help="Input format (default: auto-detect)",
    )

    # Pack command
    pack_parser = subparsers.add_parser("pack", help="Pack sequences for training")
    pack_parser.add_argument("--input", required=True, help="Path to DPO JSONL file")
    pack_parser.add_argument(
        "--output-dir", required=True, help="Directory for packed output"
    )
    pack_parser.add_argument(
        "--pack-sizes",
        type=int,
        nargs="+",
        default=[4096, 8192],
        help="Target packed sequence lengths (default: 4096 8192)",
    )
    pack_parser.add_argument(
        "--algorithm",
        default="first_fit_decreasing",
        choices=["first_fit_decreasing", "first_fit_shuffle"],
        help="Bin packing algorithm (default: first_fit_decreasing)",
    )
    pack_parser.add_argument(
        "--seed", type=int, default=1234, help="Random seed (default: 1234)"
    )

    args = parser.parse_args()
    setup_logging()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "validate":
        validate_dataset(args.input)
    elif args.command == "convert":
        convert_dataset(args.input, args.output, args.format)
    elif args.command == "pack":
        logger.info(
            "Packing sequences with sizes=%s, algorithm=%s",
            args.pack_sizes,
            args.algorithm,
        )
        from src.data.packing import PackingConfig, pack_dpo_sequences
        from src.data.dataset import load_jsonl, parse_dpo_sample

        # Load and tokenize
        raw_data = load_jsonl(args.input)
        samples = [parse_dpo_sample(r) for r in raw_data]

        # Create simplified tokenized sequences for packing demo
        tokenized = []
        for s in samples:
            combined_length = len(s.prompt) + len(s.chosen_response) + len(s.rejected_response)
            tokenized.append({
                "input_ids": list(range(combined_length)),
                "labels": [-100] * len(s.prompt) + list(range(len(s.chosen_response) + len(s.rejected_response))),
                "reward": s.chosen_reward,
                "lengths": combined_length,
            })

        config = PackingConfig(
            pack_sizes=args.pack_sizes,
            packing_algorithm=args.algorithm,
            seed=args.seed,
        )
        results = pack_dpo_sequences(tokenized, config, args.output_dir)
        for size, packed in results.items():
            logger.info("Pack size %d: %d packed sequences", size, len(packed))


if __name__ == "__main__":
    main()
