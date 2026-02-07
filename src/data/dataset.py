"""
DPO dataset loading and preprocessing.

Handles loading preference pair data (chosen/rejected responses) from JSONL files
and preparing it for DPO training. Supports both standard and packed dataset formats.

Source reference: nemo_aligner/data/nlp/datasets.py (DPOModelDataset)
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


@dataclass
class DPOSample:
    """A single DPO training sample with chosen and rejected responses."""

    prompt: str
    chosen_response: str
    rejected_response: str
    chosen_reward: float = 1.0
    rejected_reward: float = 0.0


def load_jsonl(file_path: str) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dictionaries.

    Args:
        file_path: Path to the JSONL file.

    Returns:
        List of parsed JSON objects.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If any line contains invalid JSON.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning("Skipping malformed JSON at line %d: %s", line_num, e)
    logger.info("Loaded %d samples from %s", len(samples), file_path)
    return samples


def parse_dpo_sample(
    raw: dict[str, Any],
    default_chosen_reward: float = 1.0,
    default_rejected_reward: float = 0.0,
) -> DPOSample:
    """Parse a raw JSON dict into a DPOSample.

    Expected format::

        {
            "prompt": "...",
            "chosen_response": "...",
            "rejected_response": "...",
            "chosen_reward": 1.0,       # optional
            "rejected_reward": 0.0      # optional
        }

    Also supports OpenAI conversation format where ``prompt`` is a list
    of message dicts.

    Args:
        raw: Dictionary parsed from a JSONL line.
        default_chosen_reward: Reward value when not provided in data.
        default_rejected_reward: Reward value when not provided in data.

    Returns:
        Parsed DPOSample.

    Raises:
        KeyError: If required fields are missing.
    """
    # Handle both string and conversation-format prompts
    prompt = raw["prompt"]
    if isinstance(prompt, list):
        # OpenAI conversation format: convert to string
        prompt = "\n".join(
            f"{msg.get('role', 'user')}: {msg.get('content', '')}" for msg in prompt
        )

    return DPOSample(
        prompt=prompt,
        chosen_response=raw["chosen_response"],
        rejected_response=raw["rejected_response"],
        chosen_reward=raw.get("chosen_reward", default_chosen_reward),
        rejected_reward=raw.get("rejected_reward", default_rejected_reward),
    )


class DPODataset(Dataset):
    """PyTorch Dataset for DPO preference pair data.

    Each item returns a dictionary containing tokenized chosen and rejected
    sequences with their labels, lengths, and reward values.

    This mirrors the behavior of ``DPOModelDataset`` in
    ``nemo_aligner/data/nlp/datasets.py``.

    Args:
        samples: List of DPOSample objects.
        tokenizer: Tokenizer with ``text_to_ids`` method.
        max_seq_length: Maximum sequence length (prompt + response).
        eos_id: End-of-sequence token ID.
    """

    def __init__(
        self,
        samples: list[DPOSample],
        tokenizer: Any,
        max_seq_length: int = 4096,
        eos_id: int = 0,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.eos_id = eos_id

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]

        # Tokenize prompt and responses
        prompt_ids = self.tokenizer.text_to_ids(sample.prompt)
        chosen_ids = self.tokenizer.text_to_ids(sample.chosen_response)
        rejected_ids = self.tokenizer.text_to_ids(sample.rejected_response)

        # Construct full sequences: prompt + response + eos
        chosen_tokens = prompt_ids + chosen_ids + [self.eos_id]
        rejected_tokens = prompt_ids + rejected_ids + [self.eos_id]

        chosen_length = len(chosen_tokens)
        rejected_length = len(rejected_tokens)
        prompt_length = len(prompt_ids)

        # Check if sequences exceed max length
        ignore_example = (
            chosen_length > self.max_seq_length
            or rejected_length > self.max_seq_length
        )

        # Truncate if needed
        chosen_tokens = chosen_tokens[: self.max_seq_length]
        rejected_tokens = rejected_tokens[: self.max_seq_length]
        chosen_length = min(chosen_length, self.max_seq_length)
        rejected_length = min(rejected_length, self.max_seq_length)

        # Build labels: -100 for prompt tokens (loss mask), response token IDs for labels
        LABEL_PAD = -100
        chosen_labels = [LABEL_PAD] * prompt_length + chosen_ids + [self.eos_id]
        chosen_labels = chosen_labels[: self.max_seq_length]
        rejected_labels = [LABEL_PAD] * prompt_length + rejected_ids + [self.eos_id]
        rejected_labels = rejected_labels[: self.max_seq_length]

        # Pad sequences to max_seq_length
        pad_length_chosen = self.max_seq_length - len(chosen_tokens)
        pad_length_rejected = self.max_seq_length - len(rejected_tokens)

        chosen_tokens = chosen_tokens + [self.eos_id] * pad_length_chosen
        rejected_tokens = rejected_tokens + [self.eos_id] * pad_length_rejected
        chosen_labels = chosen_labels + [LABEL_PAD] * pad_length_chosen
        rejected_labels = rejected_labels + [LABEL_PAD] * pad_length_rejected

        return {
            "chosen": torch.tensor(chosen_tokens, dtype=torch.long),
            "rejected": torch.tensor(rejected_tokens, dtype=torch.long),
            "chosen_length": chosen_length,
            "rejected_length": rejected_length,
            "chosen_labels": torch.tensor(chosen_labels, dtype=torch.long),
            "rejected_labels": torch.tensor(rejected_labels, dtype=torch.long),
            "chosen_reward": sample.chosen_reward,
            "rejected_reward": sample.rejected_reward,
            "ignore_example": ignore_example,
        }


class DPODatasetBuilder:
    """Builds train and validation DPO datasets from JSONL files.

    This mirrors ``build_train_valid_test_dpo_datasets`` in
    ``nemo_aligner/data/nlp/builders.py``.

    Args:
        tokenizer: Tokenizer instance with ``text_to_ids`` method.
        max_seq_length: Maximum sequence length for tokenization.
        default_chosen_reward: Default reward for chosen responses.
        default_rejected_reward: Default reward for rejected responses.
    """

    def __init__(
        self,
        tokenizer: Any,
        max_seq_length: int = 4096,
        default_chosen_reward: float = 1.0,
        default_rejected_reward: float = 0.0,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.default_chosen_reward = default_chosen_reward
        self.default_rejected_reward = default_rejected_reward

    def build(
        self,
        train_file: str,
        val_file: Optional[str] = None,
    ) -> tuple[DPODataset, Optional[DPODataset]]:
        """Build train and optional validation datasets.

        Args:
            train_file: Path to training JSONL file.
            val_file: Path to validation JSONL file. None to skip.

        Returns:
            Tuple of (train_dataset, val_dataset). val_dataset is None
            if val_file is not provided.
        """
        eos_id = getattr(self.tokenizer, "eos_id", 0)

        train_samples = self._load_samples(train_file)
        train_ds = DPODataset(
            samples=train_samples,
            tokenizer=self.tokenizer,
            max_seq_length=self.max_seq_length,
            eos_id=eos_id,
        )

        val_ds = None
        if val_file:
            val_samples = self._load_samples(val_file)
            val_ds = DPODataset(
                samples=val_samples,
                tokenizer=self.tokenizer,
                max_seq_length=self.max_seq_length,
                eos_id=eos_id,
            )

        return train_ds, val_ds

    def _load_samples(self, file_path: str) -> list[DPOSample]:
        """Load and parse JSONL file into DPOSamples."""
        raw_data = load_jsonl(file_path)
        samples = []
        for i, raw in enumerate(raw_data):
            try:
                sample = parse_dpo_sample(
                    raw,
                    default_chosen_reward=self.default_chosen_reward,
                    default_rejected_reward=self.default_rejected_reward,
                )
                samples.append(sample)
            except KeyError as e:
                logger.warning(
                    "Skipping sample %d: missing required field %s", i, e
                )
        return samples
