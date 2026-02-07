"""Tests for DPO dataset loading and collation."""

import json
import tempfile
from pathlib import Path

import pytest
import torch

from src.data.dataset import (
    DPODataset,
    DPODatasetBuilder,
    DPOSample,
    load_jsonl,
    parse_dpo_sample,
)
from src.data.collate import dpo_collate_fn


def _create_temp_jsonl(samples: list[dict]) -> str:
    """Create a temporary JSONL file with the given samples."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)
    for sample in samples:
        tmp.write(json.dumps(sample) + "\n")
    tmp.close()
    return tmp.name


SAMPLE_DATA = [
    {
        "prompt": "What is Python?",
        "chosen_response": "Python is a programming language.",
        "rejected_response": "Python is a snake.",
    },
    {
        "prompt": "What is 2+2?",
        "chosen_response": "4",
        "rejected_response": "5",
    },
    {
        "prompt": "Hello",
        "chosen_response": "Hi there! How can I help?",
        "rejected_response": "Go away.",
        "chosen_reward": 0.9,
        "rejected_reward": 0.1,
    },
]


class TestLoadJsonl:
    def test_load_valid(self):
        path = _create_temp_jsonl(SAMPLE_DATA)
        result = load_jsonl(path)
        assert len(result) == 3
        assert result[0]["prompt"] == "What is Python?"
        Path(path).unlink()

    def test_load_nonexistent(self):
        with pytest.raises(FileNotFoundError):
            load_jsonl("/nonexistent/path.jsonl")

    def test_load_empty_lines(self):
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)
        tmp.write(json.dumps(SAMPLE_DATA[0]) + "\n")
        tmp.write("\n")
        tmp.write(json.dumps(SAMPLE_DATA[1]) + "\n")
        tmp.close()
        result = load_jsonl(tmp.name)
        assert len(result) == 2
        Path(tmp.name).unlink()


class TestParseDpoSample:
    def test_basic_parse(self):
        sample = parse_dpo_sample(SAMPLE_DATA[0])
        assert sample.prompt == "What is Python?"
        assert sample.chosen_response == "Python is a programming language."
        assert sample.rejected_response == "Python is a snake."
        assert sample.chosen_reward == 1.0
        assert sample.rejected_reward == 0.0

    def test_with_rewards(self):
        sample = parse_dpo_sample(SAMPLE_DATA[2])
        assert sample.chosen_reward == 0.9
        assert sample.rejected_reward == 0.1

    def test_missing_field(self):
        with pytest.raises(KeyError):
            parse_dpo_sample({"prompt": "test"})

    def test_conversation_format(self):
        raw = {
            "prompt": [
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "Be helpful"},
            ],
            "chosen_response": "Hi!",
            "rejected_response": "Bye.",
        }
        sample = parse_dpo_sample(raw)
        assert "user: Hello" in sample.prompt
        assert "system: Be helpful" in sample.prompt


class TestDPODataset:
    def _make_tokenizer(self):
        """Create a simple test tokenizer."""

        class SimpleTokenizer:
            eos_id = 0

            def text_to_ids(self, text):
                # Simple char-level tokenization for testing
                return [ord(c) % 256 for c in text]

        return SimpleTokenizer()

    def test_getitem(self):
        tokenizer = self._make_tokenizer()
        samples = [
            DPOSample(
                prompt="Hi",
                chosen_response="Hello",
                rejected_response="Bye",
            )
        ]
        dataset = DPODataset(samples, tokenizer, max_seq_length=64, eos_id=0)
        item = dataset[0]

        assert "chosen" in item
        assert "rejected" in item
        assert "chosen_length" in item
        assert "rejected_length" in item
        assert "chosen_labels" in item
        assert "rejected_labels" in item
        assert item["chosen"].shape == (64,)
        assert item["rejected"].shape == (64,)

    def test_truncation(self):
        tokenizer = self._make_tokenizer()
        samples = [
            DPOSample(
                prompt="A" * 100,
                chosen_response="B" * 100,
                rejected_response="C" * 100,
            )
        ]
        dataset = DPODataset(samples, tokenizer, max_seq_length=32, eos_id=0)
        item = dataset[0]

        assert item["chosen"].shape == (32,)
        assert item["ignore_example"] is True


class TestDpoCollateFn:
    def _make_batch(self, batch_size=2, seq_len=16):
        """Create a dummy batch for testing."""
        batch = []
        for _ in range(batch_size):
            length = seq_len - 2  # Leave room for padding
            batch.append(
                {
                    "chosen": torch.randint(1, 100, (seq_len,)),
                    "rejected": torch.randint(1, 100, (seq_len,)),
                    "chosen_length": length,
                    "rejected_length": length,
                    "chosen_labels": torch.cat(
                        [torch.full((4,), -100), torch.randint(1, 100, (seq_len - 4,))]
                    ),
                    "rejected_labels": torch.cat(
                        [torch.full((4,), -100), torch.randint(1, 100, (seq_len - 4,))]
                    ),
                    "chosen_reward": 1.0,
                    "rejected_reward": 0.0,
                }
            )
        return batch

    def test_basic_collate(self):
        batch = self._make_batch()
        result = dpo_collate_fn(batch, eos_id=0)

        assert result["chosen"].shape == (2, 16)
        assert result["rejected"].shape == (2, 16)
        assert result["attention_mask"].shape == (2, 1, 16, 16)
        assert result["position_ids"].shape == (2, 16)
        assert result["chosen_length"].shape == (2,)
        assert result["chosen_rewards"].shape == (2,)

    def test_causal_mask(self):
        batch = self._make_batch(batch_size=1, seq_len=4)
        result = dpo_collate_fn(batch, eos_id=0)

        mask = result["attention_mask"][0, 0]
        # Should be lower triangular (causal)
        assert mask[0, 1] == False  # Can't attend to future
        assert mask[1, 0] == True  # Can attend to past
        assert mask[2, 2] == True  # Can attend to self
