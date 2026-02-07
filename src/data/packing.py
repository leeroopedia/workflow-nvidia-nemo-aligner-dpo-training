"""
Sequence packing utilities for DPO datasets.

Packs multiple preference pairs into longer sequences to reduce
padding waste and improve GPU utilization during training.

Source reference: examples/nlp/data/dpo/prepare_packed_dpo_dataset.py
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PackingConfig:
    """Configuration for sequence packing.

    Args:
        pack_sizes: List of target sequence lengths for bin packing.
            Should be at least 2x encoder_seq_length.
        packing_algorithm: Algorithm for bin packing.
            ``first_fit_decreasing`` for optimal packing,
            ``first_fit_shuffle`` for randomized order.
        seed: Random seed for reproducibility.
    """

    pack_sizes: list[int]
    packing_algorithm: str = "first_fit_decreasing"
    seed: int = 1234


def create_length_histogram(
    sequences: list[dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    """Group sequences by their total length.

    Args:
        sequences: List of tokenized DPO samples, each containing
            ``input_ids``, ``labels``, ``reward``, and ``lengths``.

    Returns:
        Dictionary mapping sequence length to list of sequences
        with that length.
    """
    histogram: dict[int, list[dict[str, Any]]] = {}
    for seq in sequences:
        length = seq["lengths"]
        if length not in histogram:
            histogram[length] = []
        histogram[length].append(seq)
    return histogram


def first_fit_decreasing(
    lengths: list[int], bin_capacity: int
) -> list[list[int]]:
    """First Fit Decreasing bin packing algorithm.

    Sorts items by decreasing size, then places each item in the first
    bin that has room. Creates a new bin if no existing bin fits.

    Args:
        lengths: List of sequence lengths to pack.
        bin_capacity: Maximum capacity of each bin.

    Returns:
        List of bins, where each bin is a list of lengths assigned to it.
    """
    sorted_lengths = sorted(lengths, reverse=True)
    bins: list[list[int]] = []
    bin_remaining: list[int] = []

    for length in sorted_lengths:
        if length > bin_capacity:
            logger.warning(
                "Sequence length %d exceeds bin capacity %d; skipping.",
                length, bin_capacity,
            )
            continue

        placed = False
        for i, remaining in enumerate(bin_remaining):
            if remaining >= length:
                bins[i].append(length)
                bin_remaining[i] -= length
                placed = True
                break

        if not placed:
            bins.append([length])
            bin_remaining.append(bin_capacity - length)

    return bins


def first_fit_shuffle(
    lengths: list[int], bin_capacity: int, rng: np.random.RandomState
) -> list[list[int]]:
    """First Fit bin packing with shuffled input order.

    Like first-fit-decreasing but shuffles the input for randomization,
    which can help with training dynamics.

    Args:
        lengths: List of sequence lengths to pack.
        bin_capacity: Maximum capacity of each bin.
        rng: NumPy random state for reproducibility.

    Returns:
        List of bins, where each bin is a list of lengths assigned to it.
    """
    shuffled = list(lengths)
    rng.shuffle(shuffled)

    bins: list[list[int]] = []
    bin_remaining: list[int] = []

    for length in shuffled:
        if length > bin_capacity:
            continue

        placed = False
        for i, remaining in enumerate(bin_remaining):
            if remaining >= length:
                bins[i].append(length)
                bin_remaining[i] -= length
                placed = True
                break

        if not placed:
            bins.append([length])
            bin_remaining.append(bin_capacity - length)

    return bins


def fill_packing_assignments(
    assignments: list[list[int]],
    histogram: dict[int, list[dict[str, Any]]],
    pack_size: int,
) -> list[dict[str, Any]]:
    """Fill packing assignments with actual sequence data.

    Takes the bin assignments from a packing algorithm and retrieves
    the corresponding sequences from the histogram, concatenating
    them into packed samples.

    Args:
        assignments: Bin assignments from the packing algorithm.
        histogram: Length-grouped sequences.
        pack_size: Target packed sequence length.

    Returns:
        List of packed samples, each containing concatenated sequences
        with ``seq_boundaries`` to track where individual sequences
        start and end.
    """
    packed_samples = []

    for bin_lengths in assignments:
        input_ids = []
        labels = []
        rewards = []
        seq_boundaries = [0]

        for length in bin_lengths:
            if length not in histogram or not histogram[length]:
                continue

            seq = histogram[length].pop(0)
            input_ids.extend(seq["input_ids"][:length])
            labels.extend(seq["labels"][:length])
            rewards.append(seq["reward"])
            seq_boundaries.append(seq_boundaries[-1] + length)

        if not input_ids:
            continue

        # Pad to pack_size
        pad_length = pack_size - len(input_ids)
        if pad_length > 0:
            input_ids.extend([0] * pad_length)
            labels.extend([-100] * pad_length)

        packed_samples.append(
            {
                "input_ids": np.array(input_ids, dtype=np.int64),
                "labels": np.array(labels, dtype=np.int64),
                "rewards": np.array(rewards, dtype=np.float32),
                "seq_boundaries": np.array(seq_boundaries, dtype=np.int64),
                "lengths": np.array(
                    [b - a for a, b in zip(seq_boundaries[:-1], seq_boundaries[1:])],
                    dtype=np.int64,
                ),
            }
        )

    return packed_samples


def pack_dpo_sequences(
    tokenized_sequences: list[dict[str, Any]],
    config: PackingConfig,
    output_dir: Optional[str] = None,
) -> dict[int, list[dict[str, Any]]]:
    """Pack tokenized DPO sequences into bins for efficient training.

    This is the main entry point for sequence packing, mirroring the
    ``prepare_packed_dpo_dataset.py`` script from NeMo Aligner.

    Args:
        tokenized_sequences: List of tokenized DPO samples with keys
            ``input_ids``, ``labels``, ``reward``, ``lengths``.
        config: Packing configuration.
        output_dir: If provided, save packed datasets as ``.npy`` files.

    Returns:
        Dictionary mapping pack_size to list of packed samples.
    """
    rng = np.random.RandomState(config.seed)
    histogram = create_length_histogram(tokenized_sequences)
    all_lengths = [seq["lengths"] for seq in tokenized_sequences]

    results: dict[int, list[dict[str, Any]]] = {}

    for pack_size in config.pack_sizes:
        logger.info(
            "Packing %d sequences into bins of size %d", len(all_lengths), pack_size
        )

        # Choose packing algorithm
        if config.packing_algorithm == "first_fit_decreasing":
            assignments = first_fit_decreasing(all_lengths, pack_size)
        elif config.packing_algorithm == "first_fit_shuffle":
            assignments = first_fit_shuffle(all_lengths, pack_size, rng)
        else:
            raise ValueError(
                f"Unknown packing algorithm: {config.packing_algorithm}. "
                f"Choose 'first_fit_decreasing' or 'first_fit_shuffle'."
            )

        # Rebuild histogram for each pack_size (sequences are consumed)
        histogram = create_length_histogram(tokenized_sequences)
        packed = fill_packing_assignments(assignments, histogram, pack_size)

        logger.info(
            "Packed into %d bins (%.1f%% utilization)",
            len(packed),
            100.0 * sum(all_lengths) / (len(packed) * pack_size) if packed else 0,
        )

        results[pack_size] = packed

        # Optionally save to disk
        if output_dir:
            out_path = Path(output_dir) / f"packed_{pack_size}_seed{config.seed}.npy"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(out_path), np.array(packed, dtype=object), allow_pickle=True)
            logger.info("Saved packed dataset to %s", out_path)

    return results
