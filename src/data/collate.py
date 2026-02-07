"""
Custom collation functions for DPO training batches.

Handles padding, attention mask generation, and position ID creation
for both standard and packed DPO datasets.

Source reference: nemo_aligner/algorithms/dpo.py (dpo_custom_collate)
"""

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def dpo_collate_fn(
    batch: list[dict],
    eos_id: int,
    reset_position_ids: bool = False,
    reset_attention_mask: bool = False,
    eod_mask_loss: bool = False,
    pad_length_to_multiple_of: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """Collate a batch of DPO samples into padded tensors.

    Takes individual samples from ``DPODataset.__getitem__`` and creates a
    batch with consistent shapes suitable for the DPO model forward pass.

    This mirrors ``dpo_custom_collate`` in ``nemo_aligner/algorithms/dpo.py``.

    Args:
        batch: List of dicts, each from ``DPODataset.__getitem__``.
        eos_id: End-of-sequence token ID used for padding.
        reset_position_ids: Reset position IDs at EOS boundaries.
        reset_attention_mask: Reset attention mask at EOS boundaries.
        eod_mask_loss: Mask loss at end-of-document tokens.
        pad_length_to_multiple_of: Pad sequence length to a multiple
            of this value for hardware efficiency.

    Returns:
        Dictionary with batched tensors:
            - ``chosen``: (B, L) chosen token IDs
            - ``rejected``: (B, L) rejected token IDs
            - ``chosen_length``: (B,) actual chosen sequence lengths
            - ``rejected_length``: (B,) actual rejected sequence lengths
            - ``chosen_labels``: (B, L) labels for chosen (-100 masked)
            - ``rejected_labels``: (B, L) labels for rejected (-100 masked)
            - ``chosen_rewards``: (B,) ground truth chosen rewards
            - ``rejected_rewards``: (B,) ground truth rejected rewards
            - ``attention_mask``: (B, 1, L, L) causal attention mask
            - ``position_ids``: (B, L) position indices
    """
    # Extract fields from batch
    chosen = torch.stack([s["chosen"] for s in batch])
    rejected = torch.stack([s["rejected"] for s in batch])
    chosen_lengths = torch.tensor([s["chosen_length"] for s in batch], dtype=torch.long)
    rejected_lengths = torch.tensor(
        [s["rejected_length"] for s in batch], dtype=torch.long
    )
    chosen_labels = torch.stack([s["chosen_labels"] for s in batch])
    rejected_labels = torch.stack([s["rejected_labels"] for s in batch])
    chosen_rewards = torch.tensor(
        [s["chosen_reward"] for s in batch], dtype=torch.float32
    )
    rejected_rewards = torch.tensor(
        [s["rejected_reward"] for s in batch], dtype=torch.float32
    )

    # Determine sequence length (already padded to max_seq_length by dataset)
    seq_length = chosen.shape[1]

    # Optionally pad to a multiple of pad_length_to_multiple_of
    if pad_length_to_multiple_of is not None and pad_length_to_multiple_of > 1:
        remainder = seq_length % pad_length_to_multiple_of
        if remainder != 0:
            pad_amount = pad_length_to_multiple_of - remainder
            pad_shape = (chosen.shape[0], pad_amount)

            chosen = torch.cat(
                [chosen, torch.full(pad_shape, eos_id, dtype=torch.long)], dim=1
            )
            rejected = torch.cat(
                [rejected, torch.full(pad_shape, eos_id, dtype=torch.long)], dim=1
            )
            chosen_labels = torch.cat(
                [chosen_labels, torch.full(pad_shape, -100, dtype=torch.long)], dim=1
            )
            rejected_labels = torch.cat(
                [rejected_labels, torch.full(pad_shape, -100, dtype=torch.long)], dim=1
            )
            seq_length = chosen.shape[1]

    # Create causal attention mask: (B, 1, L, L)
    attention_mask = torch.tril(
        torch.ones(seq_length, seq_length, dtype=torch.bool)
    ).unsqueeze(0).unsqueeze(0).expand(chosen.shape[0], 1, seq_length, seq_length)

    # Create position IDs: (B, L)
    position_ids = torch.arange(seq_length, dtype=torch.long).unsqueeze(0).expand(
        chosen.shape[0], seq_length
    )

    return {
        "chosen": chosen,
        "rejected": rejected,
        "chosen_length": chosen_lengths,
        "rejected_length": rejected_lengths,
        "chosen_labels": chosen_labels,
        "rejected_labels": rejected_labels,
        "chosen_rewards": chosen_rewards,
        "rejected_rewards": rejected_rewards,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
