#!/usr/bin/env python3
"""
DPO Model Evaluation

Evaluates a DPO-trained model by computing preference metrics on a
held-out test set: accuracy, reward gaps, and loss values.

Usage:
    python scripts/evaluate.py \\
        --checkpoint /path/to/checkpoint.pt \\
        --test-data /path/to/test.jsonl \\
        --config config/default.yaml

    python scripts/evaluate.py --help

Source reference: nemo_aligner/algorithms/dpo.py (DPOTrainer.run_validation)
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


def evaluate_standalone(
    checkpoint_path: str,
    test_data_path: str,
    config_path: str,
    batch_size: int = 4,
    max_samples: int = -1,
) -> dict[str, float]:
    """Evaluate a DPO checkpoint on test data.

    Args:
        checkpoint_path: Path to the saved checkpoint.
        test_data_path: Path to test JSONL file.
        config_path: Path to training config for model settings.
        batch_size: Evaluation batch size.
        max_samples: Maximum samples to evaluate (-1 for all).

    Returns:
        Dictionary of evaluation metrics.
    """
    import torch
    from functools import partial
    from torch.utils.data import DataLoader

    from src.data.collate import dpo_collate_fn
    from src.data.dataset import DPODatasetBuilder
    from src.models.dpo_model import DPOModel
    from src.utils.config import load_config

    cfg = load_config(config_path)

    # Load model
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = "gpt2"
        base_model = AutoModelForCausalLM.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        class TokenizerWrapper:
            def __init__(self, hf_tokenizer):
                self.tokenizer = hf_tokenizer
                self.eos_id = hf_tokenizer.eos_token_id or 0

            def text_to_ids(self, text):
                return self.tokenizer.encode(text, add_special_tokens=False)

        wrapped_tokenizer = TokenizerWrapper(tokenizer)
    except ImportError:
        logger.error("Evaluation requires 'transformers'. Install with: pip install transformers")
        sys.exit(1)

    from omegaconf import OmegaConf

    dpo_cfg = OmegaConf.select(cfg, "model.dpo", default={})
    dpo_model = DPOModel(
        model=base_model,
        ref_policy_kl_penalty=dpo_cfg.get("ref_policy_kl_penalty", 0.2),
        preference_loss=dpo_cfg.get("preference_loss", "dpo"),
        use_peft=False,
    )

    # Load checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        dpo_model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Loaded checkpoint: %s", checkpoint_path)
    else:
        logger.warning("Checkpoint not found: %s. Using untrained model.", checkpoint_path)

    dpo_model = dpo_model.to(device)
    dpo_model.save_reference_policy()
    dpo_model.eval()

    # Build dataset
    seq_length = OmegaConf.select(cfg, "model.data.seq_length", default=512)
    builder = DPODatasetBuilder(
        tokenizer=wrapped_tokenizer, max_seq_length=seq_length
    )
    test_ds, _ = builder.build(test_data_path)

    if max_samples > 0:
        test_ds.samples = test_ds.samples[:max_samples]

    collate = partial(dpo_collate_fn, eos_id=wrapped_tokenizer.eos_id)
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate
    )

    # Evaluate
    all_metrics: list[dict[str, float]] = []

    with torch.no_grad():
        for batch in test_loader:
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            ref_chosen = dpo_model.compute_reference_log_probs(
                batch["chosen"], batch["chosen_labels"], batch.get("attention_mask")
            )
            ref_rejected = dpo_model.compute_reference_log_probs(
                batch["rejected"], batch["rejected_labels"], batch.get("attention_mask")
            )

            _, metrics = dpo_model.get_loss_and_metrics(
                batch, ref_chosen, ref_rejected, forward_only=True
            )
            all_metrics.append(metrics)

    # Aggregate
    aggregated = {}
    if all_metrics:
        for key in all_metrics[0]:
            values = [m[key] for m in all_metrics]
            aggregated[key] = sum(values) / len(values)

    return aggregated


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a DPO-trained model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--test-data", type=str, required=True, help="Path to test JSONL file"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Evaluation batch size (default: 4)"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=-1,
        help="Max samples to evaluate, -1 for all (default: -1)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save evaluation results as JSON",
    )

    args = parser.parse_args()
    setup_logging()

    metrics = evaluate_standalone(
        checkpoint_path=args.checkpoint,
        test_data_path=args.test_data,
        config_path=args.config,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
    )

    logger.info("=== Evaluation Results ===")
    for key, value in metrics.items():
        logger.info("  %s: %.4f", key, value)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info("Results saved to: %s", args.output)


if __name__ == "__main__":
    main()
