#!/usr/bin/env python3
"""
DPO Training Entry Point

Launches Direct Preference Optimization training using NeMo Aligner.
This is the main entry point that orchestrates the full training pipeline:
loading the model, preparing data, configuring the trainer, and running
the DPO optimization loop.

Usage:
    # With NeMo Aligner (production - multi-GPU):
    python scripts/train.py --config config/default.yaml \\
        model.restore_from_path=/path/to/sft_model.nemo \\
        model.data.train_ds.file_path=/path/to/train.jsonl \\
        model.data.validation_ds.file_path=/path/to/val.jsonl

    # With NeMo Aligner + LoRA:
    python scripts/train.py --config config/experiments/lora_dpo.yaml \\
        model.restore_from_path=/path/to/sft_model.nemo \\
        model.data.train_ds.file_path=/path/to/train.jsonl

    # Standalone (for testing/development without NeMo):
    python scripts/train.py --standalone --config config/default.yaml \\
        model.data.train_ds.file_path=/path/to/train.jsonl

    # Show all options:
    python scripts/train.py --help

Source reference: examples/nlp/gpt/train_gpt_dpo.py
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, merge_cli_args, validate_config
from src.utils.helpers import set_seed, setup_logging

logger = logging.getLogger(__name__)


def train_with_nemo(cfg):
    """Run DPO training using NeMo Aligner infrastructure.

    This is the production training path that uses NeMo's distributed
    training, Megatron model parallelism, and checkpoint management.

    Mirrors the flow in ``examples/nlp/gpt/train_gpt_dpo.py``.

    Args:
        cfg: OmegaConf DictConfig with full training configuration.
    """
    from omegaconf import OmegaConf

    # NeMo imports
    from nemo.utils import logging as nemo_logging
    from nemo.utils.exp_manager import exp_manager
    from nemo_aligner.algorithms.dpo import DPOTrainer, dpo_custom_collate
    from nemo_aligner.data.nlp.builders import (
        build_dataloader,
        build_train_valid_test_dpo_datasets,
        build_train_valid_test_dpo_packed_datasets,
    )
    from nemo_aligner.models.nlp.gpt.megatron_gpt_dpo_model import (
        MegatronGPTDPOModel,
    )
    from nemo_aligner.utils.distributed import Timer as DistributedTimer
    from nemo_aligner.utils.train_script_utils import (
        CustomLoggerWrapper,
        add_custom_checkpoint_callback,
        extract_optimizer_scheduler_from_ptl_model,
        init_distributed,
        init_peft,
        resolve_and_create_trainer,
        retrieve_custom_trainer_state_dict,
    )
    from nemo_aligner.utils.utils import (
        load_and_override_model_config,
        load_from_nemo,
        retrieve_model_state_dict_in_cpu,
    )

    logger.info("Starting NeMo Aligner DPO training pipeline...")

    # Step 1: Load pretrained model configuration
    logger.info("Step 1/5: Loading pretrained model configuration...")
    model_cfg = load_and_override_model_config(
        cfg.model.restore_from_path,
        cfg.model,
    )

    # Step 2: Create trainer and experiment manager
    logger.info("Step 2/5: Creating trainer and experiment manager...")
    trainer = resolve_and_create_trainer(cfg, "dpo")
    exp_manager(trainer, cfg.exp_manager)
    nemo_logging.info(f"DPO experiment directory: {trainer.log_dir}")

    # Step 3: Load model and optionally init PEFT
    logger.info("Step 3/5: Loading model...")
    ptl_model = load_from_nemo(
        MegatronGPTDPOModel,
        model_cfg,
        trainer,
        strict=True,
        restore_path=cfg.model.restore_from_path,
    )

    # Initialize PEFT if configured
    peft_scheme = cfg.model.peft.get("peft_scheme", "none")
    if peft_scheme != "none":
        ptl_model = init_peft(trainer, ptl_model, cfg)
        logger.info("Initialized PEFT with scheme: %s", peft_scheme)
    else:
        # For full-parameter training, save reference policy on CPU
        ref_policy_state_dict = retrieve_model_state_dict_in_cpu(
            ptl_model, megatron_amp_O2=cfg.model.get("megatron_amp_O2", True)
        )
        ptl_model.ref_policy_state_dict = ref_policy_state_dict
        logger.info("Saved reference policy state dict to CPU.")

    # Restore trainer state if resuming
    trainer_restore_path = trainer.ckpt_path
    if trainer_restore_path:
        custom_state = retrieve_custom_trainer_state_dict(trainer)
        if custom_state:
            logger.info("Resuming from checkpoint: %s", trainer_restore_path)

    # Step 4: Build datasets and dataloaders
    logger.info("Step 4/5: Building datasets and dataloaders...")
    init_distributed(trainer, ptl_model, cfg.model.get("megatron_amp_O2", True))

    data_impl = cfg.model.data.get("data_impl", "jsonl")
    if data_impl == "packed_jsonl":
        train_ds, val_ds, _ = build_train_valid_test_dpo_packed_datasets(
            cfg=cfg.model,
            data_prefix=cfg.model.data.data_prefix,
            data_impl=data_impl,
            splits_string=cfg.model.data.get("splits_string", "990,9,1"),
            train_valid_test_num_samples=[
                cfg.trainer.dpo.get("max_steps", -1) * cfg.model.global_batch_size,
                1e6,
                1e6,
            ],
            seq_length=cfg.model.data.seq_length,
            seed=cfg.model.seed,
            tokenizer=ptl_model.tokenizer,
        )
        from nemo_aligner.data.nlp.datasets import DPOPackedDataset
        collate_fn = DPOPackedDataset.global_collate_fn
    else:
        train_ds, val_ds, _ = build_train_valid_test_dpo_datasets(
            cfg=cfg.model,
            data_prefix=cfg.model.data.data_prefix,
            data_impl=data_impl,
            splits_string=cfg.model.data.get("splits_string", "990,9,1"),
            train_valid_test_num_samples=[
                cfg.trainer.dpo.get("max_steps", -1) * cfg.model.global_batch_size,
                1e6,
                1e6,
            ],
            seq_length=cfg.model.data.seq_length,
            seed=cfg.model.seed,
            tokenizer=ptl_model.tokenizer,
        )
        collate_fn = dpo_custom_collate

    train_dataloader = build_dataloader(
        cfg=cfg,
        dataset=train_ds,
        consumed_samples=0,
        mbs=cfg.model.micro_batch_size,
        gbs=cfg.model.global_batch_size,
        drop_last=True,
        pad_samples_to_global_batch_size=True,
        collate_fn=collate_fn,
    )

    val_dataloader = None
    if val_ds:
        val_dataloader = build_dataloader(
            cfg=cfg,
            dataset=val_ds,
            consumed_samples=0,
            mbs=cfg.model.micro_batch_size,
            gbs=cfg.model.global_batch_size,
            drop_last=True,
            pad_samples_to_global_batch_size=True,
            collate_fn=collate_fn,
        )

    # Step 5: Launch DPO training
    logger.info("Step 5/5: Launching DPO training...")
    optimizer, scheduler = extract_optimizer_scheduler_from_ptl_model(ptl_model)

    ckpt_callback = add_custom_checkpoint_callback(trainer, ptl_model)
    custom_logger = CustomLoggerWrapper(trainer.loggers)
    timer = DistributedTimer(cfg.trainer.dpo.get("max_time", None))

    dpo_trainer = DPOTrainer(
        cfg=cfg.trainer.dpo,
        model=ptl_model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        test_dataloader=None,
        collate_fn=collate_fn,
        logger=custom_logger,
        ckpt_callback=ckpt_callback,
        run_timer=timer,
    )

    # Restore trainer state if resuming
    if trainer_restore_path and custom_state:
        dpo_trainer.load_state_dict(custom_state)

    dpo_trainer.fit()
    logger.info("DPO training completed successfully!")


def train_standalone(cfg):
    """Run a standalone DPO training demonstration.

    This is a simplified training path for testing and development
    that does not require the full NeMo/Megatron infrastructure.
    Uses a small GPT-2 model from HuggingFace as a stand-in.

    Args:
        cfg: OmegaConf DictConfig with training configuration.
    """
    import torch
    from omegaconf import OmegaConf

    from src.data.dataset import DPODatasetBuilder
    from src.data.collate import dpo_collate_fn
    from src.models.dpo_model import DPOModel
    from src.training.trainer import DPOTrainer, TrainerConfig

    logger.info("Running standalone DPO training (development mode)...")

    # Check for data
    train_path = OmegaConf.select(cfg, "model.data.train_ds.file_path")
    val_path = OmegaConf.select(cfg, "model.data.validation_ds.file_path")

    if not train_path:
        logger.error(
            "Training data path not set. Use: "
            "model.data.train_ds.file_path=/path/to/train.jsonl"
        )
        sys.exit(1)

    # Load a small model for demonstration
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = "gpt2"
        logger.info("Loading model: %s", model_name)
        base_model = AutoModelForCausalLM.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Wrap tokenizer for compatibility
        class TokenizerWrapper:
            def __init__(self, hf_tokenizer):
                self.tokenizer = hf_tokenizer
                self.eos_id = hf_tokenizer.eos_token_id or 0

            def text_to_ids(self, text):
                return self.tokenizer.encode(text, add_special_tokens=False)

        wrapped_tokenizer = TokenizerWrapper(tokenizer)
    except ImportError:
        logger.error(
            "Standalone mode requires 'transformers' package. "
            "Install with: pip install transformers"
        )
        sys.exit(1)

    # Build datasets
    seq_length = OmegaConf.select(cfg, "model.data.seq_length", default=512)
    builder = DPODatasetBuilder(
        tokenizer=wrapped_tokenizer,
        max_seq_length=seq_length,
    )
    train_ds, val_ds = builder.build(train_path, val_path)
    logger.info("Train dataset: %d samples", len(train_ds))
    if val_ds:
        logger.info("Val dataset: %d samples", len(val_ds))

    # Create dataloaders
    from functools import partial
    from torch.utils.data import DataLoader

    collate = partial(dpo_collate_fn, eos_id=wrapped_tokenizer.eos_id)

    mbs = OmegaConf.select(cfg, "model.micro_batch_size", default=1)
    train_loader = DataLoader(
        train_ds, batch_size=mbs, shuffle=True, collate_fn=collate
    )
    val_loader = None
    if val_ds:
        val_loader = DataLoader(
            val_ds, batch_size=mbs, shuffle=False, collate_fn=collate
        )

    # Create DPO model wrapper
    dpo_cfg = OmegaConf.select(cfg, "model.dpo", default={})
    dpo_model = DPOModel(
        model=base_model,
        ref_policy_kl_penalty=dpo_cfg.get("ref_policy_kl_penalty", 0.2),
        preference_loss=dpo_cfg.get("preference_loss", "dpo"),
        preference_loss_weight=dpo_cfg.get("preference_loss_weight", 1.0),
        sft_loss_weight=dpo_cfg.get("sft_loss_weight", 0.0),
        gt_reward_scale=dpo_cfg.get("gt_reward_scale", 1.0),
        use_peft=False,
    )

    # Save reference policy
    dpo_model.save_reference_policy()

    # Set up optimizer
    optim_cfg = OmegaConf.select(cfg, "model.optim", default={})
    optimizer = torch.optim.AdamW(
        dpo_model.parameters(),
        lr=optim_cfg.get("lr", 5e-7),
        weight_decay=optim_cfg.get("weight_decay", 0.01),
        betas=tuple(optim_cfg.get("betas", [0.9, 0.98])),
    )

    # Set up trainer
    trainer_dpo_cfg = OmegaConf.select(cfg, "trainer.dpo", default={})
    trainer_config = TrainerConfig(
        max_epochs=trainer_dpo_cfg.get("max_epochs", 1),
        max_steps=trainer_dpo_cfg.get("max_steps", -1),
        gradient_clip_val=trainer_dpo_cfg.get("gradient_clip_val", 1.0),
        val_check_interval=trainer_dpo_cfg.get("val_check_interval", 0.1),
        save_interval=trainer_dpo_cfg.get("save_interval", 100),
        limit_val_batches=trainer_dpo_cfg.get("limit_val_batches", 100),
        output_dir=OmegaConf.select(cfg, "exp_manager.exp_dir", default="./results"),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dpo_model = dpo_model.to(device)

    trainer = DPOTrainer(
        config=trainer_config,
        model=dpo_model,
        optimizer=optimizer,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
    )

    # Run training
    results = trainer.fit()
    logger.info("Training results: %s", results)


def main():
    parser = argparse.ArgumentParser(
        description="DPO Training - Direct Preference Optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Run in standalone mode (without NeMo Aligner). "
        "Uses HuggingFace GPT-2 for testing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and exit without training.",
    )

    # Parse known args; remaining are treated as config overrides
    args, overrides = parser.parse_known_args()

    setup_logging()

    # Load and merge configuration
    logger.info("Loading configuration from: %s", args.config)
    cfg = load_config(args.config)
    if overrides:
        cfg = merge_cli_args(cfg, overrides)
        logger.info("Applied %d CLI overrides.", len(overrides))

    # Set seed
    seed = cfg.get("model", {}).get("seed", 1234)
    set_seed(seed)

    # Dry run: validate and exit
    if args.dry_run:
        errors = validate_config(cfg)
        if errors:
            for err in errors:
                logger.error("Config error: %s", err)
            sys.exit(1)
        logger.info("Configuration is valid.")
        from omegaconf import OmegaConf
        print(OmegaConf.to_yaml(cfg))
        sys.exit(0)

    # Run training
    if args.standalone:
        train_standalone(cfg)
    else:
        train_with_nemo(cfg)


if __name__ == "__main__":
    main()
