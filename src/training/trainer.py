"""
DPO Trainer implementation.

Manages the complete DPO training loop including reference policy
log-probability computation, gradient updates, validation, checkpointing,
and metric logging.

Source reference: nemo_aligner/algorithms/dpo.py (DPOTrainer)
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.dpo_model import DPOModel

logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    """Configuration for the DPO trainer.

    Args:
        max_epochs: Maximum number of training epochs.
        max_steps: Maximum training steps (-1 for unlimited).
        gradient_clip_val: Maximum gradient norm for clipping.
        val_check_interval: Validate every N steps (int) or fraction of epoch (float).
        save_interval: Save checkpoint every N steps.
        limit_val_batches: Maximum number of validation batches.
        log_interval: Log metrics every N steps.
        output_dir: Directory for checkpoints and logs.
    """

    max_epochs: int = 1
    max_steps: int = -1
    gradient_clip_val: float = 1.0
    val_check_interval: float = 0.1
    save_interval: int = 100
    limit_val_batches: int = 100
    log_interval: int = 10
    output_dir: str = "./results"


class DPOTrainer:
    """Trainer for Direct Preference Optimization.

    Implements the DPO training loop as described in Rafailov et al. (2023).
    The training flow:

    1. For each batch, compute reference policy log-probabilities
       (either by swapping weights or disabling PEFT adapters).
    2. Compute policy log-probabilities under the current model.
    3. Compute the DPO/IPO/RPO loss from the log-probability ratios.
    4. Update model parameters via gradient descent.
    5. Periodically validate and save checkpoints.

    This mirrors ``DPOTrainer`` from ``nemo_aligner/algorithms/dpo.py``.

    Args:
        config: Trainer configuration.
        model: DPO model wrapper with reference policy support.
        optimizer: PyTorch optimizer.
        scheduler: Learning rate scheduler (optional).
        train_dataloader: Training data loader.
        val_dataloader: Validation data loader (optional).
        collate_fn: Custom collation function for batches.
    """

    def __init__(
        self,
        config: TrainerConfig,
        model: DPOModel,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        train_dataloader: Optional[DataLoader] = None,
        val_dataloader: Optional[DataLoader] = None,
        collate_fn: Optional[Callable] = None,
    ) -> None:
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.collate_fn = collate_fn

        # Training state
        self.global_step = 0
        self.consumed_samples = 0
        self.current_epoch = 0
        self._training_metrics: list[dict[str, float]] = []

        # Output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def fit(self) -> dict[str, Any]:
        """Run the complete DPO training loop.

        Returns:
            Dictionary with final training metrics and checkpoint path.
        """
        if self.train_dataloader is None:
            raise RuntimeError("Training dataloader not set.")

        logger.info("Starting DPO training...")
        logger.info(
            "  max_epochs=%d, max_steps=%d, grad_clip=%.2f",
            self.config.max_epochs,
            self.config.max_steps,
            self.config.gradient_clip_val,
        )

        device = next(self.model.parameters()).device
        total_steps_per_epoch = len(self.train_dataloader)

        # Compute validation interval in steps
        if isinstance(self.config.val_check_interval, float) and self.config.val_check_interval < 1.0:
            val_interval_steps = max(1, int(total_steps_per_epoch * self.config.val_check_interval))
        else:
            val_interval_steps = int(self.config.val_check_interval)

        for epoch in range(self.config.max_epochs):
            self.current_epoch = epoch
            logger.info("=== Epoch %d/%d ===", epoch + 1, self.config.max_epochs)

            self.model.train()
            epoch_metrics = []

            progress_bar = tqdm(
                self.train_dataloader,
                desc=f"Epoch {epoch + 1}",
                total=total_steps_per_epoch,
            )

            for batch in progress_bar:
                if self.config.max_steps > 0 and self.global_step >= self.config.max_steps:
                    logger.info("Reached max_steps=%d. Stopping.", self.config.max_steps)
                    break

                # Move batch to device
                batch = self._to_device(batch, device)

                # Step 1: Compute reference log-probs (no grad)
                ref_chosen_logprobs, ref_rejected_logprobs = (
                    self._compute_ref_logprobs(batch)
                )

                # Step 2: Train step
                loss, metrics = self._train_single_step(
                    batch, ref_chosen_logprobs, ref_rejected_logprobs
                )

                self.global_step += 1
                self.consumed_samples += batch["chosen"].shape[0]
                epoch_metrics.append(metrics)

                # Update progress bar
                progress_bar.set_postfix(
                    loss=f"{metrics['loss']:.4f}",
                    acc=f"{metrics['acc']:.3f}",
                    lr=f"{self._get_lr():.2e}",
                )

                # Log metrics
                if self.global_step % self.config.log_interval == 0:
                    self._log_metrics(metrics)

                # Validation
                if (
                    self.val_dataloader is not None
                    and self.global_step % val_interval_steps == 0
                ):
                    val_metrics = self.run_validation()
                    logger.info(
                        "Step %d | Val loss=%.4f, acc=%.3f",
                        self.global_step,
                        val_metrics["loss"],
                        val_metrics["acc"],
                    )

                # Checkpoint
                if self.global_step % self.config.save_interval == 0:
                    self.save_checkpoint()

        # Final validation
        final_val = {}
        if self.val_dataloader is not None:
            final_val = self.run_validation()
            logger.info(
                "Final validation: loss=%.4f, acc=%.3f",
                final_val["loss"],
                final_val["acc"],
            )

        # Save final checkpoint
        ckpt_path = self.save_checkpoint(tag="final")

        logger.info("DPO training completed. Checkpoint: %s", ckpt_path)
        return {
            "final_val_metrics": final_val,
            "checkpoint_path": str(ckpt_path),
            "total_steps": self.global_step,
            "consumed_samples": self.consumed_samples,
        }

    def _train_single_step(
        self,
        batch: dict[str, torch.Tensor],
        ref_chosen_logprobs: torch.Tensor,
        ref_rejected_logprobs: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Execute a single training step.

        Args:
            batch: Collated batch dictionary.
            ref_chosen_logprobs: Reference log probs for chosen.
            ref_rejected_logprobs: Reference log probs for rejected.

        Returns:
            Tuple of (loss_tensor, metrics_dict).
        """
        self.optimizer.zero_grad()

        loss, metrics = self.model.get_loss_and_metrics(
            batch, ref_chosen_logprobs, ref_rejected_logprobs, forward_only=False
        )

        loss.backward()

        # Gradient clipping
        if self.config.gradient_clip_val > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.gradient_clip_val
            )

        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        return loss, metrics

    @torch.no_grad()
    def _compute_ref_logprobs(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute reference policy log-probs for chosen and rejected.

        This is the augmentation step from ``DPOTrainer.augment_dataloader``
        in NeMo Aligner.

        Args:
            batch: Collated batch dictionary.

        Returns:
            Tuple of (ref_chosen_logprobs, ref_rejected_logprobs).
        """
        self.model.eval()

        ref_chosen = self.model.compute_reference_log_probs(
            batch["chosen"], batch["chosen_labels"], batch.get("attention_mask")
        )
        ref_rejected = self.model.compute_reference_log_probs(
            batch["rejected"], batch["rejected_labels"], batch.get("attention_mask")
        )

        self.model.train()
        return ref_chosen, ref_rejected

    @torch.no_grad()
    def run_validation(self) -> dict[str, float]:
        """Run validation over the validation dataloader.

        Returns:
            Aggregated validation metrics.
        """
        if self.val_dataloader is None:
            return {}

        self.model.eval()
        device = next(self.model.parameters()).device

        all_metrics: list[dict[str, float]] = []

        for i, batch in enumerate(self.val_dataloader):
            if i >= self.config.limit_val_batches:
                break

            batch = self._to_device(batch, device)

            ref_chosen, ref_rejected = self._compute_ref_logprobs(batch)
            _, metrics = self.model.get_loss_and_metrics(
                batch, ref_chosen, ref_rejected, forward_only=True
            )
            all_metrics.append(metrics)

        self.model.train()

        # Aggregate metrics
        if not all_metrics:
            return {}

        aggregated = {}
        for key in all_metrics[0]:
            values = [m[key] for m in all_metrics]
            aggregated[key] = sum(values) / len(values)

        return aggregated

    def save_checkpoint(self, tag: Optional[str] = None) -> Path:
        """Save a training checkpoint.

        Args:
            tag: Optional tag for the checkpoint filename.
                Defaults to step number.

        Returns:
            Path to the saved checkpoint.
        """
        if tag is None:
            tag = f"step_{self.global_step}"

        ckpt_path = self.checkpoint_dir / f"checkpoint_{tag}.pt"

        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": (
                    self.scheduler.state_dict() if self.scheduler else None
                ),
                "trainer_state": self.state_dict(),
            },
            ckpt_path,
        )

        logger.info("Saved checkpoint: %s", ckpt_path)
        return ckpt_path

    def load_checkpoint(self, ckpt_path: str) -> None:
        """Load a training checkpoint.

        Args:
            ckpt_path: Path to the checkpoint file.
        """
        checkpoint = torch.load(ckpt_path, map_location="cpu")

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.load_state_dict(checkpoint["trainer_state"])
        logger.info("Loaded checkpoint from %s (step %d)", ckpt_path, self.global_step)

    def state_dict(self) -> dict[str, Any]:
        """Return trainer state for checkpointing."""
        return {
            "step": self.global_step,
            "consumed_samples": self.consumed_samples,
            "epoch": self.current_epoch,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore trainer state from checkpoint."""
        self.global_step = state.get("step", 0)
        self.consumed_samples = state.get("consumed_samples", 0)
        self.current_epoch = state.get("epoch", 0)

    def _to_device(
        self, batch: dict[str, Any], device: torch.device
    ) -> dict[str, Any]:
        """Move batch tensors to the specified device."""
        return {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def _get_lr(self) -> float:
        """Get current learning rate from optimizer."""
        for param_group in self.optimizer.param_groups:
            return param_group["lr"]
        return 0.0

    def _log_metrics(self, metrics: dict[str, float]) -> None:
        """Log training metrics."""
        parts = [f"Step {self.global_step}"]
        for key, value in metrics.items():
            parts.append(f"{key}={value:.4f}")
        logger.info(" | ".join(parts))
