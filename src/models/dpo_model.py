"""
DPO model wrapper for preference optimization.

Wraps a pretrained language model for DPO training, managing the reference
policy, forward passes, log-probability computation, and loss calculation.

Source reference: nemo_aligner/models/nlp/gpt/megatron_gpt_dpo_model.py
"""

import copy
import logging
from contextlib import contextmanager
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.loss import dpo_loss, ipo_loss, rpo_loss

logger = logging.getLogger(__name__)


LOSS_FUNCTIONS = {
    "dpo": dpo_loss,
    "ipo": ipo_loss,
}

RPO_VARIANTS = {"rpo_sq", "rpo_bwd_kl", "rpo_fwd_kl"}


class DPOModel(nn.Module):
    """DPO model wrapper for preference-based alignment.

    This class wraps a pretrained language model and provides the DPO
    training interface, including:
    - Reference policy management (CPU offloading or PEFT-based)
    - Log-probability computation for chosen/rejected sequences
    - Loss computation with support for DPO, IPO, and RPO variants
    - Metrics computation (accuracy, reward means)

    Mirrors ``MegatronGPTDPOModel`` from NeMo Aligner.

    Args:
        model: The pretrained language model.
        ref_policy_kl_penalty: Beta parameter for KL divergence penalty.
        preference_loss: Loss function type.
        preference_loss_weight: Weight for the preference loss term.
        sft_loss_weight: Weight for the auxiliary SFT loss term.
        gt_reward_scale: Scaling for ground truth rewards (RPO only).
        use_peft: Whether PEFT adapters are used (affects reference policy).
    """

    def __init__(
        self,
        model: nn.Module,
        ref_policy_kl_penalty: float = 0.2,
        preference_loss: str = "dpo",
        preference_loss_weight: float = 1.0,
        sft_loss_weight: float = 0.0,
        gt_reward_scale: float = 1.0,
        use_peft: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.ref_policy_kl_penalty = ref_policy_kl_penalty
        self.preference_loss_type = preference_loss
        self.preference_loss_weight = preference_loss_weight
        self.sft_loss_weight = sft_loss_weight
        self.gt_reward_scale = gt_reward_scale
        self.use_peft = use_peft

        # Reference policy state dict (stored on CPU for memory efficiency)
        self._ref_policy_state_dict: Optional[dict[str, torch.Tensor]] = None

        # Validate loss type
        if preference_loss not in LOSS_FUNCTIONS and preference_loss not in RPO_VARIANTS:
            raise ValueError(
                f"Unknown preference loss: {preference_loss}. "
                f"Choose from: {list(LOSS_FUNCTIONS.keys()) + list(RPO_VARIANTS)}"
            )

    def save_reference_policy(self) -> None:
        """Save a CPU copy of the current model weights as the reference policy.

        This mirrors ``retrieve_model_state_dict_in_cpu`` from
        ``nemo_aligner/utils/utils.py``. For full-parameter training,
        the reference model weights must be stored separately to compute
        KL divergence during DPO training.

        When using PEFT/LoRA, the reference policy is implicit (the base
        model without adapters), so this method is not needed.
        """
        if self.use_peft:
            logger.info("Using PEFT: reference policy is the base model (no adapters).")
            return

        logger.info("Saving reference policy state dict to CPU...")
        self._ref_policy_state_dict = {}
        for name, param in self.model.state_dict().items():
            self._ref_policy_state_dict[name] = (
                param.detach().cpu().clone()
            )
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        logger.info(
            "Reference policy saved (%d parameters).",
            len(self._ref_policy_state_dict),
        )

    @contextmanager
    def reference_policy_context(self):
        """Context manager to temporarily load reference policy weights.

        For full-parameter training, swaps the current model weights with
        the saved reference policy on GPU, yields, then swaps back.

        For PEFT training, temporarily disables the adapters.

        Yields:
            None. The model is in reference policy mode within the block.
        """
        if self.use_peft:
            # Disable PEFT adapters to use base model as reference
            if hasattr(self.model, "disable_adapter_layers"):
                self.model.disable_adapter_layers()
            try:
                yield
            finally:
                if hasattr(self.model, "enable_adapter_layers"):
                    self.model.enable_adapter_layers()
        else:
            # Swap to CPU-stored reference weights
            if self._ref_policy_state_dict is None:
                raise RuntimeError(
                    "Reference policy not saved. Call save_reference_policy() first."
                )

            current_state = {}
            device = next(self.model.parameters()).device

            for name, param in self.model.named_parameters():
                current_state[name] = param.data.clone()
                if name in self._ref_policy_state_dict:
                    param.data.copy_(self._ref_policy_state_dict[name].to(device))

            try:
                yield
            finally:
                for name, param in self.model.named_parameters():
                    if name in current_state:
                        param.data.copy_(current_state[name])

    def compute_log_probs(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute per-sequence log probabilities.

        Args:
            input_ids: Token IDs. Shape: (B, L).
            labels: Label IDs with -100 for masked positions. Shape: (B, L).
            attention_mask: Causal attention mask. Shape: (B, 1, L, L).

        Returns:
            Per-sequence sum of log probabilities. Shape: (B,).
        """
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

        # Get logits - handle different model output formats
        if isinstance(outputs, dict):
            logits = outputs.get("logits", outputs.get("lm_logits"))
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs

        # Shift logits and labels for next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        # Compute per-token log probs
        log_probs = F.log_softmax(shift_logits, dim=-1)

        # Gather log probs for the target tokens
        per_token_logprobs = torch.gather(
            log_probs, dim=-1, index=shift_labels.unsqueeze(-1).clamp(min=0)
        ).squeeze(-1)

        # Mask out padding/prompt tokens (where label is -100)
        mask = (shift_labels != -100).float()
        per_token_logprobs = per_token_logprobs * mask

        # Sum log probs per sequence
        return per_token_logprobs.sum(dim=-1)

    @torch.no_grad()
    def compute_reference_log_probs(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute log probabilities under the reference policy.

        Uses the reference policy context to temporarily load reference
        weights (or disable adapters), then computes log probs.

        Args:
            input_ids: Token IDs. Shape: (B, L).
            labels: Label IDs. Shape: (B, L).
            attention_mask: Attention mask. Shape: (B, 1, L, L).

        Returns:
            Per-sequence reference log probabilities. Shape: (B,).
        """
        with self.reference_policy_context():
            return self.compute_log_probs(input_ids, labels, attention_mask)

    def get_loss_and_metrics(
        self,
        batch: dict[str, torch.Tensor],
        ref_chosen_logprobs: torch.Tensor,
        ref_rejected_logprobs: torch.Tensor,
        forward_only: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute DPO loss and training metrics.

        Args:
            batch: Collated batch from ``dpo_collate_fn``.
            ref_chosen_logprobs: Reference log probs for chosen.
            ref_rejected_logprobs: Reference log probs for rejected.
            forward_only: If True, do not compute gradients.

        Returns:
            Tuple of (loss, metrics_dict) where metrics_dict contains:
            - ``loss``: Total loss value.
            - ``preference_loss``: Preference-only loss.
            - ``sft_loss``: SFT loss (0 if disabled).
            - ``acc``: Accuracy of chosen > rejected.
            - ``rewards_chosen_mean``: Mean implicit reward for chosen.
            - ``rewards_rejected_mean``: Mean implicit reward for rejected.
        """
        context = torch.no_grad() if forward_only else torch.enable_grad()

        with context:
            # Compute policy log probs for chosen and rejected
            policy_chosen_logprobs = self.compute_log_probs(
                batch["chosen"], batch["chosen_labels"], batch.get("attention_mask")
            )
            policy_rejected_logprobs = self.compute_log_probs(
                batch["rejected"], batch["rejected_labels"], batch.get("attention_mask")
            )

            # Compute preference loss
            loss_type = self.preference_loss_type
            beta = self.ref_policy_kl_penalty

            if loss_type in LOSS_FUNCTIONS:
                pref_loss, acc, rew_chosen, rew_rejected = LOSS_FUNCTIONS[loss_type](
                    policy_chosen_logprobs,
                    policy_rejected_logprobs,
                    ref_chosen_logprobs,
                    ref_rejected_logprobs,
                    beta=beta,
                )
            elif loss_type in RPO_VARIANTS:
                pref_loss, acc, rew_chosen, rew_rejected = rpo_loss(
                    policy_chosen_logprobs,
                    policy_rejected_logprobs,
                    ref_chosen_logprobs,
                    ref_rejected_logprobs,
                    gt_chosen_rewards=batch["chosen_rewards"],
                    gt_rejected_rewards=batch["rejected_rewards"],
                    beta=beta,
                    gt_reward_scale=self.gt_reward_scale,
                    variant=loss_type,
                )
            else:
                raise ValueError(f"Unknown loss type: {loss_type}")

            # Compute optional SFT loss on chosen responses
            sft_loss_val = torch.tensor(0.0, device=pref_loss.device)
            if self.sft_loss_weight > 0:
                sft_loss_val = -policy_chosen_logprobs.mean()

            # Total loss
            total_loss = (
                self.preference_loss_weight * pref_loss
                + self.sft_loss_weight * sft_loss_val
            )

        metrics = {
            "loss": total_loss.item(),
            "preference_loss": pref_loss.item(),
            "sft_loss": sft_loss_val.item(),
            "acc": acc.item(),
            "rewards_chosen_mean": rew_chosen.item(),
            "rewards_rejected_mean": rew_rejected.item(),
        }

        return total_loss, metrics
