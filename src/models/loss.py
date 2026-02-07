"""
DPO loss functions and variants.

Implements the core DPO loss along with IPO and RPO variants.
These functions compute the preference optimization objective
given log-probability ratios between the policy and reference models.

Source reference: nemo_aligner/models/nlp/gpt/megatron_gpt_dpo_model.py (loss_func)
"""

import logging
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def compute_log_prob_ratio(
    policy_chosen_logprobs: torch.Tensor,
    policy_rejected_logprobs: torch.Tensor,
    ref_chosen_logprobs: torch.Tensor,
    ref_rejected_logprobs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the implicit reward difference for DPO.

    The implicit reward for a response is defined as:
        r(x, y) = log(pi(y|x)) - log(ref(y|x))

    The reward difference is:
        delta_r = r_chosen - r_rejected

    Args:
        policy_chosen_logprobs: Log probs of chosen under policy.
        policy_rejected_logprobs: Log probs of rejected under policy.
        ref_chosen_logprobs: Log probs of chosen under reference.
        ref_rejected_logprobs: Log probs of rejected under reference.

    Returns:
        Tuple of (reward_chosen, reward_rejected, delta_reward).
    """
    reward_chosen = policy_chosen_logprobs - ref_chosen_logprobs
    reward_rejected = policy_rejected_logprobs - ref_rejected_logprobs
    delta_reward = reward_chosen - reward_rejected
    return reward_chosen, reward_rejected, delta_reward


def dpo_loss(
    policy_chosen_logprobs: torch.Tensor,
    policy_rejected_logprobs: torch.Tensor,
    ref_chosen_logprobs: torch.Tensor,
    ref_rejected_logprobs: torch.Tensor,
    beta: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the standard DPO loss.

    DPO loss = -log(sigmoid(beta * (r_chosen - r_rejected)))

    where r = log(pi(y|x)) - log(ref(y|x))

    Reference: Rafailov et al., "Direct Preference Optimization:
    Your Language Model is Secretly a Reward Model" (2023).

    Args:
        policy_chosen_logprobs: Log probs of chosen responses under policy.
        policy_rejected_logprobs: Log probs of rejected responses under policy.
        ref_chosen_logprobs: Log probs of chosen responses under reference.
        ref_rejected_logprobs: Log probs of rejected responses under reference.
        beta: KL penalty weight (temperature). Higher values enforce
            stronger preference for the chosen response.

    Returns:
        Tuple of (loss, accuracy, reward_chosen, reward_rejected).
        - loss: Scalar DPO loss.
        - accuracy: Fraction of pairs where chosen reward > rejected reward.
        - reward_chosen: Mean chosen implicit rewards.
        - reward_rejected: Mean rejected implicit rewards.
    """
    reward_chosen, reward_rejected, delta = compute_log_prob_ratio(
        policy_chosen_logprobs,
        policy_rejected_logprobs,
        ref_chosen_logprobs,
        ref_rejected_logprobs,
    )

    # DPO loss: -log(sigmoid(beta * delta))
    loss = -F.logsigmoid(beta * delta).mean()

    # Accuracy: how often chosen > rejected
    accuracy = (delta > 0).float().mean()

    return loss, accuracy, reward_chosen.mean(), reward_rejected.mean()


def ipo_loss(
    policy_chosen_logprobs: torch.Tensor,
    policy_rejected_logprobs: torch.Tensor,
    ref_chosen_logprobs: torch.Tensor,
    ref_rejected_logprobs: torch.Tensor,
    beta: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the Identity Preference Optimization (IPO) loss.

    IPO loss = (delta - 1/(2*beta))^2

    IPO uses a squared error loss instead of the logistic loss,
    providing potentially more stable optimization.

    Reference: Azar et al., "A General Theoretical Paradigm to Understand
    Learning from Human Feedback" (2023).

    Args:
        policy_chosen_logprobs: Log probs of chosen responses under policy.
        policy_rejected_logprobs: Log probs of rejected responses under policy.
        ref_chosen_logprobs: Log probs of chosen responses under reference.
        ref_rejected_logprobs: Log probs of rejected responses under reference.
        beta: Controls the target margin.

    Returns:
        Tuple of (loss, accuracy, reward_chosen, reward_rejected).
    """
    reward_chosen, reward_rejected, delta = compute_log_prob_ratio(
        policy_chosen_logprobs,
        policy_rejected_logprobs,
        ref_chosen_logprobs,
        ref_rejected_logprobs,
    )

    target = 1.0 / (2.0 * beta)
    loss = ((delta - target) ** 2).mean()

    accuracy = (delta > 0).float().mean()

    return loss, accuracy, reward_chosen.mean(), reward_rejected.mean()


def rpo_loss(
    policy_chosen_logprobs: torch.Tensor,
    policy_rejected_logprobs: torch.Tensor,
    ref_chosen_logprobs: torch.Tensor,
    ref_rejected_logprobs: torch.Tensor,
    gt_chosen_rewards: torch.Tensor,
    gt_rejected_rewards: torch.Tensor,
    beta: float = 0.2,
    gt_reward_scale: float = 1.0,
    variant: str = "rpo_sq",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the Reward-aware Preference Optimization (RPO) loss.

    RPO incorporates ground truth reward values into the preference
    optimization, using the actual reward gap to scale the loss.

    Supported variants:
        - ``rpo_sq``: Squared error variant.
        - ``rpo_bwd_kl``: Backward KL variant.
        - ``rpo_fwd_kl``: Forward KL variant.

    Args:
        policy_chosen_logprobs: Log probs of chosen responses under policy.
        policy_rejected_logprobs: Log probs of rejected responses under policy.
        ref_chosen_logprobs: Log probs of chosen responses under reference.
        ref_rejected_logprobs: Log probs of rejected responses under reference.
        gt_chosen_rewards: Ground truth rewards for chosen responses.
        gt_rejected_rewards: Ground truth rewards for rejected responses.
        beta: KL penalty weight.
        gt_reward_scale: Scaling factor for ground truth reward gap.
        variant: RPO variant name.

    Returns:
        Tuple of (loss, accuracy, reward_chosen, reward_rejected).

    Raises:
        ValueError: If an unknown RPO variant is specified.
    """
    reward_chosen, reward_rejected, delta = compute_log_prob_ratio(
        policy_chosen_logprobs,
        policy_rejected_logprobs,
        ref_chosen_logprobs,
        ref_rejected_logprobs,
    )

    gt_delta = gt_reward_scale * (gt_chosen_rewards - gt_rejected_rewards)

    if variant == "rpo_sq":
        loss = ((beta * delta - gt_delta) ** 2).mean()
    elif variant == "rpo_bwd_kl":
        gt_probs = torch.sigmoid(gt_delta)
        pred_probs = torch.sigmoid(beta * delta)
        loss = (gt_probs * (gt_probs.log() - pred_probs.log())).mean()
    elif variant == "rpo_fwd_kl":
        gt_probs = torch.sigmoid(gt_delta)
        pred_probs = torch.sigmoid(beta * delta)
        loss = (pred_probs * (pred_probs.log() - gt_probs.log())).mean()
    else:
        raise ValueError(
            f"Unknown RPO variant: {variant}. "
            f"Choose from: rpo_sq, rpo_bwd_kl, rpo_fwd_kl"
        )

    accuracy = (delta > 0).float().mean()

    return loss, accuracy, reward_chosen.mean(), reward_rejected.mean()
