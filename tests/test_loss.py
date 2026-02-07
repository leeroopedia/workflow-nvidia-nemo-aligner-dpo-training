"""Tests for DPO loss functions."""

import pytest
import torch

from src.models.loss import (
    compute_log_prob_ratio,
    dpo_loss,
    ipo_loss,
    rpo_loss,
)


class TestComputeLogProbRatio:
    def test_basic_ratio(self):
        pi_c = torch.tensor([0.5])
        pi_r = torch.tensor([0.3])
        ref_c = torch.tensor([0.4])
        ref_r = torch.tensor([0.2])

        r_c, r_r, delta = compute_log_prob_ratio(pi_c, pi_r, ref_c, ref_r)

        assert torch.isclose(r_c, torch.tensor([0.1]))
        assert torch.isclose(r_r, torch.tensor([0.1]))
        assert torch.isclose(delta, torch.tensor([0.0]))

    def test_chosen_preferred(self):
        pi_c = torch.tensor([0.8])
        pi_r = torch.tensor([0.2])
        ref_c = torch.tensor([0.5])
        ref_r = torch.tensor([0.5])

        _, _, delta = compute_log_prob_ratio(pi_c, pi_r, ref_c, ref_r)
        assert delta.item() > 0  # Chosen should be preferred


class TestDPOLoss:
    def test_perfect_preference(self):
        # Policy strongly prefers chosen over rejected
        pi_c = torch.tensor([-0.5, -0.3])
        pi_r = torch.tensor([-2.0, -3.0])
        ref_c = torch.tensor([-1.0, -1.0])
        ref_r = torch.tensor([-1.0, -1.0])

        loss, acc, rew_c, rew_r = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.2)

        assert loss.item() > 0  # Loss is always positive
        assert acc.item() == 1.0  # Perfect accuracy
        assert rew_c.item() > rew_r.item()

    def test_wrong_preference(self):
        # Policy prefers rejected (should have higher loss)
        pi_c = torch.tensor([-3.0])
        pi_r = torch.tensor([-0.5])
        ref_c = torch.tensor([-1.0])
        ref_r = torch.tensor([-1.0])

        loss_wrong, acc, _, _ = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.2)

        # Now correct preference
        pi_c_good = torch.tensor([-0.5])
        pi_r_good = torch.tensor([-3.0])

        loss_right, _, _, _ = dpo_loss(pi_c_good, pi_r_good, ref_c, ref_r, beta=0.2)

        assert loss_wrong.item() > loss_right.item()
        assert acc.item() == 0.0

    def test_beta_effect(self):
        pi_c = torch.tensor([-0.5])
        pi_r = torch.tensor([-1.5])
        ref_c = torch.tensor([-1.0])
        ref_r = torch.tensor([-1.0])

        loss_low_beta, _, _, _ = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1)
        loss_high_beta, _, _, _ = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=1.0)

        # Higher beta with correct preference should give lower loss
        assert loss_high_beta.item() < loss_low_beta.item()


class TestIPOLoss:
    def test_basic(self):
        pi_c = torch.tensor([-0.5])
        pi_r = torch.tensor([-1.5])
        ref_c = torch.tensor([-1.0])
        ref_r = torch.tensor([-1.0])

        loss, acc, rew_c, rew_r = ipo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.2)

        assert loss.item() >= 0  # MSE loss is non-negative
        assert acc.item() == 1.0


class TestRPOLoss:
    def test_rpo_sq(self):
        pi_c = torch.tensor([-0.5])
        pi_r = torch.tensor([-1.5])
        ref_c = torch.tensor([-1.0])
        ref_r = torch.tensor([-1.0])
        gt_c = torch.tensor([1.0])
        gt_r = torch.tensor([0.0])

        loss, acc, _, _ = rpo_loss(
            pi_c, pi_r, ref_c, ref_r, gt_c, gt_r,
            beta=0.2, variant="rpo_sq",
        )
        assert loss.item() >= 0

    def test_rpo_bwd_kl(self):
        pi_c = torch.tensor([-0.5])
        pi_r = torch.tensor([-1.5])
        ref_c = torch.tensor([-1.0])
        ref_r = torch.tensor([-1.0])
        gt_c = torch.tensor([1.0])
        gt_r = torch.tensor([0.0])

        loss, _, _, _ = rpo_loss(
            pi_c, pi_r, ref_c, ref_r, gt_c, gt_r,
            beta=0.2, variant="rpo_bwd_kl",
        )
        assert loss.item() >= 0

    def test_unknown_variant(self):
        with pytest.raises(ValueError, match="Unknown RPO variant"):
            rpo_loss(
                torch.tensor([0.0]), torch.tensor([0.0]),
                torch.tensor([0.0]), torch.tensor([0.0]),
                torch.tensor([1.0]), torch.tensor([0.0]),
                variant="unknown",
            )
