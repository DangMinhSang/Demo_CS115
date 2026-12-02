"""Unit tests for the hard-negative dataset fixes and supervised SimCSE loss."""

import random

import pytest
import torch

from scripts.build_hard_neg_dataset import generate_role_reversal_triplets
from scripts.train_supervised import supervised_contrastive_loss
from scripts.validate_supervised_data import validate_file


def test_hard_negative_weight_increases_loss_when_hard_negative_is_close():
    anchors = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    positives = torch.tensor([[0.9, 0.43589], [0.43589, 0.9]])
    hard_negatives = torch.tensor([[0.85, 0.52678], [0.52678, 0.85]])

    loss_no_boost = supervised_contrastive_loss(
        anchors, positives, hard_negatives, temperature=0.05, hard_negative_weight=0.0,
    )
    loss_boosted = supervised_contrastive_loss(
        anchors, positives, hard_negatives, temperature=0.05, hard_negative_weight=2.0,
    )
    assert float(loss_boosted) > float(loss_no_boost)


def test_relative_margin_penalizes_small_pos_neg_gap_only():
    anchors = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    positives = torch.tensor([[0.8, 0.6], [0.6, 0.8]])
    close_neg = torch.tensor([[0.75, 0.66144], [0.66144, 0.75]])
    far_neg = torch.tensor([[0.0, 1.0], [1.0, 0.0]])

    loss_tight = supervised_contrastive_loss(
        anchors, positives, close_neg, rel_margin=0.40, margin_weight=0.5, hard_negative_weight=0.0,
    )
    loss_base_tight = supervised_contrastive_loss(
        anchors, positives, close_neg, rel_margin=None, margin_weight=0.0, hard_negative_weight=0.0,
    )
    loss_satisfied = supervised_contrastive_loss(
        anchors, positives, far_neg, rel_margin=0.40, margin_weight=0.5, hard_negative_weight=0.0,
    )
    loss_base_satisfied = supervised_contrastive_loss(
        anchors, positives, far_neg, rel_margin=None, margin_weight=0.0, hard_negative_weight=0.0,
    )
    assert float(loss_tight) > float(loss_base_tight)
    assert float(loss_satisfied) == pytest.approx(float(loss_base_satisfied), abs=1e-6)


def test_role_reversal_generator_has_no_inverted_org_passive_synonyms():
    triplets = generate_role_reversal_triplets(random.Random(42), target_count=3500)
    assert triplets
    for anchor, positive, hard_neg in triplets:
        assert "biểu dương" not in positive or "được biểu dương bởi" in positive
        assert "trao thưởng bởi" not in positive or "được trao thưởng bởi" in positive
        assert "huấn luyện bởi" not in positive or "được huấn luyện bởi" in positive
        assert anchor != positive and anchor != hard_neg and positive != hard_neg


def test_validate_file_accepts_three_columns_and_rejects_empty(tmp_path):
    valid = tmp_path / "ok.csv"
    valid.write_text("sent0,sent1,sent2\na,b,c\n", encoding="utf-8-sig")
    assert validate_file(valid) == 1

    bad = tmp_path / "bad.csv"
    bad.write_text("sent0,sent1,sent2\na,,c\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="empty"):
        validate_file(bad)
