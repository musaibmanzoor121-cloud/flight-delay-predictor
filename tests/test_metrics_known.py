"""Hand-computed metric correctness tests for evaluate.metrics and PAVA isotonic."""

from __future__ import annotations

import math

import numpy as np
import pytest

from flightdelay.evaluate import compute_metrics, expected_calibration_error
from flightdelay.train import apply_calibrator, fit_isotonic_calibrator


def test_roc_auc_hand_computed_and_ties() -> None:
    """Verify ROC-AUC on y=[0,0,1,1], p=[0.1,0.4,0.35,0.8] -> 0.75 and with ties."""
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    p = np.array([0.1, 0.4, 0.35, 0.8], dtype=np.float64)
    m = compute_metrics(y, p)
    assert m["roc_auc"] == pytest.approx(0.75, abs=1e-12)

    # Ties: pairs are (0.8,1), (0.5,1), (0.5,0), (0.2,0)
    # 3 strictly ordered concordant pairs + 0.5 * 1 tied pair = 3.5 / 4 = 0.875
    y_tie = np.array([0, 1, 0, 1], dtype=np.int8)
    p_tie = np.array([0.5, 0.5, 0.2, 0.8], dtype=np.float64)
    m_tie = compute_metrics(y_tie, p_tie)
    assert m_tie["roc_auc"] == pytest.approx(0.875, abs=1e-12)


def test_pr_auc_brier_log_loss_ece_and_lift_hand_computed() -> None:
    """Verify PR-AUC, Brier, log_loss, ECE, and top_decile_lift against hand math."""
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    p = np.array([0.1, 0.4, 0.35, 0.8], dtype=np.float64)
    m = compute_metrics(y, p)

    # Sorted desc by p: (0.8, y=1), (0.4, y=0), (0.35, y=1), (0.1, y=0)
    # Precisions at positives: 1/1 = 1.0 (recall 0.5), 2/3 (recall 1.0)
    # Average precision = 0.5 * 1.0 + 0.5 * (2/3) = 5/6
    assert m["pr_auc"] == pytest.approx(5.0 / 6.0, abs=1e-12)

    # Brier = mean((0-0.1)^2, (0-0.4)^2, (1-0.35)^2, (1-0.8)^2)
    #       = (0.01 + 0.16 + 0.4225 + 0.04) / 4 = 0.6325 / 4 = 0.158125
    assert m["brier"] == pytest.approx(0.158125, abs=1e-12)

    # Log loss = -mean(log(0.9), log(0.6), log(0.35), log(0.8))
    expected_ll = -(math.log(0.9) + math.log(0.6) + math.log(0.35) + math.log(0.8)) / 4.0
    assert m["log_loss"] == pytest.approx(expected_ll, abs=1e-12)

    # Top decile (ceil(0.1*4)=1 item -> p=0.8, y=1): rate=1.0, overall=0.5 -> lift=2.0
    assert m["top_decile_lift"] == pytest.approx(2.0, abs=1e-12)

    # ECE (10 bins):
    # [0.1,0.2): p=0.1, y=0 -> |0-0.1|=0.1
    # [0.3,0.4): p=0.35, y=1 -> |1-0.35|=0.65
    # [0.4,0.5): p=0.4, y=0 -> |0-0.4|=0.4
    # [0.8,0.9): p=0.8, y=1 -> |1-0.8|=0.2
    # ECE = (0.1 + 0.65 + 0.4 + 0.2) / 4 = 1.35 / 4 = 0.3375
    assert m["ece"] == pytest.approx(0.3375, abs=1e-12)
    assert expected_calibration_error(y, p, n_bins=10) == pytest.approx(0.3375, abs=1e-12)


def test_pava_isotonic_known_sequence() -> None:
    """Verify PAVA isotonic matches hand-computed pooled blocks on a short sequence."""
    p = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    y = np.array([0, 1, 0, 1], dtype=np.int8)
    # Blocks after PAVA: [0] -> 0.0, [1, 0] -> 0.5, [1] -> 1.0
    cal = fit_isotonic_calibrator(y, p)
    mapped = apply_calibrator(p, cal)

    assert np.allclose(mapped, np.array([0.0, 0.5, 0.5, 1.0]), atol=1e-12)
    assert np.all(np.diff(mapped) >= 0.0)


def test_top_decile_lift_ties_and_pr_auc_ties() -> None:
    """Verify proportional tie-splitting for top_decile_lift and PR-AUC with tied scores."""
    # 1. Constant scores -> lift must be exactly 1.0 regardless of label ordering
    y_const = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    p_const = np.full(10, 0.2, dtype=np.float64)
    assert compute_metrics(y_const, p_const)["top_decile_lift"] == pytest.approx(1.0, abs=1e-12)

    # 2. Perfectly separable: 1 positive out of 10 in top 10% -> top_rate=1.0, overall=0.1 -> 10.0x
    y_sep = np.array([0] * 9 + [1], dtype=np.int8)
    p_sep = np.array([0.1] * 9 + [0.9], dtype=np.float64)
    assert compute_metrics(y_sep, p_sep)["top_decile_lift"] == pytest.approx(10.0, abs=1e-12)

    # 3. Mixed ties at the 10% cutoff (n=10, k=1.0):
    # top 2 tied at 0.8 have 1 pos, 1 neg -> 0.5 / 0.1 = 5.0
    y_mix = np.array([1, 0] + [0] * 8, dtype=np.int8)
    p_mix = np.array([0.8, 0.8] + [0.1] * 8, dtype=np.float64)
    assert compute_metrics(y_mix, p_mix)["top_decile_lift"] == pytest.approx(5.0, abs=1e-12)

    # 4. PR-AUC with ties: p=[0.8, 0.5, 0.5, 0.2], y=[1, 1, 0, 0]
    # Group 0.8: tp=1, fp=0 -> prec=1.0, rec=0.5; Group 0.5: tp=2, fp=1 -> prec=2/3, rec=1.0
    # AP = 0.5*1.0 + 0.5*(2/3) = 5/6
    y_tie = np.array([0, 1, 0, 1], dtype=np.int8)
    p_tie = np.array([0.5, 0.5, 0.2, 0.8], dtype=np.float64)
    assert compute_metrics(y_tie, p_tie)["pr_auc"] == pytest.approx(5.0 / 6.0, abs=1e-12)
