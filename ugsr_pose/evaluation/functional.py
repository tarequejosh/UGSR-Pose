"""Keypoint-level metrics in plain NumPy (no torch / MMPose needed, easy to unit-test)."""
from typing import Dict, Optional

import numpy as np

COCO_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07,
                        .87, .87, .89, .89], dtype=np.float64) / 10.0


def keypoint_oks(pred: np.ndarray, gt: np.ndarray, area: np.ndarray,
                 sigmas: np.ndarray = COCO_SIGMAS) -> np.ndarray:
    """Per-keypoint OKS similarity, exactly as COCO computes it.

    Args:
        pred: [N, K, 2] predicted positions (image pixels).
        gt: [N, K, 3] ground truth (x, y, v).
        area: [N] ground-truth instance areas.

    Returns:
        [N, K] values in (0, 1]; NaN where the joint is not labelled (v == 0).
    """
    var = (2.0 * sigmas) ** 2
    d2 = ((pred - gt[..., :2]) ** 2).sum(-1)
    e = d2 / var[None, :] / (area[:, None] + np.spacing(1)) / 2.0
    ks = np.exp(-e)
    ks[gt[..., 2] <= 0] = np.nan
    return ks


def auroc(scores: np.ndarray, positives: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney U with average ranks for ties)."""
    scores = np.asarray(scores, dtype=np.float64)
    positives = np.asarray(positives).astype(bool)
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0     # 1-based average ranks per value
    ranks = avg_rank[inverse]
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ece(prob: np.ndarray, correct: np.ndarray, num_bins: int = 15) -> float:
    """Expected calibration error with equal-width bins."""
    prob = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    correct = np.asarray(correct, dtype=np.float64)
    if prob.size == 0:
        return float('nan')
    bins = np.minimum((prob * num_bins).astype(int), num_bins - 1)
    total = 0.0
    for b in range(num_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(prob[m].mean() - correct[m].mean())
    return float(total)


def fit_platt(x: np.ndarray, y: np.ndarray, iters: int = 50, l2: float = 1e-4) -> np.ndarray:
    """Fit p(y=1|x) = sigmoid(a*x + b) by Newton's method. Returns (a, b)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    X = np.stack([x, np.ones_like(x)], axis=1)
    w = np.zeros(2)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def apply_platt(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(w[0] * np.asarray(x, np.float64) + w[1], -30, 30)))


def summarize_keypoints(gt: np.ndarray, area: np.ndarray, coarse: np.ndarray,
                        final: np.ndarray, spread: np.ndarray, score: np.ndarray,
                        selected: np.ndarray, oks_thr: float = 0.5,
                        calib_frac: float = 0.3, seed: int = 0) -> Dict[str, float]:
    """All keypoint-level numbers reported by the budget experiment.

    A joint "fails" when its keypoint OKS is below ``oks_thr``. Calibration (ECE) uses a
    Platt mapping from log(spread) to p(correct), fitted on a random ``calib_frac`` of the
    people and evaluated on the rest, so the ECE is never measured on the fitting data.

    Args:
        gt: [N, K, 3]; area: [N]; coarse/final: [N, K, 2] image pixels;
        spread: [N, K] uncertainty; score: [N, K] RTMPose confidence;
        selected: [N, K] bool, joints the refiner changed.
    """
    ks_c = keypoint_oks(coarse, gt, area)
    ks_f = keypoint_oks(final, gt, area)
    lab = gt[..., 2] > 0
    occ = gt[..., 2] == 1
    vis = gt[..., 2] == 2
    fail = (ks_c < oks_thr) & lab

    out = dict(
        ks_all_coarse=float(np.nanmean(ks_c[lab])) if lab.any() else float('nan'),
        ks_all_final=float(np.nanmean(ks_f[lab])) if lab.any() else float('nan'),
        ks_occluded_coarse=float(np.nanmean(ks_c[occ])) if occ.any() else float('nan'),
        ks_occluded_final=float(np.nanmean(ks_f[occ])) if occ.any() else float('nan'),
        ks_visible_coarse=float(np.nanmean(ks_c[vis])) if vis.any() else float('nan'),
        ks_visible_final=float(np.nanmean(ks_f[vis])) if vis.any() else float('nan'),
        joints_refined_per_person=float(selected.sum(1).mean()) if selected.size else 0.0,
        fail_auroc_spread=auroc(spread[lab], fail[lab]),
        fail_auroc_confidence=auroc(-score[lab], fail[lab]),
    )
    sel_lab = selected & lab
    if sel_lab.any():
        out['selected_fail_rate'] = float(fail[sel_lab].mean())
        out['selected_ks_gain'] = float(np.nanmean(ks_f[sel_lab] - ks_c[sel_lab]))
    else:
        out['selected_fail_rate'] = float('nan')
        out['selected_ks_gain'] = 0.0

    # ECE of a calibrated probability built from the spread (person-level split).
    rng = np.random.default_rng(seed)
    is_cal = rng.random(gt.shape[0]) < calib_frac
    cal = lab & is_cal[:, None]
    tst = lab & ~is_cal[:, None]
    if cal.sum() > 10 and tst.sum() > 10:
        x = np.log(spread + 1e-6)
        w = fit_platt(x[cal], (~fail)[cal])
        out['ece_spread'] = ece(apply_platt(x[tst], w), (~fail)[tst])
    else:
        out['ece_spread'] = float('nan')
    return out
