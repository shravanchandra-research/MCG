"""Common-horizon Bayesian evaluation, rule-in-only safeguard, calibration, and Holm-adjusted statistics."""

from typing import Dict, List
import numpy as np
from scipy.stats import ttest_rel, wilcoxon, t as student_t


def bayes_update_mcg(
    p_prior: np.ndarray, mcg_result: np.ndarray, se: float = 0.83, sp: float = 0.77
) -> np.ndarray:
    """Single Bayesian likelihood update given binary MCG outcome r in {0, 1}."""
    num = np.where(mcg_result == 1, p_prior * se, p_prior * (1.0 - se))
    den = np.where(
        mcg_result == 1,
        p_prior * se + (1.0 - p_prior) * (1.0 - sp),
        p_prior * (1.0 - se) + (1.0 - p_prior) * sp,
    )
    return np.clip(num / np.maximum(den, 1e-12), 1e-6, 1.0 - 1e-6)


def evaluate_common_horizon_outcomes(
    p_ref: np.ndarray,
    y: np.ndarray,
    mcg_result: np.ndarray,
    inv: np.ndarray,
    theta: float = 0.12,
    c_test: float = 0.002,
    dt_minutes: float = 10.0,
    se: float = 0.83,
    sp: float = 0.77,
    rule_in_only: bool = False,
) -> Dict[str, float]:
    """Evaluate all patients at the common final wearable horizon T-1 with one MCG update if scanned."""
    N, T = p_ref.shape
    p_horizon = p_ref[:, T - 1].copy()
    scanned = inv >= 0

    if np.any(scanned):
        p_mcg = bayes_update_mcg(p_horizon[scanned], mcg_result[scanned], se=se, sp=sp)
        if rule_in_only:
            p_horizon[scanned] = np.maximum(p_horizon[scanned], p_mcg)
        else:
            p_horizon[scanned] = p_mcg

    pred_pos = p_horizon >= theta
    tp = float(np.sum(pred_pos & (y == 1)))
    fp = float(np.sum(pred_pos & (y == 0)))
    n_pos = max(int(np.sum(y == 1)), 1)
    missed_hr = float(np.sum((~pred_pos) & (y == 1))) / n_pos

    scan_rate = float(np.mean(scanned))
    odds_ratio = theta / (1.0 - theta)
    gross_nb = 1000.0 * ((tp / N) - (fp / N) * odds_ratio)
    cost_adj_nb = gross_nb - 1000.0 * c_test * scan_rate

    if np.any(scanned):
        tti = (inv[scanned] + 1.0) * dt_minutes
        median_tti = float(np.median(tti))
        mean_tti = float(np.mean(tti))
    else:
        median_tti = float("nan")
        mean_tti = float("nan")

    return {
        "gross_nb_per_1000": gross_nb,
        "cost_adjusted_nb_per_1000": cost_adj_nb,
        "missed_high_risk_pct": 100.0 * missed_hr,
        "scan_rate_pct": 100.0 * scan_rate,
        "median_tti_min": median_tti,
        "mean_tti_min": mean_tti,
    }


def diagnose_negative_mcg_deescalation(
    p_ref: np.ndarray,
    mcg_result: np.ndarray,
    inv: np.ndarray,
    theta: float = 0.12,
    se: float = 0.83,
    sp: float = 0.77,
) -> Dict[str, float]:
    """Quantify negative-MCG de-escalation at scan time and subsequent wearable threshold recovery."""
    N, T = p_ref.shape
    scanned_idx = np.where(inv >= 0)[0]
    if len(scanned_idx) == 0:
        return {
            "scanned_above_theta_pct": 0.0,
            "negative_mcg_among_scanned_pct": 0.0,
            "deescalated_at_scan_pct": 0.0,
            "recovered_by_horizon_pct": 0.0,
        }

    t_scan = inv[scanned_idx]
    p_at_scan = p_ref[scanned_idx, t_scan]
    above_at_scan = p_at_scan >= theta
    neg_mcg = mcg_result[scanned_idx] == 0

    p_post_scan = bayes_update_mcg(p_at_scan, mcg_result[scanned_idx], se=se, sp=sp)
    deescalated = above_at_scan & neg_mcg & (p_post_scan < theta)

    # Check whether de-escalated patients cross back above theta using subsequent wearable evidence
    p_final_bidir = bayes_update_mcg(p_ref[scanned_idx, T - 1], mcg_result[scanned_idx], se=se, sp=sp)
    recovered = deescalated & (p_final_bidir >= theta)

    denom_above_neg = max(int(np.sum(above_at_scan & neg_mcg)), 1)
    denom_deesc = max(int(np.sum(deescalated)), 1)
    return {
        "scanned_above_theta_pct": 100.0 * float(np.mean(above_at_scan)),
        "negative_mcg_among_scanned_pct": 100.0 * float(np.mean(neg_mcg)),
        "deescalated_at_scan_pct": 100.0 * float(np.sum(deescalated)) / denom_above_neg,
        "recovered_by_horizon_pct": 100.0 * float(np.sum(recovered)) / denom_deesc,
    }


def compute_calibration_metrics(
    p_final: np.ndarray, y: np.ndarray, n_bins: int = 10
) -> Dict[str, float]:
    """Compute Brier score and Expected Calibration Error (ECE) at the final wearable epoch."""
    brier = float(np.mean((p_final - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(y)
    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (p_final >= edges[b]) & (p_final < edges[b + 1])
        else:
            mask = (p_final >= edges[b]) & (p_final <= edges[b + 1])
        if np.any(mask):
            ece += (np.sum(mask) / N) * abs(float(np.mean(p_final[mask])) - float(np.mean(y[mask])))
    return {"brier": brier, "ece": float(ece)}


def _holm_adjust(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


def paired_holm_comparison(
    target: np.ndarray, baselines: Dict[str, np.ndarray]
) -> Dict[str, Dict[str, float]]:
    """Paired two-sided t-test, Wilcoxon signed-rank test, Cohen's dz, and Holm adjustment."""
    names = list(baselines.keys())
    raw_t_p = []
    raw_w_p = []
    stats_rows = {}

    for name in names:
        diff = np.asarray(target, dtype=np.float64) - np.asarray(baselines[name], dtype=np.float64)
        n = len(diff)
        mean_d = float(np.mean(diff))
        sd_d = float(np.std(diff, ddof=1))
        se_d = sd_d / np.sqrt(n)
        t_crit = float(student_t.ppf(0.975, df=n - 1))
        t_res = ttest_rel(target, baselines[name])
        w_res = wilcoxon(diff, zero_method="wilcox")

        raw_t_p.append(float(t_res.pvalue))
        raw_w_p.append(float(w_res.pvalue))
        stats_rows[name] = {
            "mean_diff": mean_d,
            "sd_diff": sd_d,
            "ci95_low": mean_d - t_crit * se_d,
            "ci95_high": mean_d + t_crit * se_d,
            "cohen_dz": mean_d / max(sd_d, 1e-12),
            "p_ttest_raw": float(t_res.pvalue),
            "p_wilcoxon_raw": float(w_res.pvalue),
        }

    adj_t = _holm_adjust(raw_t_p)
    adj_w = _holm_adjust(raw_w_p)
    for idx, name in enumerate(names):
        stats_rows[name]["p_ttest_holm"] = adj_t[idx]
        stats_rows[name]["p_wilcoxon_holm"] = adj_w[idx]
    return stats_rows
