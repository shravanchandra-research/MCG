"""Finite-horizon VOI optimal stopping via backward induction and Lagrangian bisection (Algorithm 2)."""

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np


@dataclass
class DPConfig:
    theta: float = 0.12
    c_test: float = 0.002
    tau_c_min: float = 240.0
    dt_minutes: float = 10.0
    n_bins: int = 40
    bisection_steps: int = 40
    mcg_se: float = 0.83
    mcg_sp: float = 0.77


def threshold_utility(p: np.ndarray, theta: float = 0.12) -> np.ndarray:
    """Decision-curve net utility U_0(p) = max(0, p - (1 - p) * theta / (1 - theta))."""
    odds_ratio = theta / (1.0 - theta)
    return np.maximum(0.0, p - (1.0 - p) * odds_ratio)


def expected_incremental_voi(
    p: np.ndarray, theta: float = 0.12, se: float = 0.83, sp: float = 0.77
) -> np.ndarray:
    """Expected incremental Value of Information (VOI) of an MCG test at posterior p."""
    p_pos = p * se + (1.0 - p) * (1.0 - sp)
    p_neg = np.maximum(1.0 - p_pos, 1e-12)
    p_pos_safe = np.maximum(p_pos, 1e-12)

    post_pos = (p * se) / p_pos_safe
    post_neg = (p * (1.0 - se)) / p_neg

    u_post = p_pos * threshold_utility(post_pos, theta) + p_neg * threshold_utility(post_neg, theta)
    return np.maximum(0.0, u_post - threshold_utility(p, theta))


def _nearest_occupied_1d(values: np.ndarray, occupied: np.ndarray) -> Tuple[np.ndarray, int]:
    """Fill empty bin cells using nearest occupied bin; return filled array and fallback count."""
    K = len(values)
    occ_idx = np.where(occupied)[0]
    if len(occ_idx) == 0:
        return np.zeros_like(values), K
    filled = values.copy()
    n_fallbacks = 0
    for b in range(K):
        if not occupied[b]:
            nearest = occ_idx[np.argmin(np.abs(occ_idx - b))]
            filled[b] = values[nearest]
            n_fallbacks += 1
    return filled, n_fallbacks


def _solve_dp_for_lambda(
    mean_voi: np.ndarray,
    trans_probs: np.ndarray,
    disc: np.ndarray,
    c_test: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run backward induction for a candidate Lagrange multiplier lam (0-indexed t = 0..T-1)."""
    T, K = mean_voi.shape
    g = disc[:, None] * mean_voi - c_test - lam
    V = np.zeros((T, K), dtype=np.float64)
    stop = np.zeros((T, K), dtype=bool)

    # Terminal epoch T - 1
    V[T - 1] = np.maximum(0.0, g[T - 1])
    stop[T - 1] = g[T - 1] > 0.0

    # Backward induction for t = T - 2 down to 0
    for t in range(T - 2, -1, -1):
        cont = trans_probs[t] @ V[t + 1]
        stop[t] = (g[t] > 0.0) & (g[t] >= cont)
        V[t] = np.maximum(0.0, np.maximum(g[t], cont))
    return stop, g


def _apply_stopping_boundary(
    bin_trajs: np.ndarray, stop: np.ndarray, g: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply stopping mask to discrete trajectories; return first stopping epoch (-1 if none) and Q."""
    N, T = bin_trajs.shape
    inv = np.full(N, -1, dtype=np.int64)
    q_mat = np.zeros((N, T), dtype=np.float64)
    for t in range(T):
        b_t = bin_trajs[:, t]
        q_mat[:, t] = g[t, b_t]
        eligible_now = (inv == -1) & stop[t, b_t]
        inv[eligible_now] = t
    return inv, q_mat


def fit_voi_dp_policy(
    p_dev: np.ndarray, budget: float, cfg: DPConfig = DPConfig()
) -> Dict[str, object]:
    """Fit quantile bins, empirical transitions, mean VOI, and Lagrange multiplier on DEV only."""
    N_dev, T = p_dev.shape
    K = cfg.n_bins

    # Pooled empirical quantile boundaries
    quantiles = np.linspace(0.0, 1.0, K + 1)[1:-1]
    bin_edges = np.quantile(p_dev.reshape(-1), quantiles)
    b_dev = np.digitize(p_dev, bin_edges, right=False)  # in {0..K-1}

    voi_dev = expected_incremental_voi(p_dev, theta=cfg.theta, se=cfg.mcg_se, sp=cfg.mcg_sp)
    disc = np.exp(-((np.arange(T) + 1.0) * cfg.dt_minutes) / cfg.tau_c_min)

    mean_voi = np.zeros((T, K), dtype=np.float64)
    voi_fallbacks = 0
    for t in range(T):
        raw_m = np.zeros(K, dtype=np.float64)
        occ = np.zeros(K, dtype=bool)
        for b in range(K):
            mask = b_dev[:, t] == b
            if np.any(mask):
                raw_m[b] = float(np.mean(voi_dev[mask, t]))
                occ[b] = True
        mean_voi[t], fb = _nearest_occupied_1d(raw_m, occ)
        voi_fallbacks += fb

    trans_probs = np.zeros((T - 1, K, K), dtype=np.float64)
    trans_fallbacks = 0
    for t in range(T - 1):
        counts = np.zeros((K, K), dtype=np.float64)
        np.add.at(counts, (b_dev[:, t], b_dev[:, t + 1]), 1.0)
        row_sums = counts.sum(axis=1)
        occ_rows = row_sums > 0
        occ_idx = np.where(occ_rows)[0]
        for b in range(K):
            if occ_rows[b]:
                trans_probs[t, b] = counts[b] / row_sums[b]
            elif len(occ_idx) > 0:
                nearest = occ_idx[np.argmin(np.abs(occ_idx - b))]
                trans_probs[t, b] = counts[nearest] / row_sums[nearest]
                trans_fallbacks += 1
            else:
                trans_probs[t, b, b] = 1.0
                trans_fallbacks += 1

    # 40-step Lagrangian bisection so DEV eligibility <= budget
    lo = 0.0
    hi = float(np.max(disc[:, None] * mean_voi) - cfg.c_test)
    hi = max(hi, 0.0)
    for _ in range(cfg.bisection_steps):
        mid = 0.5 * (lo + hi)
        stop_mid, g_mid = _solve_dp_for_lambda(mean_voi, trans_probs, disc, cfg.c_test, mid)
        inv_mid, _ = _apply_stopping_boundary(b_dev, stop_mid, g_mid)
        elig_rate = float(np.mean(inv_mid >= 0))
        if elig_rate > budget:
            lo = mid
        else:
            hi = mid

    stop_star, g_star = _solve_dp_for_lambda(mean_voi, trans_probs, disc, cfg.c_test, hi)
    inv_dev, _ = _apply_stopping_boundary(b_dev, stop_star, g_star)

    return {
        "bin_edges": bin_edges,
        "mean_voi": mean_voi,
        "trans_probs": trans_probs,
        "disc": disc,
        "lambda_star": hi,
        "stop_boundary": stop_star,
        "g_table": g_star,
        "dev_eligibility_rate": float(np.mean(inv_dev >= 0)),
        "fallback_diagnostics": {
            "empty_mean_voi_cells": voi_fallbacks,
            "empty_transition_rows": trans_fallbacks,
        },
        "cfg": cfg,
    }


def predict_voi_dp_stopping(
    policy: Dict[str, object], p_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Map test trajectories to DEV quantile bins and apply DP stopping boundary."""
    b_test = np.digitize(p_test, policy["bin_edges"], right=False)
    return _apply_stopping_boundary(b_test, policy["stop_boundary"], policy["g_table"])
