"""Zero-order Takagi-Sugeno fuzzy evidence layer and probability calibration (Algorithm 1)."""

from dataclasses import dataclass, field
from typing import Tuple, Union
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class FuzzyConfig:
    w_isf: float = 0.50
    prior_weight: float = 0.10
    prior_mean: float = 0.20
    consequents: Tuple[float, ...] = field(
        default=(0.60, 0.30, 0.05, 0.55, 0.40, 0.75, 0.45, 0.70, 0.95, 0.85)
    )


def _up(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def soft_discordance_r7(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Custom continuous soft-discordance operator phi(a, b) = max(a, b) * (1 - a * b).

    Reproduces XOR on crisp {0, 1} inputs while providing smooth single-channel
    discordance activation on [0, 1]^2 (e.g., phi(0.5, 0.5) = 0.375).
    """
    return np.maximum(a, b) * (1.0 - a * b)


def fuzzy_evidence_aggregation(
    z0: np.ndarray,
    q: np.ndarray,
    ewma: np.ndarray,
    cfg: FuzzyConfig = FuzzyConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate 10-rule Takagi-Sugeno fuzzy evidence layer with monotone noisy-OR ISF boost.

    Args:
        z0: Pretest log-odds, shape (N,) or (N, T)
        q: Signal quality in [0, 1], shape (N, T)
        ewma: EWMA channels [disc, spo2, bp, isf], shape (N, T, 4)
        cfg: FuzzyConfig with analyst-defined w_isf and rule consequents c[1..10]

    Returns:
        s: Fuzzy suspicion score in [0, 1], shape (N, T)
        dom_share: Dominant weighted rule-contribution share in [0, 1], shape (N, T)
    """
    if z0.ndim == 1:
        z0_grid = np.broadcast_to(z0[:, None], q.shape)
    else:
        z0_grid = z0

    e_disc = ewma[..., 0]
    e_spo2 = ewma[..., 1]
    e_bp = ewma[..., 2]
    e_isf = ewma[..., 3]

    # Shoulder membership functions
    mu_hi = _up(z0_grid, 0.5, 2.0)
    mu_lo = 1.0 - _up(z0_grid, -0.5, 1.0)
    mu_mod = np.clip(1.0 - mu_hi - mu_lo, 0.0, 1.0)

    mu_clean = _up(q, 0.5, 0.8)
    mu_disc = _up(e_disc, 0.0, 1.2)
    mu_spo = _up(e_spo2, 0.0, 1.2)
    mu_bp = _up(e_bp, 0.0, 1.2)
    mu_rise = _up(e_isf, 0.2, 1.2)
    mu_steep = _up(e_isf, 1.0, 2.0)
    mu_norm = (1.0 - mu_disc) * (1.0 - mu_spo) * (1.0 - mu_bp)

    # Ten rule firing strengths F_1..F_10
    F = np.stack(
        [
            mu_hi,                                              # R1: Pretest high
            mu_mod,                                             # R2: Pretest moderate
            mu_lo * mu_norm,                                    # R3: Pretest low & wearables normal
            mu_disc * mu_clean,                                 # R4: ECG-PPG discordant & clean
            mu_disc * (1.0 - mu_clean),                         # R5: ECG-PPG discordant & poor quality
            mu_spo * mu_bp,                                     # R6: Combined hemodynamic drift
            soft_discordance_r7(mu_spo, mu_bp),                 # R7: Soft single-channel discordance
            cfg.w_isf * mu_rise * (1.0 - mu_steep),             # R8: Rising ISF (reliability-weighted)
            cfg.w_isf * mu_steep,                               # R9: Steeply rising ISF (weighted)
            mu_hi * mu_disc,                                    # R10: Synergistic pretest + discordance
        ],
        axis=-1,
    )  # (N, T, 10)

    c = np.asarray(cfg.consequents, dtype=np.float64)
    weighted = F * c[None, None, :]

    # Non-ISF base suspicion s0 from R1..R7 and R10 (indices 0..6, 9)
    non_isf_idx = [0, 1, 2, 3, 4, 5, 6, 9]
    num = np.sum(weighted[..., non_isf_idx], axis=-1) + cfg.prior_weight * cfg.prior_mean
    den = np.sum(F[..., non_isf_idx], axis=-1) + cfg.prior_weight
    s0 = num / den

    # Monotone noisy-OR troponin boost from R8 (idx 7) and R9 (idx 8)
    boost = np.maximum(weighted[..., 7], weighted[..., 8])
    s = 1.0 - (1.0 - s0) * (1.0 - boost)

    # Rule-layer traceability statistic: dominant weighted rule-contribution share
    total_weighted = np.maximum(np.sum(weighted, axis=-1), 1e-9)
    dom_share = np.max(weighted, axis=-1) / total_weighted
    return np.clip(s, 0.0, 1.0), dom_share


def fit_calibrator(
    scores_dev: np.ndarray, y_dev: np.ndarray, method: str = "isotonic"
) -> Union[IsotonicRegression, LogisticRegression]:
    """Fit probability calibration on development trajectories only."""
    N, T = scores_dev.shape
    x_flat = scores_dev.reshape(-1)
    y_flat = np.repeat(y_dev, T)
    if method == "isotonic":
        cal = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        cal.fit(x_flat, y_flat)
        return cal
    if method == "platt":
        cal = LogisticRegression(C=1e4)
        cal.fit(x_flat[:, None], y_flat)
        return cal
    raise ValueError(f"Unsupported calibration method: {method}")


def predict_calibrated(
    calibrator: Union[IsotonicRegression, LogisticRegression],
    scores: np.ndarray,
    method: str = "isotonic",
) -> np.ndarray:
    """Map raw longitudinal suspicion scores to calibrated probabilities in (0, 1)."""
    shape = scores.shape
    x_flat = scores.reshape(-1)
    if method == "isotonic":
        probs = calibrator.predict(x_flat)
    elif method == "platt":
        probs = calibrator.predict_proba(x_flat[:, None])[:, 1]
    else:
        raise ValueError(f"Unsupported calibration method: {method}")
    return np.clip(probs.reshape(shape), 1e-4, 1.0 - 1e-4)
