"""Synthetic state-space cohort generator and generative reference posterior (Algorithm 7)."""

from dataclasses import dataclass
from typing import Dict
import numpy as np
from scipy.special import expit, logit


@dataclass
class CohortConfig:
    n_patients: int = 10_000
    n_epochs: int = 12
    dt_minutes: float = 10.0
    prevalence: float = 0.15
    mu_pretest: float = 1.0
    ewma_alpha: float = 0.35
    d_disc: float = 0.85
    d_spo2: float = 0.65
    d_bp: float = 0.60
    d_trop: float = 0.80
    isf_tau_min: float = 60.0
    mcg_se: float = 0.83
    mcg_sp: float = 0.77
    missing_prob: float = 0.05


def generate_synthetic_cohort(cfg: CohortConfig, seed: int) -> Dict[str, np.ndarray]:
    """Generate longitudinal wearable + modeled ISF trajectories and conditional MCG outcomes."""
    rng = np.random.default_rng(seed)
    N, T = cfg.n_patients, cfg.n_epochs

    # Latent binary ischemia state y in {0, 1}
    y = (rng.random(N) < cfg.prevalence).astype(np.int64)

    # Pretest clinical log-odds z0 ~ N(mu_pretest * y, 1)
    z0 = rng.normal(loc=cfg.mu_pretest * y, scale=1.0, size=N)

    # Patient-level random effect and autoregressive latent physiological drift
    u_i = rng.normal(loc=0.0, scale=0.7, size=(N, 1))
    latent = np.zeros((N, T), dtype=np.float64)
    latent[:, 0] = rng.normal(0.0, 0.5, size=N)
    for t in range(1, T):
        latent[:, t] = 0.75 * latent[:, t - 1] + rng.normal(0.0, 0.35, size=N)

    # Time-varying ECG signal quality q_{i,t} in [0, 1] with persistent motion artefacts
    q = rng.beta(5.0, 2.0, size=(N, T))
    artefact_start = rng.integers(0, T, size=N)
    has_artefact = rng.random(N) < 0.18
    for i in range(N):
        if has_artefact[i]:
            end = min(T, artefact_start[i] + 3)
            q[i, artefact_start[i]:end] *= 0.35
    q = np.clip(q, 0.05, 1.0)
    attenuation = 0.4 + 0.6 * q

    # Observation intervals t = 0..T-1 -> elapsed times (t+1)*dt_minutes
    elapsed_min = (np.arange(T)[None, :] + 1.0) * cfg.dt_minutes
    isf_ramp = 1.0 - np.exp(-elapsed_min / cfg.isf_tau_min)

    y_col = y[:, None]
    x_disc = attenuation * (cfg.d_disc * y_col + 0.35 * latent + 0.25 * u_i) + rng.normal(0.0, 0.45, (N, T))
    x_spo2 = attenuation * (cfg.d_spo2 * y_col + 0.30 * latent + 0.20 * u_i) + rng.normal(0.0, 0.45, (N, T))
    x_bp = attenuation * (cfg.d_bp * y_col + 0.30 * latent + 0.20 * u_i) + rng.normal(0.0, 0.45, (N, T))
    x_isf = isf_ramp * (cfg.d_trop * y_col + 0.25 * u_i) + rng.normal(0.0, 0.35, (N, T))

    # Modality-specific missingness handled via carry-forward / zero-imputation before EWMA
    raw_channels = np.stack([x_disc, x_spo2, x_bp, x_isf], axis=-1)  # (N, T, 4)
    miss_mask = rng.random((N, T, 4)) < cfg.missing_prob
    raw_obs = raw_channels.copy()
    raw_obs[miss_mask] = 0.0

    # EWMA accumulator: E_0 = X_0; E_k = (1 - alpha) E_{k-1} + alpha X_k
    ewma = np.zeros_like(raw_obs)
    ewma[:, 0, :] = raw_obs[:, 0, :]
    alpha = cfg.ewma_alpha
    for t in range(1, T):
        ewma[:, t, :] = (1.0 - alpha) * ewma[:, t - 1, :] + alpha * raw_obs[:, t, :]

    # Simulated binary MCG result conditional on latent y (illustrative operating point)
    p_mcg_pos = np.where(y == 1, cfg.mcg_se, 1.0 - cfg.mcg_sp)
    mcg_result = (rng.random(N) < p_mcg_pos).astype(np.int64)

    return {
        "y": y,
        "z0": z0,
        "q": q,
        "raw_channels": raw_obs,
        "ewma": ewma,
        "mcg_result": mcg_result,
    }


def compute_reference_posterior(cohort: Dict[str, np.ndarray], cfg: CohortConfig) -> np.ndarray:
    """Compute exact generative Bayesian wearable posterior p_ref(i, t) for uniform evaluation."""
    z0 = cohort["z0"]
    q = cohort["q"]
    ewma = cohort["ewma"]
    N, T, _ = ewma.shape

    prior_logit = logit(np.clip(cfg.prevalence, 1e-6, 1.0 - 1e-6))
    # Pretest likelihood ratio: z0 ~ N(mu*y, 1) -> llr_z0 = mu*z0 - 0.5*mu^2
    llr_z0 = cfg.mu_pretest * z0 - 0.5 * (cfg.mu_pretest ** 2)

    elapsed_min = (np.arange(T)[None, :] + 1.0) * cfg.dt_minutes
    isf_ramp = 1.0 - np.exp(-elapsed_min / cfg.isf_tau_min)
    att = 0.4 + 0.6 * q

    # Cumulative longitudinal evidence log-likelihood ratio across epochs 0..t
    post = np.zeros((N, T), dtype=np.float64)
    cum_llr = llr_z0.copy()
    eff_var = 0.35 ** 2 + 0.25 ** 2 + 0.45 ** 2
    for t in range(T):
        s_disc = att[:, t] * cfg.d_disc
        s_spo2 = att[:, t] * cfg.d_spo2
        s_bp = att[:, t] * cfg.d_bp
        s_isf = isf_ramp[:, t] * cfg.d_trop

        step_llr = (
            (s_disc * ewma[:, t, 0] - 0.5 * s_disc ** 2)
            + (s_spo2 * ewma[:, t, 1] - 0.5 * s_spo2 ** 2)
            + (s_bp * ewma[:, t, 2] - 0.5 * s_bp ** 2)
            + (s_isf * ewma[:, t, 3] - 0.5 * s_isf ** 2)
        ) / eff_var
        cum_llr = cum_llr + 0.35 * step_llr
        post[:, t] = expit(prior_logit + cum_llr)
    return np.clip(post, 1e-6, 1.0 - 1e-6)
