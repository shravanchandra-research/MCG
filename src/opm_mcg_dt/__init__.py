"""Time-Constrained Fuzzy Digital-Twin-Inspired Decision Framework for Selective OPM-MCG Invocation."""

from .simulator import CohortConfig, generate_synthetic_cohort, compute_reference_posterior
from .fuzzy_twin import (
    FuzzyConfig,
    soft_discordance_r7,
    fuzzy_evidence_aggregation,
    fit_calibrator,
    predict_calibrated,
)
from .voi_dp import (
    DPConfig,
    threshold_utility,
    expected_incremental_voi,
    fit_voi_dp_policy,
    predict_voi_dp_stopping,
)
from .allocation import (
    allocate_dp_maximum_budget,
    allocate_exact_quota_benchmark,
)
from .evaluation import (
    bayes_update_mcg,
    evaluate_common_horizon_outcomes,
    diagnose_negative_mcg_deescalation,
    compute_calibration_metrics,
    paired_holm_comparison,
)
from .queueing import QueueConfig, simulate_scanner_queue

__all__ = [
    "CohortConfig",
    "generate_synthetic_cohort",
    "compute_reference_posterior",
    "FuzzyConfig",
    "soft_discordance_r7",
    "fuzzy_evidence_aggregation",
    "fit_calibrator",
    "predict_calibrated",
    "DPConfig",
    "threshold_utility",
    "expected_incremental_voi",
    "fit_voi_dp_policy",
    "predict_voi_dp_stopping",
    "allocate_dp_maximum_budget",
    "allocate_exact_quota_benchmark",
    "bayes_update_mcg",
    "evaluate_common_horizon_outcomes",
    "diagnose_negative_mcg_deescalation",
    "compute_calibration_metrics",
    "paired_holm_comparison",
    "QueueConfig",
    "simulate_scanner_queue",
]
