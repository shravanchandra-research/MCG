"""Reproducible benchmark runner for branch: journal-revision-v1."""

import argparse
import json
import numpy as np
from opm_mcg_dt import (
    CohortConfig,
    DPConfig,
    FuzzyConfig,
    QueueConfig,
    allocate_dp_maximum_budget,
    allocate_exact_quota_benchmark,
    compute_calibration_metrics,
    compute_reference_posterior,
    diagnose_negative_mcg_deescalation,
    evaluate_common_horizon_outcomes,
    expected_incremental_voi,
    fit_calibrator,
    fit_voi_dp_policy,
    fuzzy_evidence_aggregation,
    generate_synthetic_cohort,
    paired_holm_comparison,
    predict_calibrated,
    predict_voi_dp_stopping,
    simulate_scanner_queue,
)


def run_benchmark(n_replicates: int = 30, n_dev: int = 20_000, n_test: int = 10_000, budget: float = 0.15):
    dp_cfg = DPConfig()
    fuzzy_cfg = FuzzyConfig()

    nb_fuzzy_iso = []
    nb_no_mcg = []
    nb_random = []
    nb_rule_in = []
    elig_rates = []
    scan_rates = []

    for rep in range(n_replicates):
        dev = generate_synthetic_cohort(CohortConfig(n_patients=n_dev), seed=10_000 + rep)
        test = generate_synthetic_cohort(CohortConfig(n_patients=n_test), seed=20_000 + rep)

        s_dev, _ = fuzzy_evidence_aggregation(dev["z0"], dev["q"], dev["ewma"], fuzzy_cfg)
        s_test, _ = fuzzy_evidence_aggregation(test["z0"], test["q"], test["ewma"], fuzzy_cfg)

        cal = fit_calibrator(s_dev, dev["y"], method="isotonic")
        p_dev = predict_calibrated(cal, s_dev, method="isotonic")
        p_test = predict_calibrated(cal, s_test, method="isotonic")

        dp_pol = fit_voi_dp_policy(p_dev, budget=budget, cfg=dp_cfg)
        inv_raw, q_surplus = predict_voi_dp_stopping(dp_pol, p_test)
        alloc = allocate_dp_maximum_budget(inv_raw, q_surplus, budget=budget)

        p_ref = compute_reference_posterior(test, CohortConfig(n_patients=n_test))
        res_std = evaluate_common_horizon_outcomes(
            p_ref, test["y"], test["mcg_result"], alloc["inv"], rule_in_only=False
        )
        res_ri = evaluate_common_horizon_outcomes(
            p_ref, test["y"], test["mcg_result"], alloc["inv"], rule_in_only=True
        )
        res_no = evaluate_common_horizon_outcomes(
            p_ref, test["y"], test["mcg_result"], np.full(n_test, -1, dtype=np.int64)
        )

        rng = np.random.default_rng(30_000 + rep)
        inv_rand = np.full(n_test, -1, dtype=np.int64)
        inv_rand[rng.choice(n_test, size=int(np.floor(budget * n_test)), replace=False)] = 0
        res_rand = evaluate_common_horizon_outcomes(p_ref, test["y"], test["mcg_result"], inv_rand)

        nb_fuzzy_iso.append(res_std["cost_adjusted_nb_per_1000"])
        nb_rule_in.append(res_ri["cost_adjusted_nb_per_1000"])
        nb_no_mcg.append(res_no["cost_adjusted_nb_per_1000"])
        nb_random.append(res_rand["cost_adjusted_nb_per_1000"])
        elig_rates.append(100.0 * alloc["eligible_rate"])
        scan_rates.append(100.0 * alloc["scan_rate"])

    stats = paired_holm_comparison(
        np.array(nb_fuzzy_iso),
        {"No MCG": np.array(nb_no_mcg), "Random": np.array(nb_random)},
    )
    summary = {
        "n_replicates": n_replicates,
        "fuzzy_voi_isotonic_nb_mean": float(np.mean(nb_fuzzy_iso)),
        "fuzzy_voi_isotonic_nb_sd": float(np.std(nb_fuzzy_iso, ddof=1)),
        "fuzzy_voi_rule_in_nb_mean": float(np.mean(nb_rule_in)),
        "no_mcg_nb_mean": float(np.mean(nb_no_mcg)),
        "random_nb_mean": float(np.mean(nb_random)),
        "mean_dp_eligibility_pct": float(np.mean(elig_rates)),
        "mean_scan_rate_pct": float(np.mean(scan_rates)),
        "paired_holm_stats": stats,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=30)
    parser.add_argument("--n-dev", type=int, default=20000)
    parser.add_argument("--n-test", type=int, default=10000)
    parser.add_argument("--budget", type=float, default=0.15)
    args = parser.parse_args()
    run_benchmark(args.replicates, args.n_dev, args.n_test, args.budget)
