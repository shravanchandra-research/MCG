"""Unit and mathematical invariance tests for journal-revision-v1."""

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
    soft_discordance_r7,
)


def test_r7_soft_discordance_operator():
    # Reproduces XOR on crisp binary inputs
    assert soft_discordance_r7(np.array([0.0]), np.array([0.0]))[0] == 0.0
    assert soft_discordance_r7(np.array([0.0]), np.array([1.0]))[0] == 1.0
    assert soft_discordance_r7(np.array([1.0]), np.array([0.0]))[0] == 1.0
    assert soft_discordance_r7(np.array([1.0]), np.array([1.0]))[0] == 0.0
    # Continuous soft activation at (0.5, 0.5) equals 0.375
    assert np.isclose(soft_discordance_r7(np.array([0.5]), np.array([0.5]))[0], 0.375)


def test_monotone_noisy_or_troponin_boost():
    z0 = np.array([0.0])
    q = np.array([[0.9]])
    ewma_low = np.array([[[0.2, 0.2, 0.2, 0.0]]])
    ewma_high = np.array([[[0.2, 0.2, 0.2, 1.8]]])
    s_low, _ = fuzzy_evidence_aggregation(z0, q, ewma_low, FuzzyConfig(w_isf=0.8))
    s_high, _ = fuzzy_evidence_aggregation(z0, q, ewma_high, FuzzyConfig(w_isf=0.8))
    assert s_high[0, 0] > s_low[0, 0]


def test_primary_maximum_budget_never_adds_ineligible_patients():
    # Only 5 eligible patients out of 100, while budget K_max = 15
    inv_raw = np.full(100, -1, dtype=np.int64)
    inv_raw[:5] = [0, 2, 1, 3, 0]
    q_surplus = np.ones((100, 12), dtype=np.float64) * 0.05

    primary = allocate_dp_maximum_budget(inv_raw, q_surplus, budget=0.15)
    assert np.sum(primary["inv"] >= 0) == 5
    assert np.all(primary["inv"][5:] == -1)
    assert np.isclose(primary["capacity_utilization"], 5.0 / 15.0)

    # Secondary exact-quota comparator fills up to 15
    secondary = allocate_exact_quota_benchmark(inv_raw, q_surplus, budget=0.15)
    assert np.sum(secondary["inv"] >= 0) == 15


def test_common_horizon_and_rule_in_only_safeguard():
    dev = generate_synthetic_cohort(CohortConfig(n_patients=1500), seed=11)
    test = generate_synthetic_cohort(CohortConfig(n_patients=800), seed=22)

    s_dev, _ = fuzzy_evidence_aggregation(dev["z0"], dev["q"], dev["ewma"])
    s_test, _ = fuzzy_evidence_aggregation(test["z0"], test["q"], test["ewma"])
    cal = fit_calibrator(s_dev, dev["y"], method="isotonic")
    p_dev = predict_calibrated(cal, s_dev, method="isotonic")
    p_test = predict_calibrated(cal, s_test, method="isotonic")

    dp_pol = fit_voi_dp_policy(p_dev, budget=0.15, cfg=DPConfig())
    inv_raw, q_surplus = predict_voi_dp_stopping(dp_pol, p_test)
    alloc = allocate_dp_maximum_budget(inv_raw, q_surplus, budget=0.15)
    assert np.sum(alloc["inv"] >= 0) <= int(np.floor(0.15 * 800))

    p_ref = compute_reference_posterior(test, CohortConfig(n_patients=800))
    res_std = evaluate_common_horizon_outcomes(
        p_ref, test["y"], test["mcg_result"], alloc["inv"], rule_in_only=False
    )
    res_ri = evaluate_common_horizon_outcomes(
        p_ref, test["y"], test["mcg_result"], alloc["inv"], rule_in_only=True
    )
    # Rule-in-only never increases missed high-risk cases relative to bidirectional update
    assert res_ri["missed_high_risk_pct"] <= res_std["missed_high_risk_pct"] + 1e-9

    diag = diagnose_negative_mcg_deescalation(p_ref, test["mcg_result"], alloc["inv"])
    assert 0.0 <= diag["deescalated_at_scan_pct"] <= 100.0


def test_queueing_offered_load_and_priority():
    inv = np.full(1000, -1, dtype=np.int64)
    inv[:140] = 0  # 14% selection -> 56 scanner arrivals/day at 400 hospital arrivals/day
    voi_pri = np.linspace(0.01, 0.20, 1000)
    y = (np.arange(1000) % 6 == 0).astype(np.int64)

    q_12h = simulate_scanner_queue(
        inv, voi_pri, y, QueueConfig(hospital_arrivals_per_day=400.0, operating_hours_per_day=12.0, n_days=10)
    )
    q_24h = simulate_scanner_queue(
        inv, voi_pri, y, QueueConfig(hospital_arrivals_per_day=400.0, operating_hours_per_day=24.0, n_days=10)
    )
    assert q_12h["offered_load"] > 1.0  # overloaded at 12h
    assert q_24h["offered_load"] < 1.0  # stable regime at 24h
