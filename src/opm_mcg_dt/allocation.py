"""Primary DP-eligible maximum-budget allocation (Algorithm 3) and secondary exact-quota benchmark (Algorithm 4)."""

from typing import Dict
import numpy as np


def allocate_dp_maximum_budget(
    inv_raw: np.ndarray, q_surplus: np.ndarray, budget: float
) -> Dict[str, object]:
    """Primary allocation: hard capacity ceiling K_max = floor(B * N); never adds ineligible patients."""
    N = len(inv_raw)
    k_max = int(np.floor(budget * N))
    eligible_idx = np.where(inv_raw >= 0)[0]
    n_eligible = len(eligible_idx)

    inv_final = np.full(N, -1, dtype=np.int64)
    if k_max <= 0 or n_eligible == 0:
        pass
    elif n_eligible <= k_max:
        # Leave unused capacity unfilled when |E| <= K_max
        inv_final[eligible_idx] = inv_raw[eligible_idx]
    else:
        # Rank ONLY eligible patients by discounted Lagrangian surplus Q[i, inv_raw[i]]
        # Deterministic tie-breaking: higher surplus -> earlier stopping epoch -> lower patient index
        ep = inv_raw[eligible_idx]
        surplus = q_surplus[eligible_idx, ep]
        order = np.lexsort((eligible_idx, ep, -surplus))
        chosen = eligible_idx[order[:k_max]]
        inv_final[chosen] = inv_raw[chosen]

    n_scanned = int(np.sum(inv_final >= 0))
    return {
        "policy_type": "primary_dp_maximum_budget",
        "inv": inv_final,
        "eligible_rate": n_eligible / N,
        "scan_rate": n_scanned / N,
        "capacity_utilization": (n_scanned / k_max) if k_max > 0 else 0.0,
    }


def allocate_exact_quota_benchmark(
    inv_raw: np.ndarray, priority_matrix: np.ndarray, budget: float
) -> Dict[str, object]:
    """Secondary retrospective comparator: forces exact K_max = floor(B * N) scans."""
    N, T = priority_matrix.shape
    k_max = int(np.floor(budget * N))
    inv_final = np.full(N, -1, dtype=np.int64)
    if k_max <= 0:
        return {
            "policy_type": "secondary_exact_quota_benchmark",
            "inv": inv_final,
            "scan_rate": 0.0,
            "capacity_utilization": 0.0,
        }

    eligible_idx = np.where(inv_raw >= 0)[0]
    if len(eligible_idx) >= k_max:
        ep = inv_raw[eligible_idx]
        pri = priority_matrix[eligible_idx, ep]
        order = np.lexsort((eligible_idx, ep, -pri))
        chosen = eligible_idx[order[:k_max]]
        inv_final[chosen] = inv_raw[chosen]
    else:
        # Retain all DP-eligible patients at their DP epoch, then fill shortfall from ineligible set
        inv_final[eligible_idx] = inv_raw[eligible_idx]
        shortfall = k_max - len(eligible_idx)
        ineligible_idx = np.where(inv_raw < 0)[0]
        best_ep = np.argmax(priority_matrix[ineligible_idx], axis=1)
        best_pri = priority_matrix[ineligible_idx, best_ep]
        fill_order = np.lexsort((ineligible_idx, best_ep, -best_pri))
        fill_chosen = ineligible_idx[fill_order[:shortfall]]
        inv_final[fill_chosen] = best_ep[fill_order[:shortfall]]

    n_scanned = int(np.sum(inv_final >= 0))
    return {
        "policy_type": "secondary_exact_quota_benchmark",
        "inv": inv_final,
        "scan_rate": n_scanned / N,
        "capacity_utilization": n_scanned / k_max,
    }
