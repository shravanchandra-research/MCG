"""Non-preemptive single-scanner FIFO vs. VOI-priority queueing simulator (Algorithm 5)."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class QueueConfig:
    hospital_arrivals_per_day: float = 400.0
    operating_hours_per_day: float = 24.0
    exam_mean_min: float = 20.0
    exam_sd_min: float = 0.0  # 0.0 -> deterministic 20 min; >0 -> Gamma(mean, sd)
    dt_minutes: float = 10.0
    n_days: int = 30


def _next_open_time(t_min: float, open_min_per_day: float) -> float:
    """Shift timestamp forward if it falls outside the daily [0, open_min_per_day) window."""
    if open_min_per_day >= 1440.0:
        return t_min
    day = np.floor(t_min / 1440.0)
    in_day = t_min - day * 1440.0
    if in_day < open_min_per_day:
        return t_min
    return (day + 1.0) * 1440.0


def simulate_scanner_queue(
    inv: np.ndarray,
    voi_priority: np.ndarray,
    y: np.ndarray,
    cfg: QueueConfig = QueueConfig(),
    mode: str = "voi_priority",
    seed: int = 42,
) -> Dict[str, float]:
    """Simulate a non-preemptive single-scanner queue under FIFO or VOI-priority discipline."""
    rng = np.random.default_rng(seed)
    N = len(inv)
    selected_prob = float(np.mean(inv >= 0))
    scanner_arrivals_per_day = cfg.hospital_arrivals_per_day * selected_prob
    capacity_per_day = (cfg.operating_hours_per_day * 60.0) / cfg.exam_mean_min
    offered_load = scanner_arrivals_per_day / capacity_per_day

    # Generate Poisson hospital arrivals over cfg.n_days and thin to selected patients
    total_minutes = cfg.n_days * 1440.0
    expected_arrivals = int(rng.poisson(cfg.hospital_arrivals_per_day * cfg.n_days))
    if expected_arrivals == 0 or not np.any(inv >= 0):
        return {
            "mode": mode,
            "scanner_arrivals_per_day": scanner_arrivals_per_day,
            "offered_load": offered_load,
            "median_hr_wait_min": 0.0,
            "p90_hr_wait_min": 0.0,
            "median_all_wait_min": 0.0,
            "p90_all_wait_min": 0.0,
        }

    hosp_arrivals = np.sort(rng.uniform(0.0, total_minutes, size=expected_arrivals))
    patient_ids = rng.integers(0, N, size=expected_arrivals)
    sel_mask = inv[patient_ids] >= 0
    arr_times = hosp_arrivals[sel_mask]
    sel_ids = patient_ids[sel_mask]

    if len(sel_ids) == 0:
        return {
            "mode": mode,
            "scanner_arrivals_per_day": scanner_arrivals_per_day,
            "offered_load": offered_load,
            "median_hr_wait_min": 0.0,
            "p90_hr_wait_min": 0.0,
            "median_all_wait_min": 0.0,
            "p90_all_wait_min": 0.0,
        }

    ready_times = arr_times + (inv[sel_ids] + 1.0) * cfg.dt_minutes
    order = np.argsort(ready_times)
    ready_times = ready_times[order]
    sel_ids = sel_ids[order]
    pri = voi_priority[sel_ids]
    is_hr = y[sel_ids] == 1

    n_jobs = len(sel_ids)
    if cfg.exam_sd_min > 0.0:
        shape = (cfg.exam_mean_min / cfg.exam_sd_min) ** 2
        scale = (cfg.exam_sd_min ** 2) / cfg.exam_mean_min
        durations = rng.gamma(shape, scale, size=n_jobs)
    else:
        durations = np.full(n_jobs, cfg.exam_mean_min, dtype=np.float64)

    open_min_per_day = cfg.operating_hours_per_day * 60.0
    wait_times = np.zeros(n_jobs, dtype=np.float64)
    waiting: List[int] = []
    next_idx = 0
    now = 0.0

    while next_idx < n_jobs or len(waiting) > 0:
        if len(waiting) == 0:
            now = max(now, float(ready_times[next_idx]))
        now = _next_open_time(now, open_min_per_day)

        while next_idx < n_jobs and ready_times[next_idx] <= now:
            waiting.append(next_idx)
            next_idx += 1

        if mode == "fifo":
            pick_pos = 0  # waiting list is already ordered by ready_times
        elif mode == "voi_priority":
            pick_pos = int(np.argmax([pri[j] for j in waiting]))
        else:
            raise ValueError(f"Unknown queue mode: {mode}")

        job = waiting.pop(pick_pos)
        wait_times[job] = now - float(ready_times[job])
        now += float(durations[job])

    hr_waits = wait_times[is_hr] if np.any(is_hr) else wait_times
    return {
        "mode": mode,
        "scanner_arrivals_per_day": scanner_arrivals_per_day,
        "offered_load": offered_load,
        "median_hr_wait_min": float(np.median(hr_waits)),
        "p90_hr_wait_min": float(np.percentile(hr_waits, 90)),
        "median_all_wait_min": float(np.median(wait_times)),
        "p90_all_wait_min": float(np.percentile(wait_times, 90)),
    }
