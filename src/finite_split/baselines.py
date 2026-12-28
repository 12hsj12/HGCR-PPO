"""Three-tier baseline schedulers and statistical significance tests."""

from __future__ import annotations

import math
import time
from statistics import mean
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from schedule_validator import validate_schedule
from src.finite_split.env import NonAnticipativeFiniteSplitEnv
from src.finite_split.water_filling import legacy_inv_p_split


def _choose_job(env: NonAnticipativeFiniteSplitEnv, rule: str, released: Sequence[str]) -> str:
    if rule == "FIFO":
        return min(released, key=lambda j: (env.job_by_id[j].release_time, j))
    if rule == "SPT":
        return min(
            released,
            key=lambda j: (
                mean(env.instance.processing_time[j][m] for m in env.job_by_id[j].candidate_machines),
                j,
            ),
        )
    if rule == "LPT":
        return max(
            released,
            key=lambda j: (
                mean(env.instance.processing_time[j][m] for m in env.job_by_id[j].candidate_machines),
                j,
            ),
        )
    if rule == "MinLoad":
        return min(
            released,
            key=lambda j: (
                mean(env.machine_available_time[m] for m in env.job_by_id[j].candidate_machines),
                env.job_by_id[j].release_time,
                j,
            ),
        )
    if rule == "Narrow":
        return min(
            released,
            key=lambda j: (
                len(env.job_by_id[j].candidate_machines),
                env.plan_job(j, "wf_max")[0],
                j,
            ),
        )
    raise ValueError(f"Unknown job rule: {rule!r}")


DETERMINISTIC_BASELINES: Dict[str, Tuple[str, str]] = {
    # Tier 1: Classic dispatching rules (NoSplit)
    "FIFO_NoSplit": ("FIFO", "nosplit"),
    "SPT_NoSplit": ("SPT", "nosplit"),
    "MinLoad_NoSplit": ("MinLoad", "nosplit"),
    # Tier 2: Adapted static inverse-speed splitting heuristic
    "InvP_Split_Adapted": ("MinLoad", "legacy_inv_p"),
    # Tier 3: Strong domain heuristics with identical exact Water-Filling
    "MinLoad_WF_max": ("MinLoad", "wf_max"),
    "LPT_WF_max": ("LPT", "wf_max"),
    "Narrow_WF_max": ("Narrow", "wf_max"),
}


def run_deterministic_baseline(
    instance,
    baseline_name: str,
    machine_initial_available: Optional[Dict[str, float]] = None,
    global_split_cap: Optional[int] = None,
) -> Dict:
    if baseline_name not in DETERMINISTIC_BASELINES:
        raise ValueError(f"Unknown baseline {baseline_name!r}. Valid: {list(DETERMINISTIC_BASELINES)}")
    job_rule, split_mode = DETERMINISTIC_BASELINES[baseline_name]

    env = NonAnticipativeFiniteSplitEnv(
        instance=instance,
        machine_initial_available=machine_initial_available,
        global_split_cap=global_split_cap,
        use_water_filling=(split_mode != "legacy_inv_p"),
    )

    t0 = time.perf_counter()
    steps = 0
    while not env.is_done():
        released = env.get_schedulable_jobs()
        job_id = _choose_job(env, job_rule, released)
        if split_mode == "legacy_inv_p":
            avail = env._effective_avail(job_id)
            pt = env.instance.processing_time[job_id]
            cap = env._effective_max_split(job_id)
            _, ratios = legacy_inv_p_split(avail, pt, env.job_by_id[job_id].candidate_machines, cap)
        else:
            _, ratios = env.plan_job(job_id, split_mode)
        env.execute_assignment(job_id, ratios)
        steps += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    val = validate_schedule(env, instance)
    split_counts = [len(js.subtasks) for js in env.scheduled_jobs.values()]
    return {
        "method": baseline_name,
        "cmax": float(env.current_cmax),
        "runtime_ms": float(elapsed_ms),
        "step_ms": float(elapsed_ms / max(1, steps)),
        "is_valid": bool(val["is_valid_schedule"]),
        "split_task_ratio": sum(1 for c in split_counts if c > 1) / float(max(1, len(split_counts))),
        "avg_split_count": mean(split_counts) if split_counts else 1.0,
        "env": env,
    }


def wilcoxon_signed_rank_test(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank test returning (statistic, p_value).

    Uses scipy.stats.wilcoxon if available; otherwise uses a normal approximation
    with tie correction (accurate for n >= 20).
    """
    diffs = [float(a) - float(b) for a, b in zip(x, y)]
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return 0.0, 1.0

    try:
        from scipy.stats import wilcoxon

        res = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except Exception:
        pass

    abs_vals = sorted((abs(d), 1 if d > 0 else -1) for d in nonzero)
    # Assign midranks for ties
    ranks: List[Tuple[float, int]] = []
    tie_correction = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_vals[j + 1][0] - abs_vals[i][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        t = j - i + 1
        if t > 1:
            tie_correction += t * (t * t - 1)
        for k in range(i, j + 1):
            ranks.append((avg_rank, abs_vals[k][1]))
        i = j + 1

    w_pos = sum(r for r, s in ranks if s > 0)
    w_neg = sum(r for r, s in ranks if s < 0)
    stat = min(w_pos, w_neg)

    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_correction) / 24.0
    if var_w <= 1e-12:
        return float(stat), 1.0
    z = (abs(stat - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    p_val = math.erfc(z / math.sqrt(2.0))
    return float(stat), float(min(1.0, max(0.0, p_val)))


def friedman_test(matrix: np.ndarray) -> Tuple[float, float]:
    """Friedman test across k methods (columns) on N paired instances (rows).

    Returns (chi2_statistic, p_value). Uses scipy.stats.friedmanchisquare if
    available; otherwise computes the chi-square approximation.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return 0.0, 1.0

    try:
        from scipy.stats import friedmanchisquare

        res = friedmanchisquare(*[arr[:, c] for c in range(arr.shape[1])])
        return float(res.statistic), float(res.pvalue)
    except Exception:
        pass

    n_rows, k = arr.shape
    rank_sums = np.zeros(k, dtype=np.float64)
    for row in arr:
        order = np.argsort(row)
        ranks = np.empty(k, dtype=np.float64)
        i = 0
        while i < k:
            j = i
            while j + 1 < k and abs(row[order[j + 1]] - row[order[i]]) <= 1e-12:
                j += 1
            avg_r = 0.5 * (i + 1 + j + 1)
            for idx in range(i, j + 1):
                ranks[order[idx]] = avg_r
            i = j + 1
        rank_sums += ranks

    stat = (12.0 / (n_rows * k * (k + 1))) * float(np.sum(rank_sums ** 2)) - 3.0 * n_rows * (k + 1)
    stat = max(0.0, stat)
    # Regularized upper incomplete gamma approximation for chi2 survival with df = k - 1
    df = k - 1
    p_val = _chi2_sf(stat, df)
    return float(stat), float(p_val)


def _chi2_sf(x: float, df: int) -> float:
    """Survival function P(Chi2_df >= x) via Wilson-Hilferty normal approximation."""
    if x <= 0.0:
        return 1.0
    if df == 1:
        return math.erfc(math.sqrt(x / 2.0))
    if df == 2:
        return math.exp(-x / 2.0)
    z = ((x / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
    return float(min(1.0, max(0.0, 0.5 * math.erfc(z / math.sqrt(2.0)))))
