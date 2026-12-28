"""Exact water-filling and legacy proportional split solvers for finite batch splitting."""

from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def exact_water_filling(
    avail_times: Dict[str, float],
    proc_times: Dict[str, float],
    machines: Sequence[str],
) -> Tuple[float, Dict[str, float]]:
    """Compute exact continuous split ratios minimizing makespan on a given machine subset.

    Solves:
        min_{w >= 0, sum w_k = 1} max_{k in S} (e_k + p_k * w_k)
    where e_k = avail_times[k] and p_k = proc_times[k].

    Complexity: O(|S| log |S|).
    """
    if not machines:
        raise ValueError("machines must be non-empty.")

    items = sorted(((float(avail_times[m]), float(proc_times[m]), m) for m in machines), key=lambda x: (x[0], x[1], x[2]))
    best_c = float("inf")
    active_items: List[Tuple[float, float, str]] = []

    inv_p_sum = 0.0
    e_over_p_sum = 0.0
    n = len(items)
    for idx, (e_k, p_k, m) in enumerate(items):
        inv_p_sum += 1.0 / p_k
        e_over_p_sum += e_k / p_k
        c_val = (1.0 + e_over_p_sum) / inv_p_sum
        if c_val >= e_k - 1e-12:
            if idx == n - 1 or c_val <= items[idx + 1][0] + 1e-12:
                best_c = c_val
                active_items = items[: idx + 1]
                break

    if not active_items:
        e_k, p_k, m = min(items, key=lambda x: (x[0] + x[1], x[2]))
        return e_k + p_k, {m: 1.0}

    ratios: Dict[str, float] = {}
    for e_k, p_k, m in active_items:
        w = max(0.0, (best_c - e_k) / p_k)
        if w > 1e-9:
            ratios[m] = w

    if not ratios:
        e_k, p_k, m = min(items, key=lambda x: (x[0] + x[1], x[2]))
        return e_k + p_k, {m: 1.0}

    total_w = sum(ratios.values())
    ratios = {m: w / total_w for m, w in ratios.items()}
    c_actual = max(avail_times[m] + proc_times[m] * w for m, w in ratios.items())
    return float(c_actual), ratios


def solve_limited_water_filling(
    avail_times: Dict[str, float],
    proc_times: Dict[str, float],
    candidate_machines: Sequence[str],
    max_split: int,
    eff_cap: Optional[float] = None,
    max_pool: int = 7,
) -> Tuple[float, Dict[str, float]]:
    """Find optimal subset S (1 <= |S| <= max_split) and water-filling ratios.

    If ``eff_cap`` is provided, multi-machine splits whose total machine work
    sum(p_k * w_k) exceeds ``eff_cap * min_p`` are pruned to avoid wasting
    capacity on significantly slower machines.
    """
    if not candidate_machines:
        raise ValueError("candidate_machines must be non-empty.")

    max_k = max(1, min(int(max_split), len(candidate_machines)))
    min_p = min(float(proc_times[m]) for m in candidate_machines)

    if len(candidate_machines) > max_pool:
        pool = sorted(candidate_machines, key=lambda m: (avail_times[m] + proc_times[m], proc_times[m], m))[:max_pool]
    else:
        pool = list(candidate_machines)

    best_c = float("inf")
    best_ratios: Optional[Dict[str, float]] = None

    for k in range(1, min(max_k, len(pool)) + 1):
        for comb in itertools.combinations(pool, k):
            c_val, ratios = exact_water_filling(avail_times, proc_times, comb)
            if eff_cap is not None and len(ratios) > 1:
                total_work = sum(proc_times[m] * w for m, w in ratios.items())
                if total_work > eff_cap * min_p + 1e-9:
                    continue
            if c_val < best_c - 1e-9:
                best_c = c_val
                best_ratios = ratios

    if best_ratios is None:
        m = min(candidate_machines, key=lambda m_id: (avail_times[m_id] + proc_times[m_id], m_id))
        return float(avail_times[m] + proc_times[m]), {m: 1.0}

    return float(best_c), best_ratios


def solve_frontier_work_water_filling(
    avail_times: Dict[str, float],
    proc_times: Dict[str, float],
    candidate_machines: Sequence[str],
    max_split: int,
    current_cmax: float,
    work_lambda: float = 0.0,
    frontier_aware: bool = False,
    alpha_c: float = 0.20,
    max_pool: int = 7,
) -> Tuple[float, Dict[str, float]]:
    """Frontier- and work-aware finite-cardinality water-filling solver.

    Selects subset S (1 <= |S| <= max_split) and exact water-filling ratios w*(S)
    minimizing:
      - if frontier_aware: max(current_cmax, C_j*(S)) + alpha_c * C_j*(S) + work_lambda * Work(S)
      - else:              C_j*(S) + work_lambda * Work(S)
    where Work(S) = sum_{k in S} p_{jk} * w_{jk}*(S).
    """
    if not candidate_machines:
        raise ValueError("candidate_machines must be non-empty.")

    max_k = max(1, min(int(max_split), len(candidate_machines)))
    if len(candidate_machines) > max_pool:
        pool = sorted(candidate_machines, key=lambda m: (avail_times[m] + proc_times[m], proc_times[m], m))[:max_pool]
    else:
        pool = list(candidate_machines)

    best_score = float("inf")
    best_c = float("inf")
    best_ratios: Optional[Dict[str, float]] = None

    for k in range(1, min(max_k, len(pool)) + 1):
        for comb in itertools.combinations(pool, k):
            c_val, ratios = exact_water_filling(avail_times, proc_times, comb)
            work = sum(proc_times[m] * w for m, w in ratios.items())
            if frontier_aware:
                score = max(float(current_cmax), c_val) + alpha_c * c_val + work_lambda * work
            else:
                score = c_val + work_lambda * work
            if score < best_score - 1e-9 or (abs(score - best_score) <= 1e-9 and c_val < best_c - 1e-9):
                best_score = score
                best_c = c_val
                best_ratios = ratios

    if best_ratios is None:
        m = min(candidate_machines, key=lambda m_id: (avail_times[m_id] + proc_times[m_id], m_id))
        return float(avail_times[m] + proc_times[m]), {m: 1.0}

    return float(best_c), best_ratios


def legacy_inv_p_split(
    avail_times: Dict[str, float],
    proc_times: Dict[str, float],
    candidate_machines: Sequence[str],
    max_split: int,
) -> Tuple[float, Dict[str, float]]:
    """Legacy / adapted static inverse-processing-time splitting rule.

    Selects up to ``max_split`` machines with lowest unsplit ECT and assigns
    ratios inversely proportional to full processing times (w_k ~ 1 / p_k).
    """
    if not candidate_machines:
        raise ValueError("candidate_machines must be non-empty.")

    max_k = max(1, min(int(max_split), len(candidate_machines)))
    ordered = sorted(candidate_machines, key=lambda m: (avail_times[m] + proc_times[m], m))
    selected = ordered[:max_k]
    inv_p = {m: 1.0 / float(proc_times[m]) for m in selected}
    denom = sum(inv_p.values())
    ratios = {m: v / denom for m, v in inv_p.items()}
    c_val = max(avail_times[m] + proc_times[m] * w for m, w in ratios.items())
    return float(c_val), ratios
