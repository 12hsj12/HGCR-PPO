"""Unified experiment runner for reconstructed Ch. 4 & 5 (Finite Batch Splitting PPO).

Usage:
  1. Fast local smoke test (a few seconds, laptop-safe):
     python scripts/run_finite_split_experiments.py --smoke

  2. Full publication experiment suite (run on lab workstation):
     python scripts/run_finite_split_experiments.py --sizes small medium large --seeds 0 1 2 --episodes 1200
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Sequence

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dynamic_rolling_scenarios import LEVELS, build_scenario
from instance_manager import ensure_fixed_dataset, load_fixed_instances
from src.finite_split.baselines import (
    DETERMINISTIC_BASELINES,
    friedman_test,
    run_deterministic_baseline,
    wilcoxon_signed_rank_test,
)
from src.finite_split.env import ACTION_NAMES
from src.finite_split.ppo_trainer import (
    EnvFlags,
    PPOConfig,
    evaluate_ddqn_model,
    evaluate_ppo_model,
    train_ddqn_selector,
    train_finite_split_ppo,
)


RESULTS_ROOT = ROOT_DIR / "data" / "results" / "finite_split"
CKPT_ROOT = ROOT_DIR / "checkpoints" / "finite_split"


def _write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_eval_grid(size: str, split: str, max_base: int | None = None, base_seed: int = 202601) -> List[dict]:
    """Build balanced dynamic scenario grid: base_instances x 3 arrival intensities."""
    ensure_fixed_dataset([size], [split])
    base_instances = load_fixed_instances(size, split)
    if max_base is not None:
        base_instances = base_instances[:max_base]

    scenarios: List[dict] = []
    idx = 0
    for arr_lvl in LEVELS:
        for base in base_instances:
            sc_seed = base_seed + idx
            sc = build_scenario(
                base,
                scenario_index=idx,
                seed=sc_seed,
                arrival_intensity=arr_lvl,
                carryover_ratio="medium",
                machine_initial_load="low",
            )
            scenarios.append(sc)
            idx += 1
    return scenarios


def _compute_arpd_and_ranks(raw_rows: List[Dict], method_order: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Compute ARPD (%) and average midrank across paired (size, scenario_id) keys."""
    grouped: Dict[tuple, Dict[str, float]] = {}
    for row in raw_rows:
        key = (row["size"], row["scenario_id"])
        grouped.setdefault(key, {})[row["method"]] = float(row["cmax"])

    arpd_acc: Dict[str, List[float]] = {m: [] for m in method_order}
    rank_acc: Dict[str, List[float]] = {m: [] for m in method_order}

    for _, m_vals in grouped.items():
        if not all(m in m_vals for m in method_order):
            continue
        vals = [m_vals[m] for m in method_order]
        best = min(vals)
        order = np.argsort(vals)
        ranks = np.empty(len(method_order), dtype=np.float64)
        i = 0
        while i < len(method_order):
            j = i
            while j + 1 < len(method_order) and abs(vals[order[j + 1]] - vals[order[i]]) <= 1e-9:
                j += 1
            avg_r = 0.5 * (i + 1 + j + 1)
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1

        for idx, m in enumerate(method_order):
            arpd_acc[m].append(100.0 * (m_vals[m] - best) / max(1e-9, best))
            rank_acc[m].append(float(ranks[idx]))

    return {
        m: {
            "arpd_pct": float(mean(arpd_acc[m])) if arpd_acc[m] else 0.0,
            "avg_rank": float(mean(rank_acc[m])) if rank_acc[m] else 0.0,
        }
        for m in method_order
    }


def run_suite(args: argparse.Namespace) -> None:
    sizes = list(args.sizes)
    seeds = list(args.seeds)
    device = torch.device("cpu")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.smoke:
        sizes = ["small"]
        seeds = [0]
        episodes = 16
        ddqn_episodes = 16
        eval_every = 8
        min_episodes = 16
        max_val_base = 4
        max_test_base = 5
        run_tag = args.run_tag or f"smoke_{stamp}"
    else:
        episodes = int(args.episodes)
        ddqn_episodes = int(args.ddqn_episodes)
        eval_every = int(args.eval_every)
        min_episodes = min(episodes, max(600, eval_every * 6))
        max_val_base = None
        max_test_base = None
        run_tag = args.run_tag or f"{'_'.join(sizes)}_{stamp}"

    out_root = RESULTS_ROOT / "runs" / run_tag
    ckpt_root = CKPT_ROOT / "runs" / run_tag
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    print(f"Run tag: {run_tag}\nOutput dir: {out_root}\nCheckpoint dir: {ckpt_root}", flush=True)

    e1_raw_rows: List[Dict] = []
    e2_curve_rows: List[Dict] = []
    e2_gen_rows: List[Dict] = []
    e3_ablation_rows: List[Dict] = []
    e4_cap_rows: List[Dict] = []
    e4_action_rows: List[Dict] = []

    trained_models: Dict[tuple, torch.nn.Module] = {}
    test_grids: Dict[str, List[dict]] = {}

    for size in sizes:
        ensure_fixed_dataset([size], ["train", "val", "test"])
        train_base = load_fixed_instances(size, "train")
        val_scenarios = _build_eval_grid(size, "val", max_base=max_val_base, base_seed=300000)
        test_scenarios = _build_eval_grid(size, "test", max_base=max_test_base, base_seed=600000)
        test_grids[size] = test_scenarios

        print(f"\n[Size={size}] train_base={len(train_base)}, val_scenarios={len(val_scenarios)}, test_scenarios={len(test_scenarios)}")

        # 1. Deterministic baselines (Tier 1, Tier 2 InvP, Tier 3 WF heuristics)
        if "E1" in args.experiments:
            for b_name in DETERMINISTIC_BASELINES:
                for sc in test_scenarios:
                    res = run_deterministic_baseline(
                        sc["instance"],
                        b_name,
                        machine_initial_available=sc["machine_initial_available_time"],
                    )
                    e1_raw_rows.append(
                        {
                            "size": size,
                            "scenario_id": sc["scenario_id"],
                            "arrival_intensity": sc["arrival_intensity"],
                            "method": b_name,
                            "cmax": res["cmax"],
                            "runtime_ms": res["runtime_ms"],
                            "step_ms": res["step_ms"],
                            "is_valid": int(res["is_valid"]),
                            "split_task_ratio": res["split_task_ratio"],
                            "avg_split_count": res["avg_split_count"],
                        }
                    )

        # 2. Train Ours (FiniteSplit-PPO), BatchOnly-PPO, and DQN-Selector across seeds
        ours_flags = EnvFlags()
        batch_only_flags = EnvFlags(allow_split_control=False)

        ours_seed_cmax: List[List[float]] = []
        ours_seed_rt: List[float] = []
        ours_seed_step_ms: List[float] = []
        ours_seed_valid: List[float] = []
        ours_seed_split_ratio: List[float] = []
        ours_seed_avg_split: List[float] = []

        batch_only_seed_cmax: List[List[float]] = []
        batch_only_seed_rt: List[float] = []
        batch_only_seed_step_ms: List[float] = []
        batch_only_seed_valid: List[float] = []

        ddqn_seed_cmax: List[List[float]] = []
        ddqn_seed_rt: List[float] = []
        ddqn_seed_step_ms: List[float] = []
        ddqn_seed_valid: List[float] = []

        for seed in seeds:
            cfg = PPOConfig(
                episodes=episodes,
                eval_every=eval_every,
                min_episodes=min_episodes,
                seed=seed,
                hidden_dim=args.hidden_dim,
                log_prefix=f"{size} FiniteSplit-PPO",
            )
            model_ours, hist_ours = train_finite_split_ppo(
                train_base,
                val_scenarios,
                ours_flags,
                cfg,
                checkpoint_path=ckpt_root / f"ours_ppo_{size}_seed{seed}.pt",
            )
            trained_models[(size, seed)] = model_ours

            for h in hist_ours:
                e2_curve_rows.append({"size": size, "seed": seed, "method": "FiniteSplit-PPO", **h})

            eval_ours = evaluate_ppo_model(model_ours, test_scenarios, ours_flags, device)
            ours_seed_cmax.append(eval_ours["cmax_list"])
            ours_seed_rt.append(eval_ours["runtime_ms_mean"])
            ours_seed_step_ms.append(eval_ours["step_ms_mean"])
            ours_seed_valid.append(eval_ours["valid_rate"])
            ours_seed_split_ratio.append(eval_ours["split_task_ratio_mean"])
            ours_seed_avg_split.append(eval_ours["avg_split_count_mean"])
            print(f"  -> [TEST {size} | FiniteSplit-PPO | seed={seed}] Cmax={eval_ours['cmax_mean']:.2f}", flush=True)

            # E4 action interpretability rows
            if "E4" in args.experiments:
                for regime, counts in eval_ours["congestion_actions"].items():
                    total_r = max(1, sum(counts.values()))
                    for a_name in ACTION_NAMES:
                        e4_action_rows.append(
                            {
                                "size": size,
                                "seed": seed,
                                "regime": regime,
                                "action_name": a_name,
                                "count": counts[a_name],
                                "ratio": counts[a_name] / float(total_r),
                            }
                        )

            if "E1" in args.experiments:
                # BatchOnly-PPO (Tier 2: adapted from prior batch-only PPO)
                cfg_bo = PPOConfig(
                    episodes=episodes,
                    eval_every=eval_every,
                    min_episodes=min_episodes,
                    seed=seed,
                    hidden_dim=args.hidden_dim,
                    log_prefix=f"{size} BatchOnly-PPO",
                )
                model_bo, _ = train_finite_split_ppo(
                    train_base,
                    val_scenarios,
                    batch_only_flags,
                    cfg_bo,
                    checkpoint_path=ckpt_root / f"batchonly_ppo_{size}_seed{seed}.pt",
                )
                eval_bo = evaluate_ppo_model(model_bo, test_scenarios, batch_only_flags, device)
                batch_only_seed_cmax.append(eval_bo["cmax_list"])
                batch_only_seed_rt.append(eval_bo["runtime_ms_mean"])
                batch_only_seed_step_ms.append(eval_bo["step_ms_mean"])
                batch_only_seed_valid.append(eval_bo["valid_rate"])
                print(f"  -> [TEST {size} | BatchOnly-PPO | seed={seed}] Cmax={eval_bo['cmax_mean']:.2f}", flush=True)

                # DQN-Selector (Tier 2: adapted DDQN baseline)
                q_net, _ = train_ddqn_selector(
                    train_base,
                    val_scenarios,
                    ours_flags,
                    episodes=ddqn_episodes,
                    hidden_dim=args.hidden_dim,
                    eval_every=eval_every,
                    min_episodes=min(ddqn_episodes, 400),
                    seed=seed,
                    checkpoint_path=ckpt_root / f"ddqn_{size}_seed{seed}.pt",
                    log_prefix=f"{size} DQN-Selector",
                )
                eval_dqn = evaluate_ddqn_model(q_net, test_scenarios, ours_flags, device)
                ddqn_seed_cmax.append(eval_dqn["cmax_list"])
                ddqn_seed_rt.append(eval_dqn["runtime_ms_mean"])
                ddqn_seed_step_ms.append(eval_dqn["step_ms_mean"])
                ddqn_seed_valid.append(eval_dqn["valid_rate"])
                print(f"  -> [TEST {size} | DQN-Selector | seed={seed}] Cmax={eval_dqn['cmax_mean']:.2f}", flush=True)

        if "E1" in args.experiments:
            for idx, sc in enumerate(test_scenarios):
                e1_raw_rows.append(
                    {
                        "size": size,
                        "scenario_id": sc["scenario_id"],
                        "arrival_intensity": sc["arrival_intensity"],
                        "method": "FiniteSplit-PPO",
                        "cmax": float(mean(vals[idx] for vals in ours_seed_cmax)),
                        "runtime_ms": float(mean(ours_seed_rt)),
                        "step_ms": float(mean(ours_seed_step_ms)),
                        "is_valid": int(all(v >= 1.0 - 1e-9 for v in ours_seed_valid)),
                        "split_task_ratio": float(mean(ours_seed_split_ratio)),
                        "avg_split_count": float(mean(ours_seed_avg_split)),
                    }
                )
                e1_raw_rows.append(
                    {
                        "size": size,
                        "scenario_id": sc["scenario_id"],
                        "arrival_intensity": sc["arrival_intensity"],
                        "method": "BatchOnly-PPO",
                        "cmax": float(mean(vals[idx] for vals in batch_only_seed_cmax)),
                        "runtime_ms": float(mean(batch_only_seed_rt)),
                        "step_ms": float(mean(batch_only_seed_step_ms)),
                        "is_valid": int(all(v >= 1.0 - 1e-9 for v in batch_only_seed_valid)),
                        "split_task_ratio": 0.0,
                        "avg_split_count": 0.0,
                    }
                )
                e1_raw_rows.append(
                    {
                        "size": size,
                        "scenario_id": sc["scenario_id"],
                        "arrival_intensity": sc["arrival_intensity"],
                        "method": "DQN-Selector",
                        "cmax": float(mean(vals[idx] for vals in ddqn_seed_cmax)),
                        "runtime_ms": float(mean(ddqn_seed_rt)),
                        "step_ms": float(mean(ddqn_seed_step_ms)),
                        "is_valid": int(all(v >= 1.0 - 1e-9 for v in ddqn_seed_valid)),
                        "split_task_ratio": 0.0,
                        "avg_split_count": 0.0,
                    }
                )

        # 3. E3 Ablation Study (reuses E1 Full & w/o Split-Control to avoid redundant training)
        if "E3" in args.experiments and size == sizes[0]:
            print(f"\n[E3 Ablation on {size}]", flush=True)
            reused_map = {
                "Full (FiniteSplit-PPO)": [float(mean(vals)) for vals in ours_seed_cmax] if ours_seed_cmax else None,
                "w/o Split-Control": [float(mean(vals)) for vals in batch_only_seed_cmax] if batch_only_seed_cmax else None,
            }
            ablation_specs = [
                ("Full (FiniteSplit-PPO)", EnvFlags(), True),
                ("w/o Water-Filling (InvP)", EnvFlags(use_water_filling=False), True),
                ("w/o Split-Control", EnvFlags(allow_split_control=False), True),
                ("w/o Rollout-Baseline", EnvFlags(), False),
                ("w/o Scale-Invariant State", EnvFlags(use_scale_invariant_state=False), True),
            ]
            for ab_name, ab_flags, ab_use_baseline in ablation_specs:
                if reused_map.get(ab_name) is not None:
                    ab_seed_means = reused_map[ab_name]
                    print(f"  [E3 {ab_name}] reused from E1 -> Cmax={mean(ab_seed_means):.2f}", flush=True)
                else:
                    ab_seed_means = []
                    for seed in seeds:
                        cfg_ab = PPOConfig(
                            episodes=episodes,
                            eval_every=eval_every,
                            min_episodes=min_episodes,
                            seed=seed,
                            hidden_dim=args.hidden_dim,
                            use_rollout_baseline=ab_use_baseline,
                            log_prefix=f"E3 {ab_name}",
                        )
                        m_ab, _ = train_finite_split_ppo(train_base, val_scenarios, ab_flags, cfg_ab)
                        ev_ab = evaluate_ppo_model(m_ab, test_scenarios, ab_flags, device)
                        ab_seed_means.append(ev_ab["cmax_mean"])
                e3_ablation_rows.append(
                    {
                        "size": size,
                        "variant": ab_name,
                        "cmax_mean": float(mean(ab_seed_means)),
                        "cmax_seed_std": float(stdev(ab_seed_means)) if len(ab_seed_means) > 1 else 0.0,
                        "num_seeds": len(seeds),
                    }
                )

        # 4. E4 Finite Split Cap Sensitivity (m_cap = 1, 2, 3, 4, None)
        if "E4" in args.experiments:
            for cap_label, cap_val in [("1_NoSplit", 1), ("2", 2), ("3", 3), ("4", 4), ("Unlimited", None)]:
                for arr_lvl in LEVELS:
                    sub_sc = [sc for sc in test_scenarios if sc["arrival_intensity"] == arr_lvl]
                    # Evaluate FiniteSplit-PPO (seed 0) and LPT_WF_max under this split cap
                    cap_flags = EnvFlags(global_split_cap=cap_val)
                    ev_ppo_cap = evaluate_ppo_model(trained_models[(size, seeds[0])], sub_sc, cap_flags, device)
                    lpt_vals = [
                        run_deterministic_baseline(
                            sc["instance"],
                            "LPT_WF_max",
                            machine_initial_available=sc["machine_initial_available_time"],
                            global_split_cap=cap_val,
                        )["cmax"]
                        for sc in sub_sc
                    ]
                    e4_cap_rows.append(
                        {
                            "size": size,
                            "arrival_intensity": arr_lvl,
                            "split_cap": cap_label,
                            "ppo_cmax_mean": ev_ppo_cap["cmax_mean"],
                            "lpt_wf_cmax_mean": float(mean(lpt_vals)),
                            "ppo_avg_split_count": ev_ppo_cap["avg_split_count_mean"],
                        }
                    )

    # 5. E2 Zero-shot cross-scale generalization (if multiple sizes trained)
    if "E2" in args.experiments and len(sizes) >= 2:
        src_size = "medium" if "medium" in sizes else sizes[0]
        src_model = trained_models[(src_size, seeds[0])]
        for tgt_size in sizes:
            ev_zs = evaluate_ppo_model(src_model, test_grids[tgt_size], EnvFlags(), device)
            e2_gen_rows.append(
                {
                    "train_size": src_size,
                    "test_size": tgt_size,
                    "zero_shot_cmax_mean": ev_zs["cmax_mean"],
                    "valid_rate": ev_zs["valid_rate"],
                    "step_ms_mean": ev_zs["step_ms_mean"],
                }
            )

    # Summarize E1 with ARPD, Avg Rank, Wilcoxon p-value vs FiniteSplit-PPO, and Friedman test
    e1_summary_rows: List[Dict] = []
    e1_friedman_rows: List[Dict] = []
    if e1_raw_rows:
        method_order = [*DETERMINISTIC_BASELINES.keys(), "DQN-Selector", "BatchOnly-PPO", "FiniteSplit-PPO"]
        for scope in [*sizes, "ALL"]:
            sub = e1_raw_rows if scope == "ALL" else [r for r in e1_raw_rows if r["size"] == scope]
            arpd_rank = _compute_arpd_and_ranks(sub, method_order)
            ours_by_key = {(r["size"], r["scenario_id"]): r["cmax"] for r in sub if r["method"] == "FiniteSplit-PPO"}

            # Build matrix for Friedman test
            keys = sorted(ours_by_key.keys())
            mat = np.zeros((len(keys), len(method_order)), dtype=np.float64)
            for col_i, m in enumerate(method_order):
                m_map = {(r["size"], r["scenario_id"]): r["cmax"] for r in sub if r["method"] == m}
                for row_i, k in enumerate(keys):
                    mat[row_i, col_i] = m_map[k]
            f_stat, f_p = friedman_test(mat)
            e1_friedman_rows.append({"scope": scope, "num_scenarios": len(keys), "friedman_chi2": f_stat, "p_value": f_p})

            for m in method_order:
                m_rows = [r for r in sub if r["method"] == m]
                c_vals = [r["cmax"] for r in m_rows]
                if m == "FiniteSplit-PPO":
                    w_stat, w_p = 0.0, 1.0
                else:
                    m_map = {(r["size"], r["scenario_id"]): r["cmax"] for r in m_rows}
                    x_ours = [ours_by_key[k] for k in keys]
                    y_other = [m_map[k] for k in keys]
                    w_stat, w_p = wilcoxon_signed_rank_test(x_ours, y_other)

                e1_summary_rows.append(
                    {
                        "scope": scope,
                        "method": m,
                        "cmax_mean": float(mean(c_vals)),
                        "cmax_std": float(stdev(c_vals)) if len(c_vals) > 1 else 0.0,
                        "arpd_pct": arpd_rank[m]["arpd_pct"],
                        "avg_rank": arpd_rank[m]["avg_rank"],
                        "runtime_ms_mean": float(mean(r["runtime_ms"] for r in m_rows)),
                        "step_ms_mean": float(mean(r["step_ms"] for r in m_rows)),
                        "valid_rate": float(mean(r["is_valid"] for r in m_rows)),
                        "wilcoxon_stat_vs_ours": w_stat,
                        "wilcoxon_p_vs_ours": w_p,
                        "num_scenarios": len(c_vals),
                    }
                )

    _write_csv(out_root / "raw" / "e1_main_comparison_raw.csv", e1_raw_rows)
    _write_csv(out_root / "tables" / "e1_main_comparison_summary.csv", e1_summary_rows)
    _write_csv(out_root / "tables" / "e1_friedman_tests.csv", e1_friedman_rows)
    _write_csv(out_root / "raw" / "e2_learning_curves.csv", e2_curve_rows)
    _write_csv(out_root / "tables" / "e2_zero_shot_generalization.csv", e2_gen_rows)
    _write_csv(out_root / "tables" / "e3_ablation_summary.csv", e3_ablation_rows)
    _write_csv(out_root / "tables" / "e4_split_cap_sensitivity.csv", e4_cap_rows)
    _write_csv(out_root / "tables" / "e4_action_interpretability.csv", e4_action_rows)

    manifest = {
        "args": vars(args),
        "output_dir": str(out_root),
        "checkpoint_dir": str(ckpt_root),
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone! Results saved under: {out_root}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reconstructed Finite-Split PPO experiments (Ch. 4 & 5).")
    parser.add_argument("--sizes", nargs="+", choices=["small", "medium", "large"], default=["small", "medium", "large"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=1800)
    parser.add_argument("--ddqn_episodes", type=int, default=800)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--experiments", nargs="+", choices=["E1", "E2", "E3", "E4"], default=["E1", "E2", "E3", "E4"])
    parser.add_argument("--run-tag", type=str, default="", help="Optional isolated subfolder name under runs/.")
    parser.add_argument("--smoke", action="store_true", help="Fast local smoke test (no heavy training).")
    return parser.parse_args()


if __name__ == "__main__":
    run_suite(parse_args())
