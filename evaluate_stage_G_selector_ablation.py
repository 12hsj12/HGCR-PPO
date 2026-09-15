"""Evaluate the Stage G selector-mechanism ablation without retraining.

The three compared methods share the same four-rule library and test cases.
Only the rule selector changes: state-aware HGCR-PPO, a stateless selector
matched to each checkpoint's training action frequencies, or a uniform
stateless selector.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import random
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from types import SimpleNamespace
from typing import Iterable, Sequence

from schedule_validator import validate_schedule
from src.baselines.heuristics import choose_split_num
from src.evaluation.metrics import compute_metrics


RUNS_DIR = Path("data/results/stage_G/ablation/runs")
OUTPUT_DIR = Path("data/results/stage_G/selector_ablation")
EXPECTED_SEEDS = (0, 1, 2)
LEVELS = ("low", "medium", "high")
METHODS = ("HGCR-PPO", "Frequency-Matched Selector", "Uniform Selector")
RULE_LABELS = ("Arrival-order rule", "GreedyECT", "Lookahead", "MLP-Ranker")
DETAIL_FIELDS = (
    "source_run_id",
    "seed",
    "case_id",
    "instance_id",
    "base_instance_id",
    "instance_fingerprint",
    "size",
    "arrival_intensity",
    "carryover_ratio",
    "method",
    "selector_seed",
    "Cmax",
    "machine_utilization",
    "average_waiting_time",
    "load_balance_std",
    "valid_schedule",
    "runtime_seconds",
    "action_ratio_path",
    "target_arrival_order_ratio",
    "target_greedyect_ratio",
    "target_lookahead_ratio",
    "target_mlp_ranker_ratio",
    "selected_arrival_order_count",
    "selected_greedyect_count",
    "selected_lookahead_count",
    "selected_mlp_ranker_count",
)
SUMMARY_FIELDS = (
    "seed",
    "size",
    "arrival_intensity",
    "carryover_ratio",
    "method",
    "instance_count",
    "Cmax_mean",
    "Cmax_std",
    "machine_utilization_mean",
    "average_waiting_time_mean",
    "load_balance_std_mean",
    "valid_schedule_rate",
    "runtime_seconds_mean",
    "target_arrival_order_ratio",
    "target_greedyect_ratio",
    "target_lookahead_ratio",
    "target_mlp_ranker_ratio",
)


def manifest_value(manifest: dict, name: str, default=None):
    """Read a value from either the normalized manifest or its CLI snapshot."""
    if name in manifest:
        return manifest[name]
    return (manifest.get("args") or {}).get(name, default)


def first_file(run_dir: Path, patterns: Sequence[str]) -> Path | None:
    for pattern in patterns:
        matches = sorted(run_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def load_manifest(run_dir: Path) -> dict | None:
    path = first_file(run_dir, ("manifest.json", "manifest__*.json", "manifest*.json"))
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def formal_run_rejection_reasons(manifest: dict, args) -> list[str]:
    reasons: list[str] = []
    expected = {
        "stage": "G",
        "experiment_family": "hgcr_dynamic_ppo",
        "scenario_type": "dynamic_rolling",
        "size": args.size,
        "ablation_family": "action_library",
        "ablation_name": "full",
        "top_k": args.expected_top_k,
        "episodes": args.expected_episodes,
        "reward_mode": "util_plus_cmax",
        "reward_beta": args.expected_reward_beta,
    }
    for field, value in expected.items():
        actual = manifest_value(manifest, field)
        if field in {"reward_beta"}:
            try:
                matches = float(actual) == float(value)
            except (TypeError, ValueError):
                matches = False
        elif field in {"top_k", "episodes"}:
            try:
                matches = int(actual) == int(value)
            except (TypeError, ValueError):
                matches = False
        else:
            matches = actual == value
        if not matches:
            reasons.append(f"{field}_mismatch")
    episodes = int(manifest_value(manifest, "episodes", 0) or 0)
    completed = int(manifest.get("completed_episodes", 0) or 0)
    if completed < episodes:
        reasons.append("incomplete_training")
    if manifest.get("failed") is True:
        reasons.append("failed_run")
    if manifest.get("early_stopped") is True:
        reasons.append("early_stopped")
    if not bool(manifest_value(manifest, "disable_early_stop", False)):
        reasons.append("early_stop_not_disabled")
    if list(manifest.get("disabled_actions") or []):
        reasons.append("disabled_actions_present")
    if manifest.get("ranker_loaded") is not True:
        reasons.append("ranker_not_loaded")
    return reasons


def select_formal_full_runs(runs_dir: Path, args) -> list[tuple[Path, dict, Path, Path]]:
    if not runs_dir.exists():
        raise FileNotFoundError(f"Stage G run directory does not exist: {runs_dir}")
    by_seed: dict[int, list[tuple[Path, dict, Path, Path]]] = defaultdict(list)
    for run_dir in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        manifest = load_manifest(run_dir)
        if manifest is None or formal_run_rejection_reasons(manifest, args):
            continue
        try:
            seed = int(manifest_value(manifest, "seed"))
        except (TypeError, ValueError):
            continue
        if seed not in args.seeds:
            continue
        checkpoint = first_file(run_dir, ("hgcr_dynamic_ppo.pt", "hgcr_dynamic_ppo__*.pt"))
        ratio_path = first_file(run_dir, ("action_ratio.csv", "action_ratio__*.csv"))
        if checkpoint is None or ratio_path is None:
            continue
        by_seed[seed].append((run_dir, manifest, checkpoint, ratio_path))

    errors = []
    for seed in args.seeds:
        count = len(by_seed.get(seed, []))
        if count != 1:
            errors.append(f"seed {seed}: expected exactly one complete full run, found {count}")
    if errors:
        raise ValueError("Formal full-run selection failed:\n- " + "\n- ".join(errors))
    return [by_seed[seed][0] for seed in args.seeds]


def read_action_ratios(path: Path) -> tuple[float, float, float, float]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    found: dict[str, float] = {}
    for row in rows:
        label = str(row.get("rule_name", "")).strip()
        if label not in RULE_LABELS:
            raise ValueError(f"Unexpected rule label in {path}: {label!r}")
        if label in found:
            raise ValueError(f"Duplicate rule label in {path}: {label}")
        try:
            ratio = float(row["selection_ratio"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Invalid selection_ratio for {label} in {path}") from None
        if ratio < 0.0:
            raise ValueError(f"Negative selection_ratio for {label} in {path}")
        found[label] = ratio
    missing = [label for label in RULE_LABELS if label not in found]
    if missing:
        raise ValueError(f"Missing rule ratios in {path}: {missing}")
    total = sum(found.values())
    if total <= 0.0:
        raise ValueError(f"Action ratios sum to zero in {path}")
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Action ratios must sum to 1 in {path}; got {total:.12g}")
    return tuple(found[label] / total for label in RULE_LABELS)  # type: ignore[return-value]


def stable_selector_seed(base_seed: int, run_seed: int, case_id: str, method: str) -> int:
    payload = f"{base_seed}|{run_seed}|{case_id}|{method}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def scenario_fingerprint(scenario: dict) -> str:
    payload = (
        scenario["instance"],
        scenario["machine_initial_available_time"],
        scenario["new_arrival_batch"],
        scenario["carryover_batch"],
    )
    return hashlib.sha256(pickle.dumps(payload, protocol=4)).hexdigest()


def case_id_for(seed: int, scenario: dict) -> str:
    return (
        f"{scenario['size']}-{scenario['arrival_intensity']}-{scenario['carryover_ratio']}"
        f"-seed{seed}-{scenario['scenario_id']}"
    )


def load_policy(checkpoint_path: Path, device: str):
    import torch
    from run_hgcr_dynamic_ppo import RULE_NAMES, RuleActorCritic

    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_rules = checkpoint.get("rule_names")
    if checkpoint_rules is not None and list(checkpoint_rules) != list(RULE_NAMES):
        raise ValueError(f"Checkpoint action order does not match the four-rule library: {checkpoint_path}")
    model = RuleActorCritic(int(checkpoint["state_dim"]), len(RULE_LABELS)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def load_required_ranker(manifest: dict, device: str):
    from run_hgcr_dynamic_ppo import load_ranker_or_none

    ranker_path = str(manifest_value(manifest, "ranker_ckpt", ""))
    ranker = load_ranker_or_none(ranker_path, device)
    if ranker is None:
        raise FileNotFoundError(f"The full rule library requires its recorded MLP-Ranker checkpoint: {ranker_path}")
    return ranker


def rollout_selector(
    scenario: dict,
    method: str,
    model,
    ranker_model,
    device: str,
    top_k: int,
    ratios: Sequence[float],
    selector_seed: int | None,
):
    import torch
    from run_hgcr_dynamic_ppo import rule_choices, state_features

    from run_hgcr_dynamic_ppo import reset_env_for_scenario

    env = reset_env_for_scenario(scenario)
    counts: Counter[int] = Counter()
    rng = random.Random(selector_seed) if selector_seed is not None else None
    start = time.perf_counter()
    while not env.is_done():
        choices = rule_choices(env, ranker_model=ranker_model, device=device, top_k=top_k)
        if method == "HGCR-PPO":
            state = state_features(env, choices, ranker_model is not None)
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                distribution, _ = model.dist_value(state_tensor)
                action = int(torch.argmax(distribution.probs, dim=-1).item())
        else:
            if rng is None:
                raise ValueError("A stateless selector requires a deterministic selector seed.")
            action = rng.choices(range(len(RULE_LABELS)), weights=ratios, k=1)[0]
        counts[action] += 1
        job_id = choices[action]
        env.step((job_id, choose_split_num(env, job_id)))
    return env, counts, time.perf_counter() - start


def ratio_columns(ratios: Sequence[float]) -> dict:
    return {
        "target_arrival_order_ratio": ratios[0],
        "target_greedyect_ratio": ratios[1],
        "target_lookahead_ratio": ratios[2],
        "target_mlp_ranker_ratio": ratios[3],
    }


def count_columns(counts: Counter[int]) -> dict:
    return {
        "selected_arrival_order_count": counts[0],
        "selected_greedyect_count": counts[1],
        "selected_lookahead_count": counts[2],
        "selected_mlp_ranker_count": counts[3],
    }


def make_detail_row(
    manifest: dict,
    scenario: dict,
    fingerprint: str,
    method: str,
    selector_seed: int | None,
    env,
    counts: Counter[int],
    runtime: float,
    ratios: Sequence[float] | None,
    ratio_path: Path,
) -> dict:
    metrics = compute_metrics(env)
    valid = validate_schedule(env, scenario["instance"])["is_valid_schedule"]
    target = ("", "", "", "") if ratios is None else ratios
    return {
        "source_run_id": manifest["run_id"],
        "seed": int(manifest_value(manifest, "seed")),
        "case_id": case_id_for(int(manifest_value(manifest, "seed")), scenario),
        "instance_id": scenario["scenario_id"],
        "base_instance_id": scenario["base_instance_id"],
        "instance_fingerprint": fingerprint,
        "size": scenario["size"],
        "arrival_intensity": scenario["arrival_intensity"],
        "carryover_ratio": scenario["carryover_ratio"],
        "method": method,
        "selector_seed": "" if selector_seed is None else selector_seed,
        "Cmax": metrics["Cmax_roll"],
        "machine_utilization": metrics["machine_utilization"],
        "average_waiting_time": metrics["average_waiting_time"],
        "load_balance_std": metrics["load_balance_std"],
        "valid_schedule": valid,
        "runtime_seconds": runtime,
        "action_ratio_path": str(ratio_path.as_posix()) if method == "Frequency-Matched Selector" else "",
        **ratio_columns(target),
        **count_columns(counts),
    }


def validate_paired_cases(rows: Sequence[dict]) -> None:
    groups: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(int(row["seed"]), str(row["case_id"]))].append(row)
    errors = []
    for key, case_rows in groups.items():
        methods = {row["method"] for row in case_rows}
        fingerprints = {row["instance_fingerprint"] for row in case_rows}
        if methods != set(METHODS) or len(case_rows) != len(METHODS):
            errors.append(f"{key}: methods={sorted(methods)} rows={len(case_rows)}")
        if len(fingerprints) != 1:
            errors.append(f"{key}: methods did not share one instance fingerprint")
    if errors:
        raise AssertionError("Paired-case validation failed:\n- " + "\n- ".join(errors))


def summarize(rows: Sequence[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            int(row["seed"]),
            row["size"],
            row["arrival_intensity"],
            row["carryover_ratio"],
            row["method"],
        )
        groups[key].append(row)
    output = []
    for key, values in sorted(groups.items()):
        cmax = [float(row["Cmax"]) for row in values]
        first = values[0]
        output.append(
            {
                "seed": key[0],
                "size": key[1],
                "arrival_intensity": key[2],
                "carryover_ratio": key[3],
                "method": key[4],
                "instance_count": len(values),
                "Cmax_mean": mean(cmax),
                "Cmax_std": pstdev(cmax) if len(cmax) > 1 else 0.0,
                "machine_utilization_mean": mean(float(row["machine_utilization"]) for row in values),
                "average_waiting_time_mean": mean(float(row["average_waiting_time"]) for row in values),
                "load_balance_std_mean": mean(float(row["load_balance_std"]) for row in values),
                "valid_schedule_rate": mean(1.0 if row["valid_schedule"] else 0.0 for row in values),
                "runtime_seconds_mean": mean(float(row["runtime_seconds"]) for row in values),
                **{field: first[field] for field in ratio_columns((0.0, 0.0, 0.0, 0.0))},
            }
        )
    return output


def write_csv(path: Path, rows: Iterable[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve_device(requested: str) -> str:
    import torch

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return requested


def evaluate(args) -> tuple[Path, Path]:
    from dynamic_rolling_scenarios import generate_dynamic_scenarios

    selected = select_formal_full_runs(Path(args.runs_dir), args)
    ratios_by_seed = {
        int(manifest_value(manifest, "seed")): read_action_ratios(ratio_path)
        for _, manifest, _, ratio_path in selected
    }
    print(f"Selected {len(selected)} complete action-library full runs: seeds {list(args.seeds)}")
    for _, manifest, _, ratio_path in selected:
        seed = int(manifest_value(manifest, "seed"))
        rendered = ", ".join(f"{label}={value:.6f}" for label, value in zip(RULE_LABELS, ratios_by_seed[seed]))
        print(f"seed {seed} ratios from {ratio_path}: {rendered}")
    if args.dry_run:
        print("Dry run passed: formal runs and per-seed action ratios are complete; no evaluation files were written.")
        return Path(args.output_dir) / "stage_G_selector_ablation_detail.csv", Path(args.output_dir) / "stage_G_selector_ablation_summary.csv"

    device = resolve_device(args.device)
    detail_rows: list[dict] = []
    source_runs = []
    for _, manifest, checkpoint_path, ratio_path in selected:
        seed = int(manifest_value(manifest, "seed"))
        model = load_policy(checkpoint_path, device)
        ranker_model = load_required_ranker(manifest, device)
        count = min(int(manifest_value(manifest, "eval_scenarios", 50)), args.max_instances or 10**9)
        arrival = args.override_arrival_intensity or str(manifest_value(manifest, "arrival_intensity"))
        carryover = args.override_carryover_ratio or str(manifest_value(manifest, "carryover_ratio"))
        scenarios = generate_dynamic_scenarios(
            args.size,
            "test",
            count,
            seed + 999,
            arrival,
            carryover,
            processing_time_noise=float(manifest_value(manifest, "processing_time_noise", 0.0)),
            machine_initial_load=str(manifest_value(manifest, "machine_initial_load", "low")),
        )
        source_runs.append({"run_id": manifest["run_id"], "seed": seed, "action_ratio_path": str(ratio_path.as_posix())})
        frequency_ratios = ratios_by_seed[seed]
        for scenario in scenarios:
            fingerprint = scenario_fingerprint(scenario)
            cid = case_id_for(seed, scenario)
            for method in METHODS:
                if method == "HGCR-PPO":
                    target_ratios = None
                    method_seed = None
                    rollout_ratios = (0.25, 0.25, 0.25, 0.25)
                elif method == "Frequency-Matched Selector":
                    target_ratios = frequency_ratios
                    method_seed = stable_selector_seed(args.selector_seed, seed, cid, method)
                    rollout_ratios = frequency_ratios
                else:
                    target_ratios = (0.25, 0.25, 0.25, 0.25)
                    method_seed = stable_selector_seed(args.selector_seed, seed, cid, method)
                    rollout_ratios = target_ratios
                env, counts, runtime = rollout_selector(
                    scenario,
                    method,
                    model,
                    ranker_model,
                    device,
                    int(manifest_value(manifest, "top_k")),
                    rollout_ratios,
                    method_seed,
                )
                if scenario_fingerprint(scenario) != fingerprint:
                    raise AssertionError(f"Scenario mutated while evaluating {cid}")
                detail_rows.append(
                    make_detail_row(
                        manifest,
                        scenario,
                        fingerprint,
                        method,
                        method_seed,
                        env,
                        counts,
                        runtime,
                        target_ratios,
                        ratio_path,
                    )
                )

    validate_paired_cases(detail_rows)
    summary_rows = summarize(detail_rows)
    output_dir = Path(args.output_dir)
    detail_path = output_dir / "stage_G_selector_ablation_detail.csv"
    summary_path = output_dir / "stage_G_selector_ablation_summary.csv"
    write_csv(detail_path, detail_rows, DETAIL_FIELDS)
    write_csv(summary_path, summary_rows, SUMMARY_FIELDS)
    manifest_path = output_dir / "stage_G_selector_ablation_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "stage": "G",
                "ablation": "selector_mechanism",
                "methods": list(METHODS),
                "rule_labels": list(RULE_LABELS),
                "selector_seed": args.selector_seed,
                "source_runs": source_runs,
                "size": args.size,
                "arrival_intensity": args.override_arrival_intensity,
                "carryover_ratio": args.override_carryover_ratio,
                "max_instances": args.max_instances,
                "detail_path": str(detail_path.as_posix()),
                "summary_path": str(summary_path.as_posix()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Paired-case validation passed for {len(detail_rows) // len(METHODS)} seed/case pairs.")
    print(f"Wrote {detail_path}")
    print(f"Wrote {summary_path}")
    return detail_path, summary_path


def self_check() -> None:
    with tempfile.TemporaryDirectory(prefix="selector_ablation_check_") as temp_name:
        temp = Path(temp_name)
        ratios_by_seed = {}
        for seed in EXPECTED_SEEDS:
            run_dir = temp / f"complete_full_seed_{seed}"
            run_dir.mkdir()
            path = run_dir / "action_ratio.csv"
            values = (0.10 + seed * 0.05, 0.20, 0.30, 0.40 - seed * 0.05)
            write_csv(
                path,
                (
                    {"rule_name": label, "selection_count": int(value * 100), "selection_ratio": value}
                    for label, value in zip(RULE_LABELS, values)
                ),
                ("rule_name", "selection_count", "selection_ratio"),
            )
            ratios_by_seed[seed] = read_action_ratios(path)
            (run_dir / "hgcr_dynamic_ppo.pt").touch()
            (run_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "stage": "G",
                        "experiment_family": "hgcr_dynamic_ppo",
                        "scenario_type": "dynamic_rolling",
                        "size": "small",
                        "ablation_family": "action_library",
                        "ablation_name": "full",
                        "top_k": 5,
                        "episodes": 5000,
                        "completed_episodes": 5000,
                        "seed": seed,
                        "reward_mode": "util_plus_cmax",
                        "reward_beta": 5.0,
                        "disable_early_stop": True,
                        "early_stopped": False,
                        "failed": False,
                        "disabled_actions": [],
                        "ranker_loaded": True,
                        "run_id": f"self-check-seed-{seed}",
                    }
                ),
                encoding="utf-8",
            )
        partial_dir = temp / "partial_seed_0"
        partial_dir.mkdir()
        (partial_dir / "manifest.json").write_text("{}", encoding="utf-8")

        fixture_args = SimpleNamespace(
            size="small",
            expected_top_k=5,
            expected_episodes=5000,
            expected_reward_beta=5.0,
            seeds=list(EXPECTED_SEEDS),
        )
        selected = select_formal_full_runs(temp, fixture_args)
        if [int(manifest_value(item[1], "seed")) for item in selected] != list(EXPECTED_SEEDS):
            raise AssertionError("Formal run selection did not return the three requested seeds.")
        if len(set(ratios_by_seed.values())) != len(EXPECTED_SEEDS):
            raise AssertionError("Per-seed action ratios were not read independently.")

        def sampled_actions(method: str, ratios: Sequence[float]) -> tuple[int, ...]:
            seed = stable_selector_seed(20260915, 0, "self-check-case", method)
            rng = random.Random(seed)
            return tuple(rng.choices(range(4), weights=ratios, k=20))

        frequency_once = sampled_actions("Frequency-Matched Selector", ratios_by_seed[0])
        frequency_twice = sampled_actions("Frequency-Matched Selector", ratios_by_seed[0])
        uniform_once = sampled_actions("Uniform Selector", (0.25,) * 4)
        uniform_twice = sampled_actions("Uniform Selector", (0.25,) * 4)
        if frequency_once != frequency_twice or uniform_once != uniform_twice:
            raise AssertionError("Stable selector seeds did not reproduce action sequences.")

        paired_rows = [
            {
                "seed": 0,
                "case_id": "self-check-case",
                "method": method,
                "instance_fingerprint": "shared-instance",
            }
            for method in METHODS
        ]
        validate_paired_cases(paired_rows)
    print("Self-check passed: formal-run filtering, per-seed ratios, paired cases, and selector reproducibility verified.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs_dir", default=str(RUNS_DIR))
    parser.add_argument("--output_dir", default=str(OUTPUT_DIR))
    parser.add_argument("--size", choices=["small"], default="small")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(EXPECTED_SEEDS))
    parser.add_argument("--override_arrival_intensity", choices=LEVELS, default="high")
    parser.add_argument("--override_carryover_ratio", choices=LEVELS, default="high")
    parser.add_argument("--max_instances", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--selector_seed", type=int, default=20260915)
    parser.add_argument("--expected_top_k", type=int, default=5)
    parser.add_argument("--expected_episodes", type=int, default=5000)
    parser.add_argument("--expected_reward_beta", type=float, default=5.0)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--self_check", action="store_true")
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("--seeds must not contain duplicates.")
    if set(args.seeds) != set(EXPECTED_SEEDS):
        parser.error(f"--seeds must select the three formal seeds: {list(EXPECTED_SEEDS)}")
    if args.max_instances is not None and args.max_instances <= 0:
        parser.error("--max_instances must be positive.")
    return args


def main() -> None:
    args = parse_args()
    if args.self_check:
        self_check()
        return
    evaluate(args)


if __name__ == "__main__":
    main()
