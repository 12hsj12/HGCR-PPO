"""Lightweight Masked PPO and DDQN trainers with domain randomization and val early stopping."""

from __future__ import annotations

import copy
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from dynamic_rolling_scenarios import LEVELS, build_scenario
from schedule_validator import validate_schedule
from src.finite_split.env import ACTION_NAMES, NonAnticipativeFiniteSplitEnv


def _ortho_init(layer: nn.Linear, gain: float = 1.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class MaskedActorCritic(nn.Module):
    """Compact MLP Actor-Critic with action masking and orthogonal initialization."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            _ortho_init(nn.Linear(state_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, action_dim), gain=0.01),
        )
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(state_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim), gain=np.sqrt(2.0)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def dist_and_value(self, states: torch.Tensor, masks: torch.Tensor):
        logits = self.actor(states)
        masked_logits = logits.masked_fill(~masks.bool(), -1e9)
        dist = torch.distributions.Categorical(logits=masked_logits)
        values = self.critic(states).squeeze(-1)
        return dist, values


class MaskedQNetwork(nn.Module):
    """Double DQN network for adapted DRL baseline (Liu et al. 2022 / Yuan et al. 2025)."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states)


@dataclass
class EnvFlags:
    eff_cap: float = 1.20
    use_water_filling: bool = True
    allow_split_control: bool = True
    use_scale_invariant_state: bool = True
    use_dense_reward: bool = True
    use_action_mask: bool = True
    global_split_cap: Optional[int] = None


@dataclass
class PPOConfig:
    episodes: int = 1800
    hidden_dim: int = 128
    lr: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.995
    clip_eps: float = 0.2
    update_epochs: int = 6
    batch_size: int = 64
    rollout_steps: int = 512
    ent_coef_start: float = 0.03
    ent_coef_end: float = 0.004
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    eval_every: int = 50
    patience: int = 12
    min_episodes: int = 600
    seed: int = 0
    domain_randomization: bool = True
    use_rollout_baseline: bool = False
    baseline_beta: float = 50.0
    step_shaping_weight: float = 0.05
    log_prefix: str = ""


def _make_env(instance, machine_init: Optional[Dict[str, float]], flags: EnvFlags) -> NonAnticipativeFiniteSplitEnv:
    return NonAnticipativeFiniteSplitEnv(
        instance=instance,
        machine_initial_available=machine_init,
        global_split_cap=flags.global_split_cap,
        eff_cap=flags.eff_cap,
        use_water_filling=flags.use_water_filling,
        allow_split_control=flags.allow_split_control,
        use_scale_invariant_state=flags.use_scale_invariant_state,
        use_dense_reward=flags.use_dense_reward,
        use_action_mask=flags.use_action_mask,
    )


def _rollout_lpt_reference_cmax(instance, machine_init: Optional[Dict[str, float]], flags: EnvFlags) -> float:
    """Compute offline rollout baseline Cmax (action 0: LPT_WF_max) for unbiased variance reduction."""
    ref_env = _make_env(instance, machine_init, flags)
    while not ref_env.is_done():
        ref_env.step(0)
    return float(ref_env.current_cmax)


def evaluate_ppo_model(
    model: MaskedActorCritic,
    scenarios: Sequence[dict],
    flags: EnvFlags,
    device: torch.device,
) -> Dict:
    model.eval()
    cmax_list: List[float] = []
    runtimes_ms: List[float] = []
    step_ms_list: List[float] = []
    valid_flags: List[bool] = []
    split_ratios: List[float] = []
    avg_splits: List[float] = []
    action_totals: Dict[str, int] = {name: 0 for name in ACTION_NAMES}
    # Track action counts under high vs low queue/delay congestion for E4 interpretability
    congestion_actions = {"low_load": {n: 0 for n in ACTION_NAMES}, "high_load": {n: 0 for n in ACTION_NAMES}}

    with torch.no_grad():
        for sc in scenarios:
            env = _make_env(sc["instance"], sc.get("machine_initial_available_time"), flags)
            obs = env._get_obs()
            t0 = time.perf_counter()
            steps = 0
            while not env.is_done():
                mask = env.get_action_mask()
                s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                m_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
                logits = model.actor(s_t).masked_fill(~m_t, -1e9)
                action = int(torch.argmax(logits, dim=-1).item())

                # Record congestion regime (obs[0] is idle_machine_ratio)
                regime = "low_load" if float(obs[0]) >= 0.35 else "high_load"
                congestion_actions[regime][ACTION_NAMES[action]] += 1
                action_totals[ACTION_NAMES[action]] += 1

                obs, _, _, _ = env.step(action)
                steps += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            val = validate_schedule(env, sc["instance"])
            scounts = [len(js.subtasks) for js in env.scheduled_jobs.values()]

            cmax_list.append(float(env.current_cmax))
            runtimes_ms.append(float(elapsed_ms))
            step_ms_list.append(float(elapsed_ms / max(1, steps)))
            valid_flags.append(bool(val["is_valid_schedule"]))
            split_ratios.append(sum(1 for c in scounts if c > 1) / float(max(1, len(scounts))))
            avg_splits.append(mean(scounts) if scounts else 1.0)

    return {
        "cmax_mean": float(mean(cmax_list)) if cmax_list else 0.0,
        "cmax_list": cmax_list,
        "runtime_ms_mean": float(mean(runtimes_ms)) if runtimes_ms else 0.0,
        "step_ms_mean": float(mean(step_ms_list)) if step_ms_list else 0.0,
        "valid_rate": sum(1 for v in valid_flags if v) / float(max(1, len(valid_flags))),
        "split_task_ratio_mean": float(mean(split_ratios)) if split_ratios else 0.0,
        "avg_split_count_mean": float(mean(avg_splits)) if avg_splits else 1.0,
        "action_totals": action_totals,
        "congestion_actions": congestion_actions,
    }


def train_finite_split_ppo(
    train_base_instances: Sequence,
    val_scenarios: Sequence[dict],
    flags: EnvFlags,
    cfg: PPOConfig,
    checkpoint_path: Optional[Path] = None,
) -> Tuple[MaskedActorCritic, List[Dict]]:
    """Train MaskedActorCritic with domain randomization and independent validation early stopping."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cpu")

    sample_env = _make_env(train_base_instances[0], None, flags)
    model = MaskedActorCritic(sample_env.state_dim, sample_env.action_dim, hidden_dim=cfg.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    rng = random.Random(cfg.seed + 10007)
    best_val_cmax = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve_evals = 0
    history: List[Dict] = []
    t_start = time.perf_counter()

    buf_s: List[np.ndarray] = []
    buf_m: List[np.ndarray] = []
    buf_a: List[int] = []
    buf_lp: List[float] = []
    buf_r: List[float] = []
    buf_v: List[float] = []
    buf_d: List[bool] = []

    def ppo_update(progress: float) -> Tuple[float, float, float]:
        rewards = np.asarray(buf_r, dtype=np.float32)
        dones = np.asarray(buf_d, dtype=np.float32)
        values = np.asarray([*buf_v, 0.0], dtype=np.float32)
        adv = np.zeros_like(rewards)
        gae = 0.0
        for idx in reversed(range(len(rewards))):
            delta = rewards[idx] + cfg.gamma * values[idx + 1] * (1.0 - dones[idx]) - values[idx]
            gae = delta + cfg.gamma * cfg.gae_lambda * (1.0 - dones[idx]) * gae
            adv[idx] = gae
        returns = adv + values[:-1]
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        s_t = torch.tensor(np.asarray(buf_s), dtype=torch.float32, device=device)
        m_t = torch.tensor(np.asarray(buf_m), dtype=torch.bool, device=device)
        a_t = torch.tensor(buf_a, dtype=torch.long, device=device)
        old_lp_t = torch.tensor(buf_lp, dtype=torch.float32, device=device)
        ret_t = torch.tensor(returns, dtype=torch.float32, device=device)
        adv_t = torch.tensor(adv, dtype=torch.float32, device=device)

        ent_coef = cfg.ent_coef_start + progress * (cfg.ent_coef_end - cfg.ent_coef_start)
        lr_now = cfg.lr * max(0.1, 1.0 - 0.9 * progress)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        n_samples = len(buf_a)
        idx_arr = np.arange(n_samples)
        last_pl, last_vl, last_ent = 0.0, 0.0, 0.0
        model.train()
        for _ in range(cfg.update_epochs):
            np.random.shuffle(idx_arr)
            for start in range(0, n_samples, cfg.batch_size):
                mb = idx_arr[start : start + cfg.batch_size]
                dist, val_pred = model.dist_and_value(s_t[mb], m_t[mb])
                new_lp = dist.log_prob(a_t[mb])
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_lp - old_lp_t[mb])
                surr1 = ratio * adv_t[mb]
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.smooth_l1_loss(val_pred, ret_t[mb])
                loss = policy_loss + cfg.vf_coef * value_loss - ent_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                last_pl = float(policy_loss.item())
                last_vl = float(value_loss.item())
                last_ent = float(entropy.item())

        buf_s.clear()
        buf_m.clear()
        buf_a.clear()
        buf_lp.clear()
        buf_r.clear()
        buf_v.clear()
        buf_d.clear()
        return last_pl, last_vl, last_ent

    for ep in range(1, cfg.episodes + 1):
        base = rng.choice(train_base_instances)
        if cfg.domain_randomization:
            arr_lvl = rng.choice(LEVELS)
            car_lvl = rng.choice(LEVELS)
            load_lvl = rng.choice(["low", "medium"])
        else:
            arr_lvl, car_lvl, load_lvl = "medium", "medium", "low"

        sc = build_scenario(
            base,
            scenario_index=ep,
            seed=cfg.seed * 100000 + ep,
            arrival_intensity=arr_lvl,
            carryover_ratio=car_lvl,
            machine_initial_load=load_lvl,
        )
        env = _make_env(sc["instance"], sc["machine_initial_available_time"], flags)
        ref_cmax = (
            _rollout_lpt_reference_cmax(sc["instance"], sc["machine_initial_available_time"], flags)
            if cfg.use_rollout_baseline
            else None
        )
        obs = env._get_obs()
        ep_reward = 0.0

        model.eval()
        while not env.is_done():
            mask = env.get_action_mask()
            s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            m_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
            with torch.no_grad():
                dist, val = model.dist_and_value(s_t, m_t)
                action = dist.sample()
                logp = dist.log_prob(action)

            next_obs, raw_reward, done, _ = env.step(int(action.item()))
            if cfg.use_rollout_baseline and ref_cmax is not None:
                step_r = cfg.step_shaping_weight * raw_reward
                if done:
                    # Exact variance-reduced return: cancels 100% of instance-difficulty noise
                    step_r += cfg.step_shaping_weight * (ref_cmax - env.initial_cmax) / env.reward_scale
                    step_r += cfg.baseline_beta * (ref_cmax - env.current_cmax) / max(1.0, ref_cmax)
                reward = step_r
            else:
                reward = raw_reward

            buf_s.append(obs)
            buf_m.append(mask)
            buf_a.append(int(action.item()))
            buf_lp.append(float(logp.item()))
            buf_r.append(float(reward))
            buf_v.append(float(val.item()))
            buf_d.append(bool(done))
            ep_reward += reward
            obs = next_obs

        if len(buf_a) >= cfg.rollout_steps or ep == cfg.episodes:
            ppo_update(ep / float(cfg.episodes))

        if ep % cfg.eval_every == 0 or ep == cfg.episodes:
            val_res = evaluate_ppo_model(model, val_scenarios, flags, device)
            val_cmax = val_res["cmax_mean"]
            improved = val_cmax < best_val_cmax - 1e-6
            if improved:
                best_val_cmax = val_cmax
                best_state = copy.deepcopy(model.state_dict())
                no_improve_evals = 0
            else:
                no_improve_evals += 1

            history.append(
                {
                    "episode": ep,
                    "train_ep_cmax": float(env.current_cmax),
                    "train_ep_reward": float(ep_reward),
                    "val_cmax_mean": float(val_cmax),
                    "best_val_cmax": float(best_val_cmax),
                }
            )
            if cfg.log_prefix:
                elapsed = time.perf_counter() - t_start
                print(
                    f"  [{cfg.log_prefix} | seed={cfg.seed}] ep {ep:4d}/{cfg.episodes} | "
                    f"val_Cmax={val_cmax:.2f} (best={best_val_cmax:.2f}) | {elapsed:.1f}s",
                    flush=True,
                )
            if no_improve_evals >= cfg.patience and ep >= cfg.min_episodes:
                if cfg.log_prefix:
                    print(f"  [{cfg.log_prefix} | seed={cfg.seed}] early stop at ep {ep}.", flush=True)
                break

    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "state_dim": sample_env.state_dim, "action_dim": sample_env.action_dim, "hidden_dim": cfg.hidden_dim}, checkpoint_path)
    return model, history


def evaluate_ddqn_model(
    q_net: MaskedQNetwork,
    scenarios: Sequence[dict],
    flags: EnvFlags,
    device: torch.device,
) -> Dict:
    q_net.eval()
    cmax_list: List[float] = []
    runtimes_ms: List[float] = []
    step_ms_list: List[float] = []
    valid_flags: List[bool] = []
    with torch.no_grad():
        for sc in scenarios:
            env = _make_env(sc["instance"], sc.get("machine_initial_available_time"), flags)
            obs = env._get_obs()
            t0 = time.perf_counter()
            steps = 0
            while not env.is_done():
                mask = env.get_action_mask()
                s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                m_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
                q_vals = q_net(s_t).masked_fill(~m_t, -1e9)
                action = int(torch.argmax(q_vals, dim=-1).item())
                obs, _, _, _ = env.step(action)
                steps += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            val = validate_schedule(env, sc["instance"])
            cmax_list.append(float(env.current_cmax))
            runtimes_ms.append(float(elapsed_ms))
            step_ms_list.append(float(elapsed_ms / max(1, steps)))
            valid_flags.append(bool(val["is_valid_schedule"]))
    return {
        "cmax_mean": float(mean(cmax_list)) if cmax_list else 0.0,
        "cmax_list": cmax_list,
        "runtime_ms_mean": float(mean(runtimes_ms)) if runtimes_ms else 0.0,
        "step_ms_mean": float(mean(step_ms_list)) if step_ms_list else 0.0,
        "valid_rate": sum(1 for v in valid_flags if v) / float(max(1, len(valid_flags))),
    }


def train_ddqn_selector(
    train_base_instances: Sequence,
    val_scenarios: Sequence[dict],
    flags: EnvFlags,
    episodes: int = 800,
    hidden_dim: int = 128,
    lr: float = 5e-4,
    gamma: float = 1.0,
    batch_size: int = 64,
    eval_every: int = 50,
    patience: int = 10,
    min_episodes: int = 400,
    seed: int = 0,
    checkpoint_path: Optional[Path] = None,
    log_prefix: str = "",
) -> Tuple[MaskedQNetwork, List[Dict]]:
    """Train Double DQN baseline (adapted from Liu et al. 2022 IJPR / Yuan et al. 2025 COR)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    sample_env = _make_env(train_base_instances[0], None, flags)
    q_net = MaskedQNetwork(sample_env.state_dim, sample_env.action_dim, hidden_dim).to(device)
    target_net = copy.deepcopy(q_net)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)

    replay = deque(maxlen=20000)
    rng = random.Random(seed + 20011)
    best_val_cmax = float("inf")
    best_state = copy.deepcopy(q_net.state_dict())
    no_improve = 0
    history: List[Dict] = []
    total_steps = 0
    t_start = time.perf_counter()

    for ep in range(1, episodes + 1):
        base = rng.choice(train_base_instances)
        sc = build_scenario(
            base,
            scenario_index=ep,
            seed=seed * 100000 + ep,
            arrival_intensity=rng.choice(LEVELS),
            carryover_ratio=rng.choice(LEVELS),
            machine_initial_load=rng.choice(["low", "medium"]),
        )
        env = _make_env(sc["instance"], sc["machine_initial_available_time"], flags)
        obs = env._get_obs()
        eps = max(0.05, 0.40 - 0.35 * (ep / float(max(1, episodes))))

        while not env.is_done():
            mask = env.get_action_mask()
            valid_ids = np.flatnonzero(mask)
            if rng.random() < eps:
                action = int(rng.choice(valid_ids.tolist()))
            else:
                with torch.no_grad():
                    s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    m_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
                    action = int(torch.argmax(q_net(s_t).masked_fill(~m_t, -1e9), dim=-1).item())

            next_obs, reward, done, _ = env.step(action)
            next_mask = env.get_action_mask() if not done else np.ones(env.action_dim, dtype=bool)
            replay.append((obs, mask, action, reward, next_obs, next_mask, done))
            obs = next_obs
            total_steps += 1

            if len(replay) >= batch_size and total_steps % 4 == 0:
                batch = rng.sample(list(replay), batch_size)
                s_b = torch.tensor(np.asarray([b[0] for b in batch]), dtype=torch.float32, device=device)
                a_b = torch.tensor([b[2] for b in batch], dtype=torch.long, device=device)
                r_b = torch.tensor([b[3] for b in batch], dtype=torch.float32, device=device)
                ns_b = torch.tensor(np.asarray([b[4] for b in batch]), dtype=torch.float32, device=device)
                nm_b = torch.tensor(np.asarray([b[5] for b in batch]), dtype=torch.bool, device=device)
                d_b = torch.tensor([b[6] for b in batch], dtype=torch.float32, device=device)

                q_pred = q_net(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_a = torch.argmax(q_net(ns_b).masked_fill(~nm_b, -1e9), dim=1)
                    next_q = target_net(ns_b).gather(1, next_a.unsqueeze(1)).squeeze(1)
                    target = r_b + gamma * (1.0 - d_b) * next_q

                loss = F.smooth_l1_loss(q_pred, target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
                optimizer.step()

            if total_steps % 200 == 0:
                target_net.load_state_dict(q_net.state_dict())

        if ep % eval_every == 0 or ep == episodes:
            val_res = evaluate_ddqn_model(q_net, val_scenarios, flags, device)
            val_cmax = val_res["cmax_mean"]
            if val_cmax < best_val_cmax - 1e-6:
                best_val_cmax = val_cmax
                best_state = copy.deepcopy(q_net.state_dict())
                no_improve = 0
            else:
                no_improve += 1
            history.append({"episode": ep, "val_cmax_mean": float(val_cmax), "best_val_cmax": float(best_val_cmax)})
            if log_prefix:
                elapsed = time.perf_counter() - t_start
                print(
                    f"  [{log_prefix} | seed={seed}] ep {ep:4d}/{episodes} | "
                    f"val_Cmax={val_cmax:.2f} (best={best_val_cmax:.2f}) | {elapsed:.1f}s",
                    flush=True,
                )
            if no_improve >= patience and ep >= min_episodes:
                break

    q_net.load_state_dict(best_state)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "state_dim": sample_env.state_dim, "action_dim": sample_env.action_dim, "hidden_dim": hidden_dim}, checkpoint_path)
    return q_net, history
