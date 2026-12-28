"""Strict non-anticipative dynamic dispatching environment with finite batch splitting."""

from __future__ import annotations

from statistics import mean, pstdev
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core import JobSchedule, SchedulingInstance, SubTask
from src.finite_split.water_filling import (
    legacy_inv_p_split,
    solve_frontier_work_water_filling,
    solve_limited_water_filling,
)
from src.instances.instance_generator import generate_instance


ACTION_NAMES: List[str] = [
    "LPT_WF_lam0",         # A0: LPT + myopic WF (lambda=0)
    "LPT_WorkWF_025",      # A1: LPT + work-penalized WF (lambda=0.25)
    "LPT_FrontWF_050",     # A2: LPT + frontier-work WF (lambda=0.50)
    "LPT_FrontWF_100",     # A3: LPT + frontier-work WF (lambda=1.00)
    "MinLoad_FrontWF_050", # A4: MinLoad + frontier-work WF (lambda=0.50)
    "Narrow_FrontWF_050",  # A5: Narrowest eligibility + frontier-work WF (lambda=0.50)
]

# Batch-only subset (for BatchOnly-PPO baseline / ablation w/o Frontier-Work Control)
BATCH_ONLY_ACTION_IDS: List[int] = [0, 4, 5]


class NonAnticipativeFiniteSplitEnv:
    """Strictly non-anticipative event-driven environment for finite batch splitting.

    Key guarantees aligned with Chapter 3:
    1. Event clock ``now`` advances monotonically; only jobs with ``release_time <= now``
       are observable and schedulable.
    2. Every subtask starts at ``max(now, machine_available_time[m])`` (since
       ``release_time <= now``), strictly preventing backfilling into the past.
    3. State representation uses ONLY currently observable, dimensionless,
       scale-invariant features (unless ``use_scale_invariant_state=False`` for ablation).
    4. Reward is normalized incremental makespan frontier delta, telescoping
       exactly to ``-(C_max - C_init) / scale_norm``.
    """

    def __init__(
        self,
        instance: Optional[SchedulingInstance] = None,
        machine_initial_available: Optional[Dict[str, float]] = None,
        global_split_cap: Optional[int] = None,
        eff_cap: float = 1.20,
        use_water_filling: bool = True,
        allow_split_control: bool = True,
        use_scale_invariant_state: bool = True,
        use_dense_reward: bool = True,
        use_action_mask: bool = True,
    ):
        self.global_split_cap = global_split_cap
        self.eff_cap = float(eff_cap)
        self.use_water_filling = bool(use_water_filling)
        self.allow_split_control = bool(allow_split_control)
        self.use_scale_invariant_state = bool(use_scale_invariant_state)
        self.use_dense_reward = bool(use_dense_reward)
        self.use_action_mask = bool(use_action_mask)

        self.instance: SchedulingInstance = instance or generate_instance("small", seed=42)
        self._machine_init_default = machine_initial_available
        self.action_dim = len(ACTION_NAMES)
        self.state_dim = 6 + 4 + 3 * self.action_dim  # 28 dims

        self.reset(self.instance, machine_initial_available)

    def reset(
        self,
        instance: Optional[SchedulingInstance] = None,
        machine_initial_available: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        if instance is not None:
            self.instance = instance
        self.job_by_id = self.instance.job_by_id
        self.machine_by_id = self.instance.machine_by_id

        init_map = machine_initial_available if machine_initial_available is not None else self._machine_init_default
        self.machine_available_time: Dict[str, float] = {
            m.machine_id: float(init_map.get(m.machine_id, 0.0)) if init_map else 0.0
            for m in self.instance.machines
        }
        self.machine_busy_time: Dict[str, float] = {m.machine_id: 0.0 for m in self.instance.machines}

        self.unscheduled_jobs = {job.job_id for job in self.instance.jobs}
        self.scheduled_jobs: Dict[str, JobSchedule] = {}
        self.subtasks: List[SubTask] = []
        self.now: float = 0.0
        self.current_cmax: float = max(self.machine_available_time.values(), default=0.0)
        self.initial_cmax: float = self.current_cmax

        # Reward scale constant (used ONLY during offline training; never leaked into state)
        all_p = [
            float(self.instance.processing_time[j.job_id][m])
            for j in self.instance.jobs
            for m in j.candidate_machines
        ]
        self.reward_scale: float = max(1.0, mean(all_p) if all_p else 1.0)
        self.action_counts: Dict[int, int] = {i: 0 for i in range(self.action_dim)}

        self._advance_clock_if_needed()
        self._cached_plan_step: Optional[Tuple[int, float]] = None
        self._cached_plans: Dict[int, Tuple[str, float, Dict[str, float]]] = {}
        return self._get_obs()

    def is_done(self) -> bool:
        return not self.unscheduled_jobs

    def _advance_clock_if_needed(self) -> None:
        if not self.unscheduled_jobs:
            return
        if not any(self.job_by_id[j].release_time <= self.now + 1e-9 for j in self.unscheduled_jobs):
            self.now = float(min(self.job_by_id[j].release_time for j in self.unscheduled_jobs))

    def get_schedulable_jobs(self) -> List[str]:
        if not self.unscheduled_jobs:
            return []
        self._advance_clock_if_needed()
        return sorted(j for j in self.unscheduled_jobs if self.job_by_id[j].release_time <= self.now + 1e-9)

    def _effective_avail(self, job_id: str) -> Dict[str, float]:
        job = self.job_by_id[job_id]
        lb = max(self.now, float(job.release_time))
        return {m: max(self.machine_available_time[m], lb) for m in job.candidate_machines}

    def _effective_max_split(self, job_id: str) -> int:
        job = self.job_by_id[job_id]
        cap = min(int(job.max_split_num), len(job.candidate_machines))
        if self.global_split_cap is not None:
            cap = min(cap, int(self.global_split_cap))
        return max(1, cap)

    def plan_job(
        self,
        job_id: str,
        split_mode: str = "wf_max",
    ) -> Tuple[float, Dict[str, float]]:
        job = self.job_by_id[job_id]
        avail = self._effective_avail(job_id)
        pt = self.instance.processing_time[job_id]
        cap = self._effective_max_split(job_id)

        if split_mode == "nosplit":
            return solve_limited_water_filling(avail, pt, job.candidate_machines, 1)

        if not self.use_water_filling:
            eff_k = min(cap, 2) if split_mode == "wf_cap2" else cap
            return legacy_inv_p_split(avail, pt, job.candidate_machines, eff_k)

        if split_mode == "wf_max":
            return solve_limited_water_filling(avail, pt, job.candidate_machines, cap)
        if split_mode == "wf_cap2":
            return solve_limited_water_filling(avail, pt, job.candidate_machines, min(cap, 2))
        if split_mode == "wf_eff":
            return solve_limited_water_filling(avail, pt, job.candidate_machines, cap, eff_cap=self.eff_cap)
        if split_mode == "work_wf_025":
            return solve_frontier_work_water_filling(
                avail, pt, job.candidate_machines, cap, self.current_cmax, work_lambda=0.25, frontier_aware=False
            )
        if split_mode == "front_wf_050":
            return solve_frontier_work_water_filling(
                avail, pt, job.candidate_machines, cap, self.current_cmax, work_lambda=0.50, frontier_aware=True
            )
        if split_mode == "front_wf_100":
            return solve_frontier_work_water_filling(
                avail, pt, job.candidate_machines, cap, self.current_cmax, work_lambda=1.00, frontier_aware=True
            )
        raise ValueError(f"Unknown split_mode: {split_mode!r}")

    def _select_job_by_rule(self, rule: str, released: Sequence[str]) -> str:
        if rule == "LPT":
            return max(
                released,
                key=lambda j: (
                    mean(self.instance.processing_time[j][m] for m in self.job_by_id[j].candidate_machines),
                    j,
                ),
            )
        if rule == "MinLoad":
            return min(
                released,
                key=lambda j: (
                    mean(self.machine_available_time[m] for m in self.job_by_id[j].candidate_machines),
                    self.job_by_id[j].release_time,
                    j,
                ),
            )
        if rule == "Narrow":
            return min(
                released,
                key=lambda j: (
                    len(self.job_by_id[j].candidate_machines),
                    self.plan_job(j, "wf_max")[0],
                    j,
                ),
            )
        raise ValueError(f"Unknown selection rule: {rule!r}")

    def _compute_all_action_plans(self) -> Dict[int, Tuple[str, float, Dict[str, float]]]:
        key = (len(self.scheduled_jobs), self.now)
        if self._cached_plan_step == key and self._cached_plans:
            return self._cached_plans

        released = self.get_schedulable_jobs()
        if not released:
            self._cached_plan_step = key
            self._cached_plans = {}
            return {}

        lpt_job = self._select_job_by_rule("LPT", released)
        minload_job = self._select_job_by_rule("MinLoad", released)
        narrow_job = self._select_job_by_rule("Narrow", released)

        if self.allow_split_control:
            plans: Dict[int, Tuple[str, float, Dict[str, float]]] = {
                0: (lpt_job, *self.plan_job(lpt_job, "wf_max")),
                1: (lpt_job, *self.plan_job(lpt_job, "work_wf_025")),
                2: (lpt_job, *self.plan_job(lpt_job, "front_wf_050")),
                3: (lpt_job, *self.plan_job(lpt_job, "front_wf_100")),
                4: (minload_job, *self.plan_job(minload_job, "front_wf_050")),
                5: (narrow_job, *self.plan_job(narrow_job, "front_wf_050")),
            }
        else:
            # BatchOnly-PPO mode: 3 batch rules with fixed myopic WF(max)
            plans = {
                0: (lpt_job, *self.plan_job(lpt_job, "wf_max")),
                1: (lpt_job, *self.plan_job(lpt_job, "wf_max")),
                2: (lpt_job, *self.plan_job(lpt_job, "wf_max")),
                3: (lpt_job, *self.plan_job(lpt_job, "wf_max")),
                4: (minload_job, *self.plan_job(minload_job, "wf_max")),
                5: (narrow_job, *self.plan_job(narrow_job, "wf_max")),
            }
        self._cached_plan_step = key
        self._cached_plans = plans
        return plans

    def get_action_mask(self) -> np.ndarray:
        if self.is_done():
            return np.zeros(self.action_dim, dtype=bool)

        mask = np.ones(self.action_dim, dtype=bool)
        if not self.allow_split_control:
            mask[:] = False
            mask[BATCH_ONLY_ACTION_IDS] = True
            return mask

        if not self.use_action_mask:
            return mask

        plans = self._compute_all_action_plans()
        lpt_job = plans[0][0]
        if self._effective_max_split(lpt_job) <= 1:
            mask[1] = False
            mask[2] = False
            mask[3] = False
        return mask

    def _get_obs(self) -> np.ndarray:
        if self.is_done():
            return np.zeros(self.state_dim, dtype=np.float32)

        released = self.get_schedulable_jobs()
        plans = self._compute_all_action_plans()
        num_machines = max(1, len(self.instance.machines))

        # Local queue processing-time scale (strictly non-anticipative!)
        q_means = [
            mean(self.instance.processing_time[j][m] for m in self.job_by_id[j].candidate_machines)
            for j in released
        ]
        p_bar = max(1e-6, mean(q_means))

        m_avails = list(self.machine_available_time.values())
        delays = [max(0.0, a - self.now) for a in m_avails]
        idle_ratio = sum(1 for a in m_avails if a <= self.now + 1e-9) / float(num_machines)
        busy_vals = list(self.machine_busy_time.values())
        busy_mean = mean(busy_vals) if busy_vals else 0.0
        load_cv = (pstdev(busy_vals) / busy_mean) if (len(busy_vals) > 1 and busy_mean > 1e-6) else 0.0
        util_so_far = sum(busy_vals) / max(1e-6, num_machines * max(self.current_cmax, 1.0))

        if self.use_scale_invariant_state:
            mod_a = [
                idle_ratio,
                mean(delays) / p_bar,
                (pstdev(delays) if len(delays) > 1 else 0.0) / p_bar,
                (max(m_avails) - min(m_avails)) / p_bar,
                load_cv,
                util_so_far,
            ]
            mod_b = [
                len(released) / float(num_machines),
                sum(1 for j in released if len(self.job_by_id[j].candidate_machines) <= 2) / float(len(released)),
                sum(1 for j in released if self._effective_max_split(j) >= 2) / float(len(released)),
                (max(q_means) - min(q_means)) / p_bar,
            ]
        else:
            # Raw absolute scale features (ONLY for ablation w/o Scale-Invariant State)
            mod_a = [
                idle_ratio,
                mean(m_avails),
                pstdev(m_avails) if len(m_avails) > 1 else 0.0,
                max(m_avails) - min(m_avails),
                self.current_cmax,
                util_so_far,
            ]
            mod_b = [
                float(len(released)),
                float(self.now),
                mean(q_means),
                max(q_means) - min(q_means),
            ]

        # Module C: per-action dimensionless lookahead features
        single_c_cache: Dict[str, float] = {}
        mod_c: List[float] = []
        for a_id in range(self.action_dim):
            job_id, c_a, ratios = plans[a_id]
            if job_id not in single_c_cache:
                single_c_cache[job_id] = self.plan_job(job_id, "nosplit")[0]
            c_1 = single_c_cache[job_id]
            delta_cmax = max(0.0, max(self.current_cmax, c_a) - self.current_cmax)
            pt = self.instance.processing_time[job_id]
            min_p = min(pt[m] for m in self.job_by_id[job_id].candidate_machines)
            total_work = sum(pt[m] * w for m, w in ratios.items())
            work_inflation = (total_work / max(1e-6, min_p)) - 1.0
            speedup = (c_1 - c_a) / max(1e-6, c_1 - self.now)

            if self.use_scale_invariant_state:
                mod_c.extend([delta_cmax / p_bar, speedup, work_inflation])
            else:
                mod_c.extend([c_a, delta_cmax, total_work])

        obs = np.asarray([*mod_a, *mod_b, *mod_c], dtype=np.float32)
        if self.use_scale_invariant_state:
            obs = np.clip(obs, -5.0, 5.0)
        return obs

    def execute_assignment(self, job_id: str, ratios: Dict[str, float]) -> Tuple[float, float, bool, Dict]:
        """Commit a validated (job_id, ratios) assignment under strict physical timing."""
        job = self.job_by_id[job_id]
        avail = self._effective_avail(job_id)
        pt = self.instance.processing_time[job_id]
        old_cmax = self.current_cmax

        subtasks: List[SubTask] = []
        for m_id, ratio in ratios.items():
            if ratio <= 1e-9:
                continue
            start_time = avail[m_id]
            duration = float(ratio) * float(pt[m_id])
            completion_time = start_time + duration
            subtasks.append(
                SubTask(
                    job_id=job_id,
                    machine_id=m_id,
                    process_type=job.process_type,
                    ratio=float(ratio),
                    start_time=start_time,
                    duration=duration,
                    completion_time=completion_time,
                )
            )
            self.machine_available_time[m_id] = completion_time
            self.machine_busy_time[m_id] += duration

        comp = max(st.completion_time for st in subtasks)
        start = min(st.start_time for st in subtasks)
        self.scheduled_jobs[job_id] = JobSchedule(
            job_id=job_id,
            process_type=job.process_type,
            release_time=job.release_time,
            start_time=start,
            completion_time=comp,
            subtasks=subtasks,
        )
        self.subtasks.extend(subtasks)
        self.unscheduled_jobs.remove(job_id)
        self.current_cmax = max(self.current_cmax, comp)
        done = self.is_done()

        if self.use_dense_reward:
            reward = -(self.current_cmax - old_cmax) / self.reward_scale
        else:
            reward = -(self.current_cmax - self.initial_cmax) / self.reward_scale if done else 0.0

        self._cached_plan_step = None
        self._cached_plans = {}
        self._advance_clock_if_needed()

        info = {
            "job_id": job_id,
            "num_splits": len(subtasks),
            "job_completion_time": comp,
            "current_cmax": self.current_cmax,
        }
        if done:
            info["final_makespan"] = self.current_cmax
        return comp, float(reward), done, info

    def step(self, action_id: int) -> Tuple[np.ndarray, float, bool, Dict]:
        if self.is_done():
            return np.zeros(self.state_dim, dtype=np.float32), 0.0, True, {"final_makespan": self.current_cmax}

        mask = self.get_action_mask()
        a_id = int(action_id)
        if a_id < 0 or a_id >= self.action_dim or not bool(mask[a_id]):
            raise ValueError(f"Invalid or masked action {action_id}. mask={mask.tolist()}")

        plans = self._compute_all_action_plans()
        job_id, _, ratios = plans[a_id]
        self.action_counts[a_id] += 1
        _, reward, done, info = self.execute_assignment(job_id, ratios)
        info["action_id"] = a_id
        info["action_name"] = ACTION_NAMES[a_id]
        return self._get_obs(), reward, done, info
