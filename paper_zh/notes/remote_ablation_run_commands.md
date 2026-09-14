# Stage G 消融实验远端运行命令

本文档用于远端电脑补跑 Stage G no-FIFO、no-unknown 消融实验。当前提交只提供脚本支持，不包含正式实验结果。

## 1. 更新代码

```powershell
cd E:\article
git pull origin main
```

## 2. 先检查计划命令

```powershell
python run_stage_G_ablation_batch.py --only all --size small --arrival_intensity medium --carryover_ratio medium --top_k 5 --episodes 5000 --reward_beta 5.0 --eval_interval 50 --seeds 0 1 2 --dry_run
```

## 3. 奖励组成消融

主配置：`size=small`、`arrival=medium`、`carryover=medium`、`top_k=5`、`episodes=5000`、`reward_beta=5.0`、`seeds=0 1 2`。

```powershell
python run_stage_G_ablation_batch.py --only reward --size small --arrival_intensity medium --carryover_ratio medium --top_k 5 --episodes 5000 --reward_beta 5.0 --eval_interval 50 --seeds 0 1 2 --device cuda
```

包含：

- `util_only`
- `cmax_only`
- `util_plus_cmax`

## 4. 动作规则库消融

主配置：`size=small`、`arrival=medium`、`carryover=medium`、`top_k=5`、`episodes=5000`、`reward_mode=util_plus_cmax`、`reward_beta=5.0`、`seeds=0 1 2`。

```powershell
python run_stage_G_ablation_batch.py --only action --size small --arrival_intensity medium --carryover_ratio medium --top_k 5 --episodes 5000 --reward_beta 5.0 --eval_interval 50 --seeds 0 1 2 --device cuda
```

包含：

- `full`
- `without_arrival_order_rule`
- `without_greedyect_rule`
- `without_lookahead_rule`
- `without_mlp_ranker_rule`

内部到达顺序动作在输出中统一写为 `Arrival-order rule`，不作为外部 FIFO 基线。

两组命令合计启动 24 个 run：奖励组成 9 个，动作规则库 15 个。若希望一次连续运行全部 24 个 run，可执行：

```powershell
python run_stage_G_ablation_batch.py --only all --size small --arrival_intensity medium --carryover_ratio medium --top_k 5 --episodes 5000 --reward_beta 5.0 --eval_interval 50 --seeds 0 1 2 --device cuda
```

## 5. 汇总清洗结果

```powershell
python summarize_stage_G_ablation_results.py --expected_size small --expected_arrival_intensity medium --expected_carryover_ratio medium --expected_top_k 5 --expected_episodes 5000 --expected_reward_beta 5.0 --expected_seeds 0 1 2 --export_paper
```

预计输出：

- `data/results/stage_G/ablation/summaries/stage_G_reward_component_ablation_detail_no_fifo.csv`
- `data/results/stage_G/ablation/summaries/stage_G_reward_component_ablation_summary_no_fifo.csv`
- `data/results/stage_G/ablation/summaries/stage_G_action_library_ablation_detail_no_fifo.csv`
- `data/results/stage_G/ablation/summaries/stage_G_action_library_ablation_summary_no_fifo.csv`
- `paper_zh/data_used/stage_G_reward_component_ablation_detail_no_fifo.csv`
- `paper_zh/data_used/stage_G_reward_component_ablation_summary_no_fifo.csv`
- `paper_zh/data_used/stage_G_action_library_ablation_detail_no_fifo.csv`
- `paper_zh/data_used/stage_G_action_library_ablation_summary_no_fifo.csv`

## 6. 生成论文候选图

```powershell
python plot_stage_G_ablation_figures.py
```

预计输出：

- `paper_zh/figures/appendix/Fig_A5_reward_component_ablation_no_fifo.png`
- `paper_zh/figures/appendix/Fig_A6_action_library_ablation_no_fifo.png`

## 7. 注意事项

- 不使用 `size=unknown`。
- 输出结果不包含外部 FIFO 对比。
- 汇总脚本要求 24 个主配置 run 全部存在，且每个 family/name/seed 组合恰好一条；缺失、重复或配置不一致时会停止，不会写出论文 CSV。
- 如 MLP-Ranker checkpoint 缺失，应在运行日志中记录，不得写成算法贡献或实验结论。
- 运行完成前不要在论文正文中写入数值结论。
