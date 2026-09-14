# AGENTS.md — paper_zh 写作约束

本文件用于约束 Codex 在 `paper_zh/` 文件夹内进行中文小论文写作。请严格遵守以下规则。除非用户明确要求，不要修改算法代码、训练脚本、实验结果原始文件或仓库其他目录。

## 1. 工作范围

你只能在以下目录中创建、修改、整理论文相关文件：

```text
paper_zh/
```

允许修改或创建：

```text
paper_zh/README.md
paper_zh/outline.md
paper_zh/paper_draft_zh.md
paper_zh/notes/*.md
paper_zh/figures/**
paper_zh/tables/**
paper_zh/data_used/**
paper_zh/refs/**
paper_zh/versions/**
```

禁止修改：

```text
run_hgcr_dynamic_ppo.py
evaluate_stage_G_dynamic_baselines.py
summarize_stage_G_paper_results*.py
plot_stage_G_paper_figures*.py
generate_stage_G_gantt_cases*.py
data/results/**
checkpoints/**
任何算法代码、训练脚本、绘图脚本、原始实验结果文件
```

除非用户明确要求，否则不要运行训练、评估、汇总或出图命令。

## 2. 论文主题

中文小论文主题：

**考虑任务拆分和非等效并行机的钢铁加工中心动态滚动调度问题及 HGCR-PPO 求解**

研究场景：

- 钢铁加工中心 MTO 场景；
- 客户订单拆解为原料批次；
- 每个原料批次只对应一种工艺需求：纵剪、横切、复合剪之一；
- 不存在“纵剪 → 横切 → 复合剪”的顺序工艺路线；
- 每类工艺内部是非等效并行机；
- 原料批次可在所属工艺内部按比例拆分至多条合格产线；
- 动态滚动调度包括上一周期结转批次和当前周期新到达批次；
- 优化目标以最小化最大完工时间 Cmax 为核心，同时关注机器利用率、平均等待时间、负载均衡等辅助指标。

## 3. 最重要的 FIFO 写作规则

**外部对比中禁止出现 FIFO。**

本论文最终写作中：

- 不把 FIFO 作为外部基线；
- 不在主文图中展示 FIFO；
- 不在附录图中展示 FIFO；
- 不在结果表中展示 FIFO；
- 不写 HGCR-PPO vs FIFO；
- 不写 FIFO 是强基线；
- 不写 FIFO 相关显著性检验；
- 不写 FIFO 相关 ARPD、Rank、Win/Tie/Loss；
- 不用 FIFO 作为论文卖点或对比对象。

如果数据文件中仍存在 `FIFO` 行，论文写作时必须忽略。  
如果表格或图中仍出现 FIFO，不得引用该图表，需提醒用户该资产不符合论文写作口径。

### 内部动作命名

HGCR-PPO 内部原本存在一个按到达顺序/先来先服务逻辑的动作。论文中不得称该内部动作为 FIFO，而必须统一写作：

```text
Arrival-order rule
```

或中文：

```text
到达顺序规则
```

HGCR-PPO 内部动作空间应写为：

1. Arrival-order rule / 到达顺序规则；
2. GreedyECT rule / 贪婪最早完工规则；
3. Lookahead rule / 前瞻规则；
4. MLP-Ranker rule / 学习排序规则。

注意：**内部动作中的 Arrival-order rule 不是外部 FIFO 基线。不要混淆。**

## 4. 数据使用规则

只使用 `paper_zh/data_used/` 中的最终清洗版数据。优先使用文件名带有以下关键词的数据：

```text
v3
no_fifo
clean
```

推荐数据文件：

```text
stage_G_method_comparison_summary_v3_no_fifo.csv
stage_G_arpd_summary_v3_no_fifo.csv
stage_G_scale_summary_v3_no_fifo.csv
stage_G_significance_tests_v3_no_fifo.csv
stage_G_case_curve_detail_v3_no_fifo.csv
stage_G_case_mapping_v3_no_fifo.csv
stage_G_data_audit_v3_no_fifo.csv
Fig_A4_significance_table_no_fifo.csv
```

禁止使用：

- 含 FIFO 的旧 summary；
- 含 unknown size 的旧数据；
- v1/v2 旧结果；
- 未经过 no-FIFO 过滤的 ARPD / Rank；
- 未经过 no-unknown 清洗的 all 统计；
- 调试用中间结果。

### unknown size 规则

如果数据中有：

```text
size = unknown
```

不得用于论文。所有总体统计中的 `all` 必须只由 `small / medium / large` 合并得到，不能包含 unknown。

### ARPD / Rank 规则

ARPD 和 Rank 必须按 no-FIFO 方法集合重新计算。外部方法集合为：

```text
HGCR-PPO
MLP-Ranker
GreedyECT
Lookahead
MinLoad
```

可选弱基线：

```text
Random
SPT
LPT
```

主文中优先比较：

```text
HGCR-PPO
MLP-Ranker
GreedyECT
Lookahead
MinLoad
```

不要使用包含 FIFO 的 ARPD、Rank 或 best reference。

## 5. 图表使用规则

优先使用 `paper_zh/figures/main/` 和 `paper_zh/figures/appendix/` 中的最终图。

推荐主文图：

```text
Fig_2_training_convergence_small_no_fifo.png
Fig_2b_training_reward_convergence_small_no_fifo.png
Fig_3_beta_sensitivity_training_curves_no_fifo.png
Fig_4_action_ratio_evolution_no_fifo_label.png
Fig_5_case_performance_curves_no_fifo.png
Fig_6a_distribution_all_methods_no_fifo.png
Fig_8_scale_generalization_no_fifo.png
Fig_A1_dynamic_heatmap_3x3_no_fifo.png
gantt_case1_comparison_MLP_Ranker_vs_HGCR.png
```

推荐附录图：

```text
Fig_A2_beta_final_summary_no_fifo.png
Fig_A3_win_tie_loss_no_fifo.png
Fig_A4_arpd_rank_no_fifo.png
gantt_case1_comparison_GreedyECT_vs_HGCR.png
gantt_case1_comparison_Lookahead_vs_HGCR.png
gantt_case1_comparison_MinLoad_vs_HGCR.png
```

不推荐使用：

```text
Fig_2_training_convergence_medium_no_fifo.png
Fig_2_training_convergence_large_no_fifo.png
Fig_2b_training_reward_convergence_medium_no_fifo.png
Fig_2b_training_reward_convergence_large_no_fifo.png
Fig_6b_distribution_top_methods_zoom_no_fifo.png
任何含 FIFO 的图
任何含 unknown 的图
旧 v1/v2 图
```

## 6. 实验叙事口径

论文应强调：

- HGCR-PPO 通过动态选择多种规则动作，适应动态滚动调度环境；
- HGCR-PPO 相比 MLP-Ranker、GreedyECT、Lookahead、MinLoad 等 no-FIFO 基线具有更优或更稳定表现；
- HGCR-PPO 在 small / medium / large 多规模实验中均具有竞争性；
- small 规模训练收敛曲线最适合作为训练过程主图；
- medium / large 训练曲线不作为主文重点；
- 3×3 heatmap 用于说明不同 arrival/carryover 动态场景下的适应性；
- 甘特图用于说明 HGCR-PPO 可以缩短瓶颈尾部、降低 Cmax、提高利用率。

论文不得声称：

- HGCR-PPO 全面碾压所有方法；
- HGCR-PPO 在所有指标上绝对最优；
- HGCR-PPO 显著优于 FIFO；
- FIFO 是本文主要基线；
- 使用 unknown size 数据得到结论；
- 使用未提供数据支撑的数值结论。

## 7. 写作风格

中文小论文风格，要求：

- 学术、克制、逻辑清晰；
- 不夸大贡献；
- 先讲问题，再讲方法，再讲实验；
- 实验分析必须和图表/数据对应；
- 图注要说明图中指标、方法、场景和主要结论；
- 所有数值必须来自 `data_used/` 或 `tables/`；
- 如果找不到具体数值，不要编造，可以写趋势性描述；
- 先写 Markdown 初稿，后续再转 Word 或 LaTeX。

## 8. 推荐论文结构

```text
题目
摘要
关键词

1 引言
2 问题描述与数学模型
3 HGCR-PPO 动态滚动调度算法
4 实验设计
5 实验结果与分析
6 结论
参考文献
```

## 9. 当前阶段任务建议

第一步：读取 `notes/`、`figures/`、`tables/`、`data_used/`，生成：

```text
paper_zh/notes/available_assets.md
paper_zh/outline.md
```

第二步：基于大纲写：

```text
paper_zh/paper_draft_zh.md
```

第三步：再逐章修改。

任何时候不要脱离最终 no-FIFO、no-unknown 数据和图表。
