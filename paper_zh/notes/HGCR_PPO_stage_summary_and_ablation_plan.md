# HGCR-PPO 项目阶段成果、实验进展与消融安排汇总

本文档用于放入 `paper_zh/notes/`，供 Codex 撰写中文小论文初稿时参考。  
当前论文写作口径：**外部对比不写 FIFO；内部原 FIFO 动作统一称为 Arrival-order rule / 到达顺序规则。**

---

## 1. 论文研究对象与问题设定

本文研究钢铁加工中心 MTO 场景下的动态滚动调度问题。客户订单到达后被拆解为原料批次，每个原料批次只对应一种加工工艺需求，包括纵剪、横切、复合剪之一。需要特别注意：本文问题不是传统“纵剪 → 横切 → 复合剪”的多阶段顺序加工问题，而是每个批次只进入其所属的单一工艺类型。

每类工艺内部由多条非等效并行产线组成，不同产线具有不同加工能力、加工时间或适用批次范围。批次可以在所属工艺内部按比例拆分至多条合格产线。动态滚动调度场景中，每个滚动周期需要同时考虑上一周期未完成的结转批次和当前周期新到达批次，并根据当前机器状态和任务状态重新生成调度方案。核心优化目标为最小化最大完工时间 Cmax，同时关注机器利用率、平均等待时间、负载均衡等辅助指标。

---

## 2. 算法总体定位

本文最终算法名称为 **HGCR-PPO**。

HGCR-PPO 不是直接端到端生成复杂的 job-machine-split 联合调度动作，而是在动态滚动环境中使用 PPO 学习规则选择策略。也就是说，PPO 的动作不是具体调度操作，而是从候选规则库中选择当前决策点更合适的规则。

当前 HGCR-PPO 内部动作空间包括：

1. **Arrival-order rule / 到达顺序规则**：原代码中按到达顺序或先来先服务逻辑的规则。论文中不得写作 FIFO，也不得作为外部基线讨论；
2. **GreedyECT rule / 贪婪最早完工规则**：优先考虑候选动作下的最早完成时间；
3. **Lookahead rule / 前瞻规则**：引入短期前瞻评价，避免仅凭局部最早完成时间决策；
4. **MLP-Ranker rule / 学习排序规则**：使用阶段 C 中训练得到的 MLP 排序器作为规则动作之一。

HGCR-PPO 的主要思想是：在动态滚动场景下，不同规则在不同到达强度、结转比例和任务规模下表现不同，单一固定规则难以稳定适应所有场景。HGCR-PPO 通过 PPO 学习不同场景下的规则组合与切换策略，以获得更稳定的调度质量。

---

## 3. FIFO 处理口径

本论文写作中，外部对比不讨论 FIFO。具体要求：

- 外部基线表中不出现 FIFO；
- 外部图中不出现 FIFO；
- 不做 HGCR-PPO vs FIFO 显著性检验；
- 不以 FIFO 作为 ARPD 或 Rank 的 reference；
- 不写“HGCR-PPO 优于 FIFO”或“FIFO 是强基线”等内容；
- 原代码中作为内部动作的 FIFO 逻辑统一改写为 **Arrival-order rule / 到达顺序规则**；
- 内部动作图可以出现 Arrival-order rule，但不能出现 FIFO 字样。

最终外部对比方法集合为：

- HGCR-PPO；
- MLP-Ranker；
- GreedyECT；
- Lookahead；
- MinLoad。

弱基线 Random、SPT、LPT 可作为辅助表格或附录参考，但不作为核心叙事对象。

---

## 4. 阶段 A：基础启发式与拆分价值验证

### 4.1 阶段目标

阶段 A 的目标是建立基础调度环境、验证任务拆分机制、形成可用的启发式基线，并确认问题中的主要矛盾。

### 4.2 主要内容

阶段 A 完成基础启发式评估，包括 Random、FIFO、SPT、LPT、GreedyECT 等规则。注意，FIFO 后续不进入论文外部对比，但阶段 A 中曾作为调试和强参照存在。

阶段 A 同时完成任务拆分效果检查，验证批次在所属工艺内部拆分到多条合格产线时是否能够改善 Cmax 和资源利用。该阶段还建立 schedule validation，用于检查调度结果是否合法。

### 4.3 主要结果文件

```text
data/results/stage_A/stage_A_baselines.csv
data/results/stage_A/stage_A_summary.csv
data/results/stage_A/split_effect_summary.csv
data/results/stage_A/stage_A_report.md
```

### 4.4 阶段结论

阶段 A 表明，单纯使用基础启发式规则可以得到可行调度方案，但不同启发式规则在不同场景下表现差异明显。任务拆分具有一定价值，但问题的关键不仅在于是否拆分，还在于动态场景下如何选择合适的任务排序与分配规则。因此后续阶段转向候选集构造、学习排序器和强化学习规则选择。

---

## 5. 阶段 B：候选集构造与 Oracle Debug

### 5.1 阶段目标

阶段 B 的目标是构造合理的候选动作集合，验证在候选集中是否存在优于固定规则的潜在动作，从而为后续学习模型提供有效动作空间。

### 5.2 主要内容

阶段 B 引入 HybridTopK 候选集机制。候选集强制保留多种代表性候选规则，使候选集中既包含稳定规则，也包含局部优化规则和前瞻规则。

阶段 B 还进行 Oracle Debug，即在每个决策点假设可以选择当前候选集中最优动作，从而评估候选集本身的潜力。

### 5.3 主要结果文件

```text
data/results/stage_B/candidate_ablation_all.csv
data/results/stage_B/candidate_ablation_summary_all.csv
```

### 5.4 阶段结论

Oracle Debug 显示，在 small、medium、large 不同规模下，候选集中确实存在优于固定规则的动作。这说明候选集设计有效，后续学习策略有学习空间。阶段 B 最终确定 `top_k=5` 作为主配置，`top_k=3` 可作为候选集规模敏感性分析，`top_k=8` 暂不作为主线。

---

## 6. 阶段 C：MLP-BC 与 MLP-Ranker

### 6.1 阶段目标

阶段 C 的目标是训练静态学习排序器，作为学习型基线和 HGCR-PPO 的内部动作之一。

### 6.2 主要内容

阶段 C 测试了 MLP-BC、MLP-Ranker soft_ce、MLP-Ranker pairwise、safe fallback 版本。最终，MLP-Ranker soft_ce 是较有价值的学习型排序器，并作为 HGCR-PPO 内部动作空间中的 MLP-Ranker rule。

### 6.3 主要结果文件

```text
data/results/stage_C/ranker_eval_all.csv
data/results/stage_C/ranker_eval_summary_all.csv
data/results/stage_C/ranker_eval_summary_clean.csv
```

模型文件包括：

```text
checkpoints/stage_C/mlp_bc/small_topk5/best.pt
checkpoints/stage_C/mlp_bc/medium_topk5/best.pt
checkpoints/stage_C/mlp_ranker/small_topk5_soft_ce/best.pt
checkpoints/stage_C/mlp_ranker/small_topk5_pairwise/best.pt
checkpoints/stage_C/mlp_ranker/medium_topk5_soft_ce/best.pt
checkpoints/stage_C/mlp_ranker/medium_topk5_pairwise_latest/best.pt
```

### 6.4 阶段结论

MLP-Ranker 在 small 场景下具有一定优势，但在 medium 场景下不稳定。这说明单一静态学习排序器难以适应动态滚动扰动环境。该结论为后续使用 PPO 动态选择规则提供了动机。

---

## 7. 阶段 D：GNN-Ranker 尝试

### 7.1 阶段目标

阶段 D 尝试使用 GNN-Ranker 进一步建模任务与机器之间的结构关系，期望提升排序能力。

### 7.2 主要内容

测试了 GNN-Ranker v1、v2 edge-fusion、v2 no-fusion、residual 等版本。

### 7.3 主要结果文件

```text
data/results/stage_D/gnn_ranker_eval_all.csv
data/results/stage_D/gnn_ranker_eval_summary_all.csv
```

### 7.4 阶段结论

GNN-Ranker 某些版本能够优于部分基础规则，但整体未超过 MLP-Ranker。考虑到 GNN 训练复杂度较高、收益有限，因此阶段 D 未作为最终论文主线，而是作为方法探索阶段保留。

---

## 8. 阶段 F：静态 / 半静态 PPO 探索

### 8.1 阶段目标

阶段 F 评估 PPO 在静态或半静态固定测试集中的表现，判断其是否适合作为主性能来源。

### 8.2 主要内容

尝试了 Rule-Selector PPO、Ranker Fallback PPO、Delta-Rule PPO、Rule Library BC+PPO 等方法。阶段 F 的实验表明，PPO 可以学到一定策略，但在静态固定测试集上并不能稳定超过 MLP-Ranker。

### 8.3 代表性结果

small 场景近似结果：

```text
Oracle Debug ≈ 216.34
MLP-Ranker soft_ce ≈ 218.67
Rule-Selector PPO ≈ 219.66
Random ≈ 227.19
```

另有正式 run：

```text
HGCR_small_train_k5_e300_s0_spfd_20260608-105033_837ed80e
```

该 run 显示 best checkpoint 等于 baseline，last checkpoint 退化。因此阶段 F 的结论是：静态/半静态 PPO 不应作为论文主线，后续应转向动态滚动场景。

---

## 9. 阶段 G：动态滚动场景主线

### 9.1 阶段目标

阶段 G 是本文最终主线。目标是在动态滚动调度场景下验证 HGCR-PPO 的有效性，并与 MLP-Ranker、GreedyECT、Lookahead、MinLoad 等 no-FIFO 基线进行比较。

### 9.2 阶段 G 主配置

```text
size = small / medium / large
top_k = 5
episodes = 5000
reward_mode = util_plus_cmax
baseline_method = fifo   # 代码内部使用，不作为论文外部基线
reward_beta = 5.0
eval_interval = 50
disable_early_stop = True
```

注意：`baseline_method=fifo` 是训练代码内部使用的历史参数，不意味着论文外部对比包含 FIFO。论文中禁止将 FIFO 作为外部基线讨论。

### 9.3 reward 设计

阶段 G 的 reward 使用 `util_plus_cmax`。其基本思想是 step reward 关注滚动过程中的机器利用率变化，final reward 关注最终 Cmax 相对参考调度的改善，`reward_beta` 控制最终 Cmax 改善信号的权重。

### 9.4 主要结果文件

最终论文写作应优先使用 no-FIFO v3 refined 文件：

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

这些文件应放入：

```text
paper_zh/data_used/
```

---

## 10. 当前最终图表资产

### 10.1 推荐主文图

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

### 10.2 推荐附录图

```text
Fig_A2_beta_final_summary_no_fifo.png
Fig_A3_win_tie_loss_no_fifo.png
Fig_A4_arpd_rank_no_fifo.png
gantt_case1_comparison_GreedyECT_vs_HGCR.png
gantt_case1_comparison_Lookahead_vs_HGCR.png
gantt_case1_comparison_MinLoad_vs_HGCR.png
```

### 10.3 不推荐使用的图

```text
Fig_2_training_convergence_medium_no_fifo.png
Fig_2_training_convergence_large_no_fifo.png
Fig_2b_training_reward_convergence_medium_no_fifo.png
Fig_2b_training_reward_convergence_large_no_fifo.png
Fig_6b_distribution_top_methods_zoom_no_fifo.png
任何含 FIFO 的图
任何含 unknown size 的图
旧 v1/v2 图
```

---

## 11. 消融实验安排

### 11.1 已完成或已有数据支持的消融

#### 1. reward_beta 敏感性分析

目的：验证 final Cmax reward scaling 对 PPO 训练效果的影响。

已考虑 beta：

```text
0.01
0.1
1.0
2.0
5.0
```

对应图：

```text
Fig_3_beta_sensitivity_training_curves_no_fifo.png
Fig_A2_beta_final_summary_no_fifo.png
```

#### 2. 动作选择演化分析

目的：验证 HGCR-PPO 不是固定选择单一规则，而是在训练过程中形成规则组合策略。

对应图：

```text
Fig_4_action_ratio_evolution_no_fifo_label.png
```

#### 3. 多规模泛化分析

目的：验证 HGCR-PPO 在 small、medium、large 不同规模下的表现。

对应图：

```text
Fig_8_scale_generalization_no_fifo.png
```

#### 4. 动态场景敏感性分析

目的：验证不同 arrival intensity 与 carryover ratio 下 HGCR-PPO 的适应性。

对应图：

```text
Fig_A1_dynamic_heatmap_3x3_no_fifo.png
```

#### 5. 实例级性能分布分析

目的：验证 HGCR-PPO 的优势不是单个实例造成，而是在多个 case 上整体稳定。

对应图：

```text
Fig_5_case_performance_curves_no_fifo.png
Fig_6a_distribution_all_methods_no_fifo.png
Fig_A3_win_tie_loss_no_fifo.png
```

#### 6. 甘特图机制分析

目的：从具体调度案例解释 HGCR-PPO 为什么能够降低 Cmax。

对应图：

```text
gantt_case1_comparison_MLP_Ranker_vs_HGCR.png
gantt_case1_comparison_GreedyECT_vs_HGCR.png
```

---

## 12. 后续可选补充消融

### 12.1 移除某一内部动作的消融

候选消融：

```text
w/o Arrival-order rule
w/o GreedyECT rule
w/o Lookahead rule
w/o MLP-Ranker rule
```

该消融目前可作为未来扩展，不建议在当前已有结果不足时硬写。

### 12.2 reward 组成消融

候选对比：

```text
util_only
cmax_only
util_plus_cmax
```

当前可作为未来扩展，不作为已有结果强行写入。

### 12.3 top_k 候选集规模消融

候选：

```text
top_k = 3
top_k = 5
top_k = 8
```

当前建议只简述阶段 B 支持 `top_k=5` 是合理主配置，不展开大量 top_k 消融。

---

## 13. 小论文写作建议

建议中文小论文初稿按照以下逻辑组织：

### 摘要

包含问题背景、动态滚动调度难点、HGCR-PPO 方法、no-FIFO 基线对比结果、多规模与多场景验证。

### 1 引言

重点写钢铁加工中心 MTO 动态调度的重要性、非等效并行机、任务拆分、滚动到达带来的复杂性、固定启发式或静态学习排序器的局限以及本文方法。

### 2 问题描述与数学模型

可以参考数学建模 Word 文件，不要重写问题设定为传统多阶段流水车间。

### 3 HGCR-PPO 方法

重点写动态滚动决策框架、状态、动作、奖励、内部规则动作、PPO 训练流程。

### 4 实验设计

重点写数据规模 small / medium / large、arrival intensity、carryover ratio、对比方法、指标、no-FIFO 外部基线集合、unknown size 已过滤。

### 5 实验结果与分析

建议按以下小节：

1. 训练收敛分析；
2. reward_beta 敏感性分析；
3. 动作选择演化分析；
4. 多 case 性能对比；
5. ARPD 分布与多规模泛化；
6. 动态场景 heatmap；
7. 甘特图机制分析。

### 6 结论

总结 HGCR-PPO 的优势、动态规则选择的有效性，并说明后续可扩展更丰富消融、真实工业数据和更大规模场景。

---

## 14. Codex 写作注意事项

Codex 写论文时必须遵守：

1. 不把 FIFO 写成外部基线；
2. 不使用 unknown size 数据；
3. 不引用失败图；
4. 不虚构数值；
5. 不夸大结论；
6. 所有图表说明必须和最终文件对应；
7. 数学模型必须与“单工艺类型需求 + 非等效并行机 + 任务拆分 + 滚动调度”一致；
8. 先生成大纲，再逐章写；
9. 所有版本保存在 `paper_zh/versions/`；
10. 主文件为 `paper_zh/paper_draft_zh.md`。
