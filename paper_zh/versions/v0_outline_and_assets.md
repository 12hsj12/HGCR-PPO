# v0 资产审计、大纲与写作计划快照

生成时间：2026-06-17  
工作目录：`E:\article\paper_zh`

本文件合并记录本轮资产审计、大纲和写作计划，供后续版本追溯。

## 1. 资产审计摘要

已读取关键文件：

- `AGENTS.md`
- `notes/HGCR_PPO_stage_summary_and_ablation_plan.md`
- `notes/problem_modeling_final.docx`

数学建模文件：

- 已发现 `notes/problem_modeling_final.docx`；
- 该文件支持“单工艺类型需求 + 非等效并行机 + 任务拆分 + 动态滚动调度”设定；
- 下一轮写第 2 章时需回到 Word 核对公式、符号表和编号。

主文图：

- `Fig_1_problem_scenario_rolling_scheduling.png`
- `Fig_2_training_convergence_small_no_fifo.png`
- `Fig_2b_training_reward_convergence_small_no_fifo.png`
- `Fig_3_beta_sensitivity_training_curves_no_fifo.png`
- `Fig_4_action_ratio_evolution_no_fifo_label.png`
- `Fig_5_case_performance_curves_no_fifo.png`
- `Fig_6a_distribution_all_methods_no_fifo.png`
- `Fig_8_scale_generalization_no_fifo.png`
- `Fig_A1_dynamic_heatmap_3x3_no_fifo.png`
- `gantt_case1_comparison_MLP_Ranker_vs_HGCR.png`

附录图：

- `Fig_A2_beta_final_summary_no_fifo.png`
- `Fig_A3_win_tie_loss_no_fifo.png`
- `Fig_A4_arpd_rank_no_fifo.png`
- `gantt_case1_comparison_GreedyECT_vs_HGCR.png`
- `gantt_case1_comparison_Lookahead_vs_HGCR.png`
- `gantt_case1_comparison_MinLoad_vs_HGCR.png`

数据文件：

- `stage_G_method_comparison_summary_v3_no_fifo.csv`
- `stage_G_arpd_summary_v3_no_fifo.csv`
- `stage_G_scale_summary_v3_no_fifo.csv`
- `stage_G_significance_tests_v3_no_fifo.csv`
- `stage_G_case_curve_detail_v3_no_fifo.csv`
- `stage_G_case_mapping_v3_no_fifo.csv`
- `stage_G_data_audit_v3_no_fifo.csv`
- `Fig_A4_significance_table_no_fifo.csv`

表格文件：

- `tables/mian/Table_1_method_comparison_summary_no_fifo.csv`
- `tables/mian/Table_2_scale_summary_no_fifo.csv`
- `tables/mian/Table_3_arpd_summary_no_fifo.csv`

参考文献：

- 当前未发现 `refs/` 目录；
- 后续不得编造参考文献。

风险检查：

- 结果文件未发现 FIFO 结果行；
- `stage_G_data_audit_v3_no_fifo.csv` 备注中出现被排除方法说明，不能作为外部基线结果引用；
- 未发现 `size=unknown` 结果行；
- `all` 统计可解释为 small、medium、large 合并统计。

## 2. 核心数据摘要

总体 no-FIFO 汇总：

| 方法 | Cmax_mean | ARPD_mean | rank_mean | n_instances |
|---|---:|---:|---:|---:|
| HGCR-PPO | 257.332 | 0.849 | 1.788 | 1250 |
| MinLoad | 259.648 | 1.865 | 3.198 | 1250 |
| Lookahead | 262.585 | 3.317 | 3.314 | 1250 |
| GreedyECT | 264.441 | 4.192 | 2.460 | 1250 |
| MLP-Ranker | 273.597 | 8.501 | 4.240 | 1250 |

显著性检验：

- HGCR-PPO vs MLP-Ranker：mean_diff = -16.265，p = 2.425e-141；
- HGCR-PPO vs GreedyECT：mean_diff = -7.109，p = 1.271e-88；
- HGCR-PPO vs Lookahead：mean_diff = -5.253，p = 2.438e-70；
- HGCR-PPO vs MinLoad：mean_diff = -2.316，p = 4.170e-15。

边界：

- large 规模下 HGCR-PPO 的 Cmax_mean 和 ARPD_mean 较优，但 GreedyECT 的 rank_mean 更低；
- 因此正文应写“总体更优或更稳定”，不能写“所有规模、所有指标均最优”。

## 3. 大纲摘要

论文结构：

1. 引言；
2. 问题描述与数学模型；
3. HGCR-PPO 动态滚动调度算法；
4. 实验设计；
5. 实验结果与分析；
6. 结论；
7. 参考文献。

关键图表分配：

- 第 2 章：图1；
- 第 3 章：图4，必要时引用图2、图3；
- 第 4 章：表1、表2、表3和数据审计文件；
- 第 5 章：图2-图9、附录图A2-A4、显著性检验表；
- 第 6 章：概括引用表2、图7和图8。

明确避免：

- 外部对比中不出现 FIFO；
- 不使用 unknown size；
- 不把单个甘特图解释为总体证明；
- 不把问题写成传统多阶段顺序流水车间；
- 不写未完成的 GNN 或 Conservative PPO 为本文主方法。

## 4. 写作计划摘要

第一阶段：摘要、引言和问题描述。

- 输出：`versions/v1_intro_problem.md`
- 重点：锁定问题边界和读者入口。

第二阶段：数学模型和 HGCR-PPO 算法。

- 输出：`versions/v2_model_method.md`
- 重点：从 Word 转写模型，说明动态规则选择。

第三阶段：实验设计。

- 输出：`versions/v3_experiment_design.md`
- 重点：固定 no-FIFO、no-unknown 数据口径。

第四阶段：结果分析。

- 输出：`versions/v4_results_analysis.md`
- 重点：每个结果小节绑定图表证据。

第五阶段：统一润色。

- 输出：`versions/v5_full_draft_clean.md`
- 重点：术语一致、图表编号一致、结论克制。

## 5. 本轮生成文件索引

- `notes/available_assets.md`
- `notes/figure_interpretation.md`
- `notes/table_interpretation.md`
- `outline.md`
- `notes/writing_plan.md`
- `paper_draft_zh.md`
- `versions/v0_outline_and_assets.md`

