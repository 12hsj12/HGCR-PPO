# 可用论文资产审计

生成时间：2026-06-17  
工作范围：`E:\article\paper_zh`

## 1. 已读取的关键约束

- `AGENTS.md`：最高优先级写作约束。外部对比不得使用 FIFO；内部动作统一写作“到达顺序规则（Arrival-order rule）”。
- `notes/HGCR_PPO_stage_summary_and_ablation_plan.md`：阶段 A-G 的实验进展、最终 no-FIFO 口径和消融安排。
- `notes/problem_modeling_final.docx`：问题描述与数学建模文件。其核心设定为“单工艺类型需求 + 非等效并行机 + 任务拆分 + 动态滚动调度”。

## 2. 数学建模文件

可用文件：

- `notes/problem_modeling_final.docx`

可支撑内容：

- 钢铁加工中心 MTO 场景；
- 订单拆解为原料批次；
- 每个原料批次只对应纵剪、横切、复合剪之一；
- 不同工艺类型之间不存在固定先后顺序；
- 每类工艺内部存在多条非等效并行产线；
- 原料批次可在所属工艺内部按比例拆分；
- 动态滚动调度同时处理结转批次与新到达批次；
- 优化目标为滚动全过程实际最大完工时间 `Cmax_roll` 或最终 `Cmax`。

写作风险：

- Word 标题仍出现“混合流水车间调度”。正文写作时应避免将本文问题写成传统多阶段顺序流水车间。
- 数学公式本体在提取文本中未完整显示，下一轮写第 2 章时应回到 Word 文件核对符号表和公式编号。

## 3. 主文候选图

位于 `figures/main/`。

推荐进入主文：

| 文件 | 建议编号 | 用途 |
|---|---:|---|
| `Fig_1_problem_scenario_rolling_scheduling.png` | 图1 | 钢铁加工中心动态滚动调度问题场景示意图 |
| `Fig_3_HGCR_PPO_framework_no_fifo.png` | 图3 | 第3章 HGCR-PPO 算法总体框架图；用于说明动态滚动调度环境、高层规则选择智能体、PPO训练更新机制和在线滚动应用流程。当前 `figures/main/` 中已存在该文件，本轮仅更新引用和资产登记，未执行文件重命名 |
| `Fig_2_training_convergence_small_no_fifo.png` | 图2(a) | small 规模训练 Cmax 收敛 |
| `Fig_2b_training_reward_convergence_small_no_fifo.png` | 图2(b) | small 规模训练 reward 收敛 |
| `Fig_3_beta_sensitivity_training_curves_no_fifo.png` | 图4 | `reward_beta` 敏感性分析 |
| `Fig_4_action_ratio_evolution_no_fifo_label.png` | 图5 | HGCR-PPO 内部规则动作选择演化 |
| `Fig_5_case_performance_curves_no_fifo.png` | 图6 | 多 case Cmax 性能曲线 |
| `Fig_6a_distribution_all_methods_no_fifo.png` | 图7 | no-FIFO 方法集合的 ARPD 或性能分布 |
| `Fig_8_scale_generalization_no_fifo.png` | 图8 | small / medium / large 多规模泛化 |
| `Fig_A1_dynamic_heatmap_3x3_no_fifo.png` | 图9 或附录图A1 | arrival intensity 与 carryover ratio 的动态场景 heatmap |
| `gantt_case1_comparison_MLP_Ranker_vs_HGCR.png` | 图10 或机制分析图 | 代表性实例中 HGCR-PPO 与 MLP-Ranker 调度结果对比 |

可辅助使用：

- `gantt_case1_HGCR_PPO.png`
- `gantt_case1_MLP_Ranker.png`
- `gantt_case1_caption.txt`
- `gantt_case1_metadata.json`
- 各主图对应 PDF 版本，可用于后续 Word/LaTeX 高质量插图。

## 4. 附录候选图

位于 `figures/appendix/`。

建议只进附录：

| 文件 | 用途 |
|---|---|
| `Fig_A2_beta_final_summary_no_fifo.png` | `reward_beta` 最终结果汇总 |
| `Fig_A3_win_tie_loss_no_fifo.png` | no-FIFO 方法集合下 Win/Tie/Loss 辅助分析 |
| `Fig_A4_arpd_rank_no_fifo.png` | no-FIFO 方法集合下 ARPD 与 Rank 附录图 |
| `gantt_case1_comparison_GreedyECT_vs_HGCR/gantt_case1_comparison_GreedyECT_vs_HGCR.png` | 与 GreedyECT 的代表性甘特图对比 |
| `gantt_case1_comparison_Lookahead_vs_HGCR/gantt_case1_comparison_Lookahead_vs_HGCR.png` | 与 Lookahead 的代表性甘特图对比 |
| `gantt_case1_comparison_MinLoad_vs_HGCR/gantt_case1_comparison_MinLoad_vs_HGCR.png` | 与 MinLoad 的代表性甘特图对比 |

## 5. 当前不建议使用的图

未在当前目录中发现但仍需避免的图：

- `Fig_2_training_convergence_medium_no_fifo.png`
- `Fig_2_training_convergence_large_no_fifo.png`
- `Fig_2b_training_reward_convergence_medium_no_fifo.png`
- `Fig_2b_training_reward_convergence_large_no_fifo.png`
- `Fig_6b_distribution_top_methods_zoom_no_fifo.png`
- 任何文件名或图例含 FIFO 的图；
- 任何含 `unknown` size 的图；
- v1/v2 旧图。

## 6. 可用数据文件

位于 `data_used/`。

| 文件 | 行数 | 方法集合 / 用途 | FIFO 风险 | unknown 风险 |
|---|---:|---|---|---|
| `stage_G_method_comparison_summary_v3_no_fifo.csv` | 120 | HGCR-PPO、MLP-Ranker、GreedyECT、Lookahead、MinLoad，以及弱基线 Random、SPT、LPT | 无结果行风险 | 无 |
| `stage_G_arpd_summary_v3_no_fifo.csv` | 75 | 核心 no-FIFO 方法集合的 ARPD 与 Rank | 无 | 无 |
| `stage_G_scale_summary_v3_no_fifo.csv` | 20 | small / medium / large / all 规模汇总 | 无 | 无 |
| `stage_G_significance_tests_v3_no_fifo.csv` | 4 | HGCR-PPO 对 MLP-Ranker、GreedyECT、Lookahead、MinLoad 的 Wilcoxon 检验 | 无 | 无 |
| `stage_G_case_curve_detail_v3_no_fifo.csv` | 10000 | case 级曲线与实例级差异 | 无 | 无 |
| `stage_G_case_mapping_v3_no_fifo.csv` | 1250 | case 到实例映射 | 无 | 无 |
| `stage_G_data_audit_v3_no_fifo.csv` | 13 | 数据清洗审计 | 备注中出现过滤说明 | 无 |
| `Fig_A4_significance_table_no_fifo.csv` | 4 | 附录显著性表 | 无 | 无 |

注意：

- `stage_G_data_audit_v3_no_fifo.csv` 中出现 `methods=FIFO`，语义是“被排除方法”。该文件可用于说明清洗过程，但不得作为外部基线结果引用。
- `stage_G_scale_summary_v3_no_fifo.csv` 中 `size=all` 可使用；审计文件显示 unknown 或 invalid size 排除数为 0，且最终 size 只包含 small / medium / large。

## 7. 可用表格

位于 `tables/mian/`。目录名疑似应为 `main`，但本轮不改动目录。

| 文件 | 对应数据 | 用途 |
|---|---|---|
| `Table_1_method_comparison_summary_no_fifo.csv` | `stage_G_method_comparison_summary_v3_no_fifo.csv` | 主方法比较表 |
| `Table_2_scale_summary_no_fifo.csv` | `stage_G_scale_summary_v3_no_fifo.csv` | 多规模泛化汇总表 |
| `Table_3_arpd_summary_no_fifo.csv` | `stage_G_arpd_summary_v3_no_fifo.csv` | ARPD 与 Rank 场景汇总表 |

## 8. 参考文献文件

当前未发现 `refs/` 目录。

写作影响：

- 下一轮不能编造参考文献；
- 引言和相关工作可先保留引用占位；
- 若需要正式参考文献，应先由用户提供文献列表、BibTeX、EndNote、RIS 或指定检索范围。

## 9. FIFO 与 unknown 风险结论

FIFO 风险：

- 结果数据、主表、附录表和图文件名均为 no-FIFO 口径；
- `stage_G_data_audit_v3_no_fifo.csv` 的备注字段出现被排除方法说明，这是清洗审计信息；
- 论文正文中不得把 FIFO 作为外部基线，只可在内部动作空间中写“到达顺序规则（Arrival-order rule）”。

unknown size 风险：

- 当前审计未发现 `size=unknown` 结果行；
- `all` 统计应解释为 small、medium、large 合并统计，不包含 unknown。

## 10. 建议主文资产组合

主文建议采用：

1. 图1 问题场景图；
2. 图2(a)(b) small 训练收敛；
3. 图3 HGCR-PPO 算法总体框架；
4. 图4 `reward_beta` 敏感性；
5. 图5 动作选择演化；
6. 图6 多 case 性能曲线；
7. 图7 ARPD 分布；
8. 图8 多规模泛化；
9. 图9 动态场景 heatmap；
10. 图10 与 MLP-Ranker 的代表性甘特图；
10. 表1 方法比较汇总；
11. 表2 多规模汇总；
12. 表3 ARPD 与 Rank 汇总。
