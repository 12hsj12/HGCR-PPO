# 消融实验资产盘点与写作安排

生成时间：2026-06-23

## 1. 本次读取与边界

已读取文件：

- `AGENTS.md`
- `outline.md`
- `paper_draft_zh.md`
- `notes/available_assets.md`
- `notes/figure_interpretation.md`
- `notes/table_interpretation.md`
- `notes/HGCR_PPO_stage_summary_and_ablation_plan.md`
- `data_used/` 下所有 `*_no_fifo.csv`

本次仅盘点论文资产和 notes。未修改算法代码，未运行训练、评估、汇总或绘图命令，未生成实验结果。

## 2. 数据口径核对

当前 `data_used/` 中可用 no-FIFO CSV：

| 文件 | 行数 | 可支撑内容 | FIFO / unknown 口径 |
|---|---:|---|---|
| `stage_G_method_comparison_summary_v3_no_fifo.csv` | 120 | 方法比较、`reward_beta` 敏感性局部数据、辅助指标 | 方法列无 FIFO；size 无 unknown |
| `stage_G_arpd_summary_v3_no_fifo.csv` | 75 | 核心方法 ARPD / Rank、`reward_beta` 敏感性局部数据 | 方法列无 FIFO；size 无 unknown |
| `stage_G_scale_summary_v3_no_fifo.csv` | 20 | small / medium / large / all 多规模泛化 | 方法列无 FIFO；`all` 为三种有效规模合并 |
| `stage_G_significance_tests_v3_no_fifo.csv` | 4 | HGCR-PPO 与核心方法的 Wilcoxon 检验 | 无 FIFO 比较；无 unknown |
| `Fig_A4_significance_table_no_fifo.csv` | 4 | 附录显著性表 | 无 FIFO 比较；无 unknown |
| `stage_G_case_curve_detail_v3_no_fifo.csv` | 10000 | case 级曲线、实例级差异、方法对比 | 方法列无 FIFO；size 无 unknown |
| `stage_G_case_mapping_v3_no_fifo.csv` | 1250 | case 到实例映射 | size 无 unknown |
| `stage_G_data_audit_v3_no_fifo.csv` | 13 | 数据清洗审计 | 包含 FIFO/unknown 的过滤说明，不作为结果引用 |

说明：部分文件名、字段名或审计备注包含 `no_fifo`、`methods=FIFO` 或 `unknown_or_invalid_size`，其语义是过滤口径或排除说明，不是可写作外部基线或结果行。

## 3. 分类原则

| 类型 | 判定标准 | 本文写作口径 |
|---|---|---|
| 严格消融 | 移除或替换 HGCR-PPO 内部模块，并在相同任务集合上重新评价 | 当前缺少完整清洗资产，不能强写 |
| 敏感性分析 | 改变超参数或实验条件，观察性能变化 | `reward_beta` 可写；`top_k` 目前不足 |
| 策略行为分析 | 分析训练中动作比例、规则选择行为或案例机制 | 动作比例图和甘特图可写，但不称为严格消融 |
| 泛化实验 | 跨规模或跨动态场景评价方法稳定性 | 多规模和动态场景 heatmap 可写，但不称为消融 |

## 4. 资产盘点与写作安排

| 类别 | 是否已有数据 | 是否已有图 | 对应文件名 | 是否可写入正文 | 建议位置 | 附录 / 实现说明 | 是否可称严格消融 |
|---|---|---|---|---|---|---|---|
| `reward_beta` 敏感性 | 有 | 有 | 数据：`stage_G_method_comparison_summary_v3_no_fifo.csv`、`stage_G_arpd_summary_v3_no_fifo.csv`；图：`figures/main/Fig_3_beta_sensitivity_training_curves_no_fifo.png`、`figures/appendix/Fig_A2_beta_final_summary_no_fifo.png` | 可写正文 | 第5.2节“奖励权重敏感性分析” | `Fig_A2_beta_final_summary_no_fifo.png` 建议放附录 | 不能称严格消融；应称敏感性分析 |
| `top_k` 候选集规模 | 当前 `data_used/` 无清洗 CSV | 当前未发现 no-FIFO 图 | note 中仅记录历史阶段 B 文件：`data/results/stage_B/candidate_ablation_all.csv`、`candidate_ablation_summary_all.csv`；当前不在 `data_used/` | 不建议写结果 | 第3.5节或第4.4节可一句话说明 `top_k=5` 为主配置 | 只能作为实现/复现说明或未来补充 | 不能称严格消融；当前数据不足，不能写成已完成结果 |
| 动作比例演化 / 策略行为 | 未发现配套 CSV；有图件解读 | 有 | 图：`figures/main/Fig_4_action_ratio_evolution_no_fifo_label.png` | 可写正文 | 第5.3节“动态规则选择行为分析” | 可补充说明内部动作命名；不需要放附录 | 不能称严格消融；应称策略行为分析 |
| MLP-Ranker 与规则方法的组件贡献对比 | 有方法级数据 | 有 | 数据：`stage_G_method_comparison_summary_v3_no_fifo.csv`、`stage_G_arpd_summary_v3_no_fifo.csv`、`stage_G_significance_tests_v3_no_fifo.csv`、`stage_G_case_curve_detail_v3_no_fifo.csv`；图：`Fig_5_case_performance_curves_no_fifo.png`、`Fig_6a_distribution_all_methods_no_fifo.png`、`gantt_case1_comparison_MLP_Ranker_vs_HGCR.png`；附录图：GreedyECT / Lookahead / MinLoad 甘特图 | 可写正文，但按“方法对比 / 机制分析”写 | 第5.4、5.5、5.8节 | 与 GreedyECT、Lookahead、MinLoad 的甘特图建议放附录 | 不能称严格消融；没有 `w/o MLP-Ranker rule` 内部动作移除实验 |
| 多规模 scale/generalization | 有 | 有 | 数据：`stage_G_scale_summary_v3_no_fifo.csv`；图：`figures/main/Fig_8_scale_generalization_no_fifo.png` | 可写正文 | 第5.6节“多规模泛化分析” | 不建议归入附录，属于主实验泛化证据 | 不是消融；应称泛化实验 |
| 动态场景 arrival / carryover heatmap | 有间接汇总和图 | 有 | 数据：`stage_G_method_comparison_summary_v3_no_fifo.csv`、`stage_G_arpd_summary_v3_no_fifo.csv`；图：`figures/main/Fig_A1_dynamic_heatmap_3x3_no_fifo.png` | 可写正文或附录 | 第5.7节“动态场景适应性分析” | 若版面紧张，可放附录图A1 | 不是消融；应称动态场景敏感性 / 适应性分析 |
| reward 组成消融 | 无 | 无 | 未发现 `util_only`、`cmax_only`、`util_plus_cmax` 对比数据或图 | 不能写已有结果 | 仅可在第6.2节列为后续工作 | 后续实验计划 | 不能称已完成严格消融 |
| 移除内部动作消融 | 无 | 无 | 未发现 `w/o Arrival-order rule`、`w/o GreedyECT rule`、`w/o Lookahead rule`、`w/o MLP-Ranker rule` 数据或图 | 不能写已有结果 | 仅可在第6.2节列为后续工作 | 后续实验计划 | 当前不能称严格消融 |

## 5. 可写入正文的内容

1. `reward_beta` 敏感性分析：可进入第5.2节。写法应强调不同 `reward_beta` 对训练曲线和最终表现有影响，主配置采用 `reward_beta=5.0`；不得写成普适最优，也不得写成 reward 组成消融。
2. 动作比例演化：可进入第5.3节。写法应强调策略行为和内部规则选择变化；Arrival-order rule 只作为内部到达顺序规则。
3. MLP-Ranker 与规则方法对比：可进入第5.4、5.5和5.8节。写法应作为外部方法比较、实例级机制分析和组件角色解释；不能写成移除内部 MLP-Ranker rule 的严格消融。
4. 多规模泛化：可进入第5.6节。写法应称“泛化分析”，不称消融。
5. 动态场景 heatmap：可进入第5.7节，或在篇幅不足时放附录。

## 6. 建议放附录或实现说明的内容

1. `Fig_A2_beta_final_summary_no_fifo.png`：建议作为 `reward_beta` 敏感性附录补充。
2. `Fig_A3_win_tie_loss_no_fifo.png` 和 `Fig_A4_arpd_rank_no_fifo.png`：建议作为 ARPD / Rank 分布和 Win/Tie/Loss 的附录补充。
3. GreedyECT、Lookahead、MinLoad 对比甘特图：建议放附录，用于补充代表性案例，不作为总体证明。
4. `top_k=5`：当前只建议在第3.5节或第4.4节作为实现配置说明。若要写成消融，需要将阶段 B 的候选集规模结果清洗后放入 `data_used/` 并配套图表。

## 7. 当前数据不足，不能写成已有结果的内容

1. `top_k=3/5/8` 候选集规模消融：当前缺少 `data_used/` 内的 no-FIFO、no-unknown 数据和正式图。
2. reward 组成消融：当前缺少 `util_only`、`cmax_only` 与 `util_plus_cmax` 的同口径对比数据。
3. 移除内部动作消融：当前缺少 `w/o Arrival-order rule`、`w/o GreedyECT rule`、`w/o Lookahead rule`、`w/o MLP-Ranker rule` 的同口径评价。
4. MLP-Ranker 内部组件贡献：现有外部 MLP-Ranker 方法对比不能替代内部 MLP-Ranker rule 移除实验。

## 8. 写作提醒

- 正文外部对比不得出现 FIFO。
- 数据和图表必须使用 no-FIFO、no-unknown 资产。
- `stage_G_data_audit_v3_no_fifo.csv` 中的 FIFO/unknown 字样只能用于说明过滤过程，不得作为实验结果。
- 不编造缺失数据、显著性结论、manifest 来源或参考文献。
- “严格消融”“敏感性分析”“策略行为分析”“泛化实验”四类术语在正文中应分开使用。

