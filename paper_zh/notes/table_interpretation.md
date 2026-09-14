# 表格与 CSV 数据解释

本文件解释 `data_used/` 与 `tables/` 中 CSV 能支持的论文结论，并记录 FIFO / unknown 检查结果。

## 1. method comparison summary

文件：

- `data_used/stage_G_method_comparison_summary_v3_no_fifo.csv`
- `tables/mian/Table_1_method_comparison_summary_no_fifo.csv`

字段：

- `size`
- `arrival_intensity`
- `carryover_ratio`
- `reward_beta`
- `method`
- `Cmax_mean`
- `Cmax_std`
- `average_completion_time_mean`
- `average_waiting_time_mean`
- `machine_utilization_mean`
- `load_balance_std_mean`
- `runtime_seconds_mean`
- `valid_schedule_rate`
- `n_instances`

检查结果：

- 行数：120；
- 方法：HGCR-PPO、MLP-Ranker、GreedyECT、Lookahead、MinLoad、Random、SPT、LPT；
- size：small、medium、large；
- 未发现 FIFO 结果行；
- 未发现 unknown size。

可支持结论：

- HGCR-PPO 可与 MLP-Ranker、GreedyECT、Lookahead、MinLoad 进行核心 no-FIFO 对比；
- Random、SPT、LPT 可作为弱基线或附录参考，不建议作为主叙事重点；
- 可从 Cmax、平均完工时间、平均等待时间、机器利用率、负载均衡和运行时间多个指标描述方法差异；
- `valid_schedule_rate` 可用于说明调度结果合法性。

应避免：

- 不把 Random、SPT、LPT 扩展成论文核心对比结论；
- 不引用未出现在该表中的方法；
- 不把运行时间指标写成工业部署结论，除非补充硬件和实现细节。

## 2. ARPD summary

文件：

- `data_used/stage_G_arpd_summary_v3_no_fifo.csv`
- `tables/mian/Table_3_arpd_summary_no_fifo.csv`

字段：

- `size`
- `method`
- `arrival_intensity`
- `carryover_ratio`
- `reward_beta`
- `ARPD_mean`
- `ARPD_std`
- `rank_mean`
- `rank_std`
- `n_instances`

检查结果：

- 行数：75；
- 方法：HGCR-PPO、MLP-Ranker、GreedyECT、Lookahead、MinLoad；
- size：small、medium、large；
- 未发现 FIFO；
- 未发现 unknown。

可支持结论：

- ARPD 和 Rank 已按 no-FIFO 核心方法集合重新计算；
- 可用于说明 HGCR-PPO 在不同规模和动态场景组合下的相对性能；
- 可与 Fig_6a 和 Fig_A4 共同支撑分布与排名分析。

应避免：

- 不使用包含 FIFO 的旧 ARPD 或 Rank；
- 不将 ARPD 解读为绝对 Cmax 差值；
- 不用单个场景的 Rank 代表全部场景。

## 3. scale summary

文件：

- `data_used/stage_G_scale_summary_v3_no_fifo.csv`
- `tables/mian/Table_2_scale_summary_no_fifo.csv`

字段：

- `size`
- `method`
- `Cmax_mean`
- `Cmax_std`
- `ARPD_mean`
- `ARPD_std`
- `rank_mean`
- `rank_std`
- `n_instances`

检查结果：

- 行数：20；
- 方法：HGCR-PPO、MLP-Ranker、GreedyECT、Lookahead、MinLoad；
- size：all、small、medium、large；
- 未发现 FIFO；
- 未发现 unknown；
- `all` 来自 small、medium、large 合并统计。

可直接引用的核心数值：

| size | 方法 | Cmax_mean | ARPD_mean | rank_mean | n_instances |
|---|---|---:|---:|---:|---:|
| all | HGCR-PPO | 257.332 | 0.849 | 1.788 | 1250 |
| all | MinLoad | 259.648 | 1.865 | 3.198 | 1250 |
| all | Lookahead | 262.585 | 3.317 | 3.314 | 1250 |
| all | GreedyECT | 264.441 | 4.192 | 2.460 | 1250 |
| all | MLP-Ranker | 273.597 | 8.501 | 4.240 | 1250 |

分规模排序要点：

- small：HGCR-PPO 的 Cmax_mean 为 204.862，ARPD_mean 为 0.952，rank_mean 为 1.736；
- medium：HGCR-PPO 的 Cmax_mean 为 313.033，ARPD_mean 为 0.813，rank_mean 为 1.887；
- large：HGCR-PPO 的 Cmax_mean 为 533.941，ARPD_mean 为 0.235；但 GreedyECT 的 rank_mean 为 1.520，优于 HGCR-PPO 的 2.020。

可支持结论：

- 总体 no-FIFO 汇总中，HGCR-PPO 在 Cmax_mean、ARPD_mean 和 rank_mean 上表现最优；
- HGCR-PPO 在 small、medium、large 多规模中均具有竞争性；
- large 规模下应采用克制表述：HGCR-PPO 的 Cmax_mean 和 ARPD_mean 较优，但 rank_mean 并非最优。

应避免：

- 不写 HGCR-PPO 在所有规模所有指标上绝对最优；
- 不使用 unknown size；
- 不把 `all` 写成含 unknown 的总体。

## 4. significance tests

文件：

- `data_used/stage_G_significance_tests_v3_no_fifo.csv`
- `data_used/Fig_A4_significance_table_no_fifo.csv`
- `figures/appendix/Fig_A4_significance_table_no_fifo.csv`

字段：

- `comparison`
- `baseline_method`
- `test_name`
- `n_pairs`
- `mean_diff`
- `median_diff`
- `p_value`
- `significant`
- `effect_direction`

检查结果：

- 行数：4；
- 比较对象：MLP-Ranker、GreedyECT、Lookahead、MinLoad；
- 检验：Wilcoxon signed-rank；
- n_pairs：1250；
- 未发现 FIFO；
- 未发现 unknown。

可直接引用的核心数值：

| 比较 | mean_diff | median_diff | p_value | 方向 |
|---|---:|---:|---:|---|
| HGCR-PPO vs MLP-Ranker | -16.265 | -13.122 | 2.425e-141 | HGCR_better |
| HGCR-PPO vs GreedyECT | -7.109 | -1.127 | 1.271e-88 | HGCR_better |
| HGCR-PPO vs Lookahead | -5.253 | 0.000 | 2.438e-70 | HGCR_better |
| HGCR-PPO vs MinLoad | -2.316 | 0.000 | 4.170e-15 | HGCR_better |

可支持结论：

- 在 no-FIFO 核心方法集合中，HGCR-PPO 相比四个对比方法的配对 Cmax 差异通过 Wilcoxon 检验；
- mean_diff 为负表示 HGCR-PPO 的 Cmax 更低。

应避免：

- 不做或不写与 FIFO 相关显著性；
- 对 median_diff 为 0 的比较要谨慎解释，建议写“总体配对差异显著，但部分实例存在持平”。

## 5. case curve detail

文件：

- `data_used/stage_G_case_curve_detail_v3_no_fifo.csv`

字段：

- `case_label`
- `case_id`
- `size`
- `arrival_intensity`
- `carryover_ratio`
- `reward_beta`
- `seed`
- `instance_id`
- `method`
- `Cmax`
- `Cmax_best_non_fifo`
- `ARPD_no_fifo`
- `rank_no_fifo`
- `improvement_vs_MLP_Ranker`
- `improvement_vs_GreedyECT`
- `improvement_vs_Lookahead`
- `improvement_vs_MinLoad`

检查结果：

- 行数：10000；
- 方法：HGCR-PPO、MLP-Ranker、GreedyECT、Lookahead、MinLoad、Random、SPT、LPT；
- size：small、medium、large；
- 未发现 FIFO；
- 未发现 unknown。

可支持结论：

- Fig_5 的 case 级曲线可追溯到实例级数据；
- 可用于解释具体 case 中 HGCR-PPO 相比不同方法的改善；
- 可支持甘特图案例选择的上下文。

应避免：

- 不把弱基线 Random、SPT、LPT 作为核心论证；
- 不从单个 case 推导总体结论。

## 6. case mapping

文件：

- `data_used/stage_G_case_mapping_v3_no_fifo.csv`
- `figures/main/Fig_5_case_mapping_no_fifo.csv`

字段：

- `case_label`
- `case_id`
- `size`
- `arrival_intensity`
- `carryover_ratio`
- `seed`
- `instance_id`

检查结果：

- `stage_G_case_mapping_v3_no_fifo.csv` 行数：1250；
- `Fig_5_case_mapping_no_fifo.csv` 行数：60；
- size：small、medium、large；
- 未发现 FIFO；
- 未发现 unknown。

可支持结论：

- case 图中的曲线点具有可追踪的实例来源；
- 可用于说明图5展示的是从完整 case 集合中抽取或映射后的实例。

应避免：

- 不把 case_label 当作真实生产订单编号；
- 不脱离 mapping 解释图5。

## 7. data audit

文件：

- `data_used/stage_G_data_audit_v3_no_fifo.csv`

检查结果：

- 最终 rows：10000；
- 最终 methods：8，包括 GreedyECT、HGCR-PPO、LPT、Lookahead、MLP-Ranker、MinLoad、Random、SPT；
- 最终 sizes：large、medium、small；
- `unknown_or_invalid_size` 排除数为 0；
- 备注中出现 `methods=FIFO`，语义为被排除方法。

可支持结论：

- 可用于说明最终论文数据已经过滤为 no-FIFO、no-unknown 口径；
- 可作为数据清洗审计依据。

应避免：

- 不在正文结果中引用 FIFO；
- 不把该审计文件中的过滤说明写成外部基线比较。

## 8. 总体数据使用建议

主文优先使用：

- `Table_1_method_comparison_summary_no_fifo.csv`
- `Table_2_scale_summary_no_fifo.csv`
- `Table_3_arpd_summary_no_fifo.csv`
- `stage_G_significance_tests_v3_no_fifo.csv`

附录或方法补充使用：

- `stage_G_case_curve_detail_v3_no_fifo.csv`
- `stage_G_case_mapping_v3_no_fifo.csv`
- `stage_G_data_audit_v3_no_fifo.csv`

禁用：

- 含 FIFO 的旧结果；
- 含 unknown size 的旧结果；
- v1/v2 旧 ARPD、Rank 或 significance；
- 未经 no-FIFO 重算的 best reference。

