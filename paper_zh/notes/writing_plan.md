# 中文小论文写作计划

本计划用于从资产审计进入逐章写作。原则是先搭骨架，再逐章填充，最后统一压缩和术语检查。

## 总体写作边界

- 只在 `E:\article\paper_zh` 内修改论文写作文件；
- 不修改算法代码、训练脚本、绘图脚本和原始实验结果；
- 不运行训练、评估、汇总或出图命令；
- 所有数值来自 `data_used/` 或 `tables/`；
- 外部对比不出现 FIFO；
- 内部动作写作“到达顺序规则（Arrival-order rule）”。

## 第一阶段：摘要、引言和问题描述

目标：

- 形成论文的读者入口；
- 明确钢铁加工中心 MTO 场景、动态滚动调度难点和本文问题边界；
- 写出 Draft 0 引言，后续可在结果分析完成后重写。

需要读取：

- `AGENTS.md`
- `notes/HGCR_PPO_stage_summary_and_ablation_plan.md`
- `notes/problem_modeling_final.docx`
- `notes/available_assets.md`
- `outline.md`
- `figures/main/Fig_1_problem_scenario_rolling_scheduling.png`

输出文件：

- `versions/v1_intro_problem.md`
- 更新 `paper_draft_zh.md` 中的摘要占位、引言和第 2 章前半部分。

写作检查：

- 第一段从问题和场景出发，不从 PPO 出发；
- 不把问题写成传统多阶段流水车间；
- 不出现 FIFO 外部基线。

## 第二阶段：数学模型和 HGCR-PPO 算法

目标：

- 将 Word 中的问题模型转写为小论文可读版本；
- 定义 HGCR-PPO 的状态、动作、奖励和滚动执行流程；
- 把算法描述控制在小论文篇幅内。

需要读取：

- `notes/problem_modeling_final.docx`
- `notes/HGCR_PPO_stage_summary_and_ablation_plan.md`
- `notes/figure_interpretation.md`
- `figures/main/Fig_4_action_ratio_evolution_no_fifo_label.png`

输出文件：

- `versions/v2_model_method.md`
- 更新 `paper_draft_zh.md` 第 2 章和第 3 章。

写作检查：

- 每个原料批次只对应一种工艺类型；
- 任务拆分比例之和为 1；
- 已开工任务在滚动过程中固定执行；
- 内部动作空间使用四个规则名：到达顺序规则、GreedyECT rule、Lookahead rule、MLP-Ranker rule。

## 第三阶段：实验设计

目标：

- 固定数据来源、动态场景、对比方法、评价指标和统计检验；
- 解释 no-FIFO、no-unknown 数据清洗口径。

需要读取：

- `notes/table_interpretation.md`
- `data_used/stage_G_data_audit_v3_no_fifo.csv`
- `data_used/stage_G_method_comparison_summary_v3_no_fifo.csv`
- `data_used/stage_G_scale_summary_v3_no_fifo.csv`
- `data_used/stage_G_arpd_summary_v3_no_fifo.csv`
- `data_used/stage_G_significance_tests_v3_no_fifo.csv`

输出文件：

- `versions/v3_experiment_design.md`
- 更新 `paper_draft_zh.md` 第 4 章。

写作检查：

- 外部核心基线只写 HGCR-PPO、MLP-Ranker、GreedyECT、Lookahead、MinLoad；
- Random、SPT、LPT 只作为弱基线或补充；
- 显著性检验不包含 FIFO；
- `all` 统计说明为 small / medium / large 合并，不包含 unknown。

## 第四阶段：结果分析

目标：

- 按训练、敏感性、动作选择、case 性能、ARPD 分布、多规模、动态场景和甘特图机制分析组织结果；
- 让每个结果小节对应明确图表证据。

需要读取：

- `notes/figure_interpretation.md`
- `notes/table_interpretation.md`
- `figures/main/` 中推荐主文图；
- `figures/appendix/` 中推荐附录图；
- `tables/mian/Table_1_method_comparison_summary_no_fifo.csv`
- `tables/mian/Table_2_scale_summary_no_fifo.csv`
- `tables/mian/Table_3_arpd_summary_no_fifo.csv`
- `data_used/stage_G_significance_tests_v3_no_fifo.csv`
- 甘特图 caption 与 metadata 文件。

输出文件：

- `versions/v4_results_analysis.md`
- 更新 `paper_draft_zh.md` 第 5 章。

写作检查：

- 每个结果段落先给结论，再给图表证据；
- 不堆砌所有数字，只保留支撑结论的关键数值；
- large 规模下 rank_mean 的边界要写清楚；
- 单个甘特图只能作为机制解释，不能作为总体证明。

## 第五阶段：统一润色、压缩和一致性检查

目标：

- 统一术语、图表编号和引用；
- 删除重复背景和过度解释；
- 将骨架初稿压缩成中文小论文正文。

需要读取：

- `paper_draft_zh.md`
- `notes/available_assets.md`
- `notes/figure_interpretation.md`
- `notes/table_interpretation.md`
- `outline.md`
- 后续补充的参考文献文件。

输出文件：

- `versions/v5_full_draft_clean.md`
- 更新 `paper_draft_zh.md`

写作检查：

- 术语一致：HGCR-PPO、Cmax、Cmax_roll、ARPD、Rank、到达顺序规则；
- 图表引用与文件一致；
- 每个技术判断有图表或数据支撑；
- 不出现 FIFO 外部基线；
- 不出现 unknown size；
- 不编造参考文献。

## 版本管理建议

建议版本文件命名：

- `versions/v0_outline_and_assets.md`：本轮资产、大纲、计划快照；
- `versions/v1_intro_problem.md`：摘要、引言、问题描述初稿；
- `versions/v2_model_method.md`：数学模型和算法初稿；
- `versions/v3_experiment_design.md`：实验设计初稿；
- `versions/v4_results_analysis.md`：实验结果与分析初稿；
- `versions/v5_full_draft_clean.md`：合并润色版。

## 下一轮建议

下一轮优先写第 1 章和第 2 章前半部分。理由：

- 这两章决定全文问题边界；
- 可以先锁定“不是顺序流水车间”的核心口径；
- 后续算法和实验叙事都依赖这个问题定义。

