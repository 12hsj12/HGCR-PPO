# 消融实验资产盘点与写作安排版本快照

生成时间：2026-06-23

## 本次产出

- 新增 `notes/ablation_assets_and_writing_plan.md`
- 新增 `versions/v_ablation_assets_and_writing_plan.md`
- 新增 `versions/self_check_ablation_assets_and_writing_plan.md`

## 结论摘要

1. `reward_beta` 具备敏感性分析资产：可写正文第5.2节，附录使用 `Fig_A2_beta_final_summary_no_fifo.png`。
2. `top_k` 当前不具备 `data_used/` 中的清洗结果和正式图：只能写作实现说明，不能写成已完成消融。
3. 动作比例演化具备图资产：可写正文第5.3节，归类为策略行为分析，不称严格消融。
4. MLP-Ranker 与规则方法对比具备数据和图资产：可写正文方法对比与机制分析，但不能替代内部动作移除消融。
5. 多规模 scale/generalization 属于泛化实验，不属于消融。
6. reward 组成消融和移除内部动作消融目前数据不足，只能作为后续工作。

## no-FIFO / no-unknown 口径

- 使用 `data_used/` 中的 `*_no_fifo.csv` 文件。
- 外部方法集合不含 FIFO。
- `unknown` 只在数据审计排除说明中出现，不进入正文结果。

## 未执行事项

- 未修改算法代码。
- 未运行训练、评估、汇总或绘图命令。
- 未生成任何新实验结果。
- 未新增参考文献或显著性结论。

