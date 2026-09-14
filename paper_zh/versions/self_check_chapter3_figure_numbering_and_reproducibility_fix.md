# 第3章框架图编号与复现口径修正自检

生成时间：2026-06-23

| 检查项 | 结果 | 说明 |
|---|---|---|
| 是否未改算法代码 | 通过 | 本次仅修改 `paper_draft_zh.md`、`notes/available_assets.md` 和 `versions/` 下记录文件。 |
| 是否未运行训练 | 通过 | 未运行训练、评估、汇总或出图命令；仅执行文本读取、检索和文件存在性检查。 |
| 是否 no-FIFO | 通过 | `paper_draft_zh.md` 未将 FIFO 写作外部基线；Arrival-order rule 仅作为内部到达顺序规则。 |
| 是否 no-unknown | 通过 | 正文未引入 `size=unknown` 结果；`all` 统计仍按 small / medium / large 合并口径说明。 |
| 图3路径和正文引用是否一致 | 通过 | 正文图题为“图3 HGCR-PPO 算法总体框架”，路径为 `figures/main/Fig_3_HGCR_PPO_framework_no_fifo.png`。 |
| 是否解决图2a与训练收敛图编号冲突 | 通过 | 第3章不再使用“图2a”；第5章训练收敛图保留为“图2(a)”和“图2(b)”。 |
| 是否未编造 manifest、文献和实验结果 | 通过 | 未新增文献、manifest 证明或实验结果；`reward_beta=5.0` 仅作为最终实验配置写入。 |

## 额外一致性检查

- `figures/main/Fig_3_HGCR_PPO_framework_no_fifo.png`：存在。
- `figures/main/Fig_2a_HGCR_PPO_framework_no_fifo.png`：不存在。
- 本轮未执行图片重命名。
- 因图3用于算法框架图，后续主文建议图号已顺延到图10。

## 仍需人工确认

- 后续正式排版时，需确认图片文件名中的历史编号与正文图号是否需要完全一致；本轮按用户要求未重命名实验图文件。
- 第5章仍处于占位写作状态，正式成文时需再次核对所有图题、表题和交叉引用。

