# 第3章框架图编号与复现口径小范围修正快照

生成时间：2026-06-23

## 修正范围

本次仅修正 `paper_draft_zh.md` 和 `notes/available_assets.md` 中与第3章算法框架图编号、术语和复现口径相关的文本。未修改算法代码、训练脚本、绘图脚本、原始结果文件或数据文件。

## 主要修改

1. 将第3章 HGCR-PPO 算法框架图由“图2a”改为“图3 HGCR-PPO 算法总体框架”。
2. 将正文图片引用更新为：
   `figures/main/Fig_3_HGCR_PPO_framework_no_fifo.png`
3. `figures/main/` 中已存在 `Fig_3_HGCR_PPO_framework_no_fifo.png`，未发现 `Fig_2a_HGCR_PPO_framework_no_fifo.png`，因此本轮未执行文件重命名。
4. 保留第5章训练收敛图为“图2(a)”和“图2(b)”，解决第3章旧“图2a”与训练收敛图编号冲突。
5. 因算法框架图占用图3，将后续主文图建议编号顺延：
   - `reward_beta` 敏感性：图4；
   - 动作选择演化：图5；
   - 多 case 性能曲线：图6；
   - ARPD 分布：图7；
   - 多规模泛化：图8；
   - 动态场景 heatmap：图9；
   - MLP-Ranker 对比甘特图：图10。
6. 在奖励设计处补充克制表述：奖励中的相对改进项仅用于训练阶段内部奖励归一化，不作为论文外部对比基线。
7. 将正文训练说明中的“Stage G 主配置”改为“动态滚动调度主实验配置”，并仅在复现口径中说明“对应项目阶段为 Stage G / G-Plus refined”。
8. 将 MLP-Ranker 不可用时的 GreedyECT 回退逻辑保留为实现细节，不作为算法贡献或实验结论展开。

## 口径说明

- 外部对比仍只使用 no-FIFO 方法集合。
- Arrival-order rule 仅作为 HGCR-PPO 内部到达顺序规则出现。
- unknown size 不进入正文结论或图表说明。
- `reward_beta=5.0` 仅写作最终实验配置，不声称 manifest 已证明。

