# 第3章 HGCR-PPO 算法初稿自检

检查对象：`paper_draft_zh.md` 第3章  
版本快照：`versions/v3_chapter3_algorithm_draft.md`  
检查日期：2026-06-22

## 1. 输入与范围

- [x] 已读取 `AGENTS.md`。
- [x] 已读取 `outline.md`、`paper_draft_zh.md`、`available_assets.md`、`HGCR_PPO_stage_summary_and_ablation_plan.md` 和 `problem_modeling_final.docx`。
- [x] 已只读核验 `run_hgcr_dynamic_ppo.py`、`src/envs/rolling_scheduling_env.py`、`src/baselines/heuristics.py` 和 `dynamic_rolling_scenarios.py`。
- [x] 未修改算法代码、训练脚本、环境代码或原始实验文件。
- [x] 未运行训练、评估、汇总或绘图命令。
- [x] 本轮正文修改集中在第3章；第1、2章未改动。

## 2. 数据、结果与文献

- [x] 遵守 no-FIFO 写作口径；第3章没有把内部到达顺序动作写成外部比较方法。
- [x] `paper_draft_zh.md` 已清除旧提纲中作为外部比较提示出现的禁用词。
- [x] 未使用 `unknown size` 数据，也未在第3章加入实验统计。
- [x] 未虚构 Stage G / G-Plus refined 的数值结果；正文仅说明其资产用于后续实验章节。
- [x] 正文引用只使用 `references.bib` 中存在的 citation_key：`dingDatadrivenHierarchicalMultipolicy2025`、`yuanDeepReinforcementLearning2025`、`wangParallelMachineWorkshop2020`。
- [x] 未编造作者、题名、期刊或 DOI。

## 3. 与第1、2章衔接

- [x] 第3章从第2章的动态到达、结转继承、产线资格、任务拆分和滚动 `Cmax` 目标切入。
- [x] 已说明 PPO 只做高层规则选择，底层环境继续执行第2章的资格、拆分和时间更新约束。
- [x] 已说明到达强度与结转比例通过释放时间、任务计数和产线可用状态间接进入策略状态，而非虚构为直接状态标签。
- [x] 未将问题写成多阶段顺序流水车间。

## 4. 动作空间

- [x] 动作空间只包含四个内部规则：
  1. 到达顺序规则（Arrival-order rule）；
  2. 贪婪最早完工规则（GreedyECT rule）；
  3. 前瞻规则（Lookahead rule）；
  4. 学习排序规则（MLP-Ranker rule）。
- [x] 未增加 MinLoad、Random、SPT、LPT、BeamSearch 或其他动作为 HGCR-PPO 内部动作。
- [x] 任务拆分数、产线选择和拆分比例明确属于底层调度执行，不属于 PPO 动作。

## 5. 状态、奖励与网络核验

- [x] 状态维度按代码写为 `8 + 4×7 = 36`。
- [x] 全局状态与每规则候选特征均来自 `state_features` 的实际实现。
- [x] 过程奖励按机器利用率增量书写。
- [x] 终局奖励按相对参考调度的归一化 Cmax 改善书写，并由 `reward_beta` 缩放。
- [x] Actor 写为两个128维 Tanh 隐层，Critic 写为一个128维 Tanh 隐层。
- [x] PPO 更新只描述代码中已有的 GAE、截断目标、Smooth L1 价值损失和熵项。
- [x] 主配置采用阶段总结锁定的 `top_k=5`、`episodes=5000`、`util_plus_cmax`、`reward_beta=5.0`。

## 6. 伪代码与复杂度

- [x] 伪代码只包含代码中已有的状态构造、四规则候选、规则选择、产线拆分、奖励记录和 PPO 更新。
- [x] 未凭空加入 GNN、Conservative PPO、BeamSearch 主模块或新的奖励组成。
- [x] 复杂度说明只强调四动作策略避免枚举全排列，并保留规则特征计算的实际开销边界；未虚构运行时间结论。

## 7. 仍需人工确认

1. 训练入口默认 `reward_beta` 与 Stage G 最终主配置不同；正文按阶段总结采用 `reward_beta=5.0`，最终排版前应以实际主运行 manifest 再核对一次。
2. 终局奖励中的“固定参考调度”是训练内部奖励参照。正文已去除其历史代码命名，需作者确认该匿名表述是否满足方法复现要求。
3. `G-Plus refined` 的正式中文名称及与 Stage G 的边界尚未在现有总结中单独定义，当前仅按用户指定名称保留。
4. MLP-Ranker 模型缺失时的 GreedyECT 回退逻辑来自代码；需确认正式论文是否保留该实现边界，或移至实现细节/附录。
5. 当前没有独立算法框架图，第3章以算法1伪代码承担流程说明；若后续新增框架图，应与图1问题场景图严格区分。

## 8. 自检结论

第3章已形成“总体框架—滚动MDP—状态/动作/奖励—网络训练—流程复杂度”的完整初稿。章节与第1、2章的术语和问题边界一致，没有写入新实验结果或代码中不存在的模块。主要待确认项集中在最终训练 manifest、内部参考调度的复现表述和 G-Plus refined 命名。
