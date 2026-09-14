# 图件解释与论文用途

本文件只解释当前已发现图件能够支持的论文表达，不扩展未由图表支撑的结论。

## Fig_1_problem_scenario_rolling_scheduling

文件状态：已发现  
路径：`figures/main/Fig_1_problem_scenario_rolling_scheduling.png`

建议图名：

> 图1 钢铁加工中心动态滚动调度问题场景示意图

论文用途：

- 放在第 2 章“问题描述与数学模型”开头；
- 用于说明订单到达、原料批次、单工艺需求、非等效并行产线、任务拆分和滚动调度之间的关系；
- 强调该图是问题场景图，不是 HGCR-PPO 算法框架图。

可表达结论：

- 本文问题来自动态到达的钢铁加工中心生产调度；
- 每个批次进入其所属工艺内部的合格产线集合；
- 滚动周期中同时存在结转批次和新到达批次。

应避免：

- 不把该图解释成算法流程图；
- 不把纵剪、横切、复合剪写成顺序工艺路线。

## Fig_2_training_convergence_small_no_fifo

文件状态：已发现  
路径：`figures/main/Fig_2_training_convergence_small_no_fifo.png`

建议图名：

> 图2(a) small 规模下 HGCR-PPO 训练过程的 Cmax 收敛曲线

论文用途：

- 放在第 5.1 节“训练收敛分析”；
- 与 Fig_2b 组合成训练过程图。

可表达结论：

- small 规模训练过程中，HGCR-PPO 的 Cmax 指标呈现可观察的收敛或改善趋势；
- small 规模最适合作为主文训练曲线，medium / large 训练曲线不作为主文重点。

应避免：

- 不声称 medium 和 large 也具有相同收敛形态，除非补充对应图和数据；
- 不使用该图得出所有规模都稳定收敛的绝对结论。

## Fig_2b_training_reward_convergence_small_no_fifo

文件状态：已发现  
路径：`figures/main/Fig_2b_training_reward_convergence_small_no_fifo.png`

建议图名：

> 图2(b) small 规模下 HGCR-PPO 训练过程的 reward 收敛曲线

论文用途：

- 与 Fig_2 共同说明训练动态；
- 支撑 reward 设计在训练过程中提供优化信号。

可表达结论：

- reward 曲线可用于观察策略学习过程；
- 与 Cmax 曲线结合后，可说明 reward 与调度目标之间存在一致的优化方向。

应避免：

- 不把 reward 上升直接等同于所有测试场景 Cmax 最优；
- 不引入未由数据支持的稳定性断言。

## Fig_3_beta_sensitivity_training_curves_no_fifo

文件状态：已发现  
路径：`figures/main/Fig_3_beta_sensitivity_training_curves_no_fifo.png`

建议图名：

> 图3 `reward_beta` 参数敏感性训练曲线

论文用途：

- 放在第 5.2 节“奖励权重敏感性分析”；
- 说明 final Cmax reward scaling 对训练过程有影响。

可表达结论：

- 不同 `reward_beta` 会改变训练曲线和最终策略表现；
- 当前主配置采用 `reward_beta=5.0` 有阶段 G 实验支撑。

应避免：

- 不写“`reward_beta=5.0` 在所有问题中绝对最优”；
- 不把该图扩展成 reward 组成消融，除非有 `util_only`、`cmax_only` 等数据。

## Fig_4_action_ratio_evolution_no_fifo_label

文件状态：已发现  
路径：`figures/main/Fig_4_action_ratio_evolution_no_fifo_label.png`

建议图名：

> 图4 HGCR-PPO 内部规则动作选择比例演化

论文用途：

- 放在第 5.3 节“动态规则选择行为分析”；
- 说明 HGCR-PPO 不是单一固定启发式，而是在训练中形成规则选择策略。

可表达结论：

- HGCR-PPO 在内部动作空间中动态选择到达顺序规则、GreedyECT rule、Lookahead rule 和 MLP-Ranker rule；
- 动作比例变化可作为策略学习行为的证据。

应避免：

- 图注和正文不得出现外部 FIFO 基线；
- 内部按到达顺序的动作必须写作“到达顺序规则（Arrival-order rule）”。

## Fig_5_case_performance_curves_no_fifo

文件状态：已发现  
路径：`figures/main/Fig_5_case_performance_curves_no_fifo.png`

建议图名：

> 图5 多 case 下不同方法的 Cmax 性能曲线

论文用途：

- 放在第 5.4 节“实例级性能比较”；
- 展示 HGCR-PPO 与 no-FIFO 对比方法在多个实例上的性能差异。

可表达结论：

- HGCR-PPO 的优势不是单个实例造成，而是在多个 case 上体现出更优或更稳定的表现；
- 可结合 `stage_G_case_curve_detail_v3_no_fifo.csv` 作趋势性说明。

应避免：

- 不把 Random、SPT、LPT 写成核心主线基线；
- 不引用含 FIFO 的旧 case 曲线。

## Fig_6a_distribution_all_methods_no_fifo

文件状态：已发现  
路径：`figures/main/Fig_6a_distribution_all_methods_no_fifo.png`

建议图名：

> 图6 no-FIFO 方法集合下的性能分布比较

论文用途：

- 放在第 5.5 节“性能分布与 ARPD 分析”；
- 用于说明不同方法在实例分布层面的差异。

可表达结论：

- HGCR-PPO 在 no-FIFO 方法集合下具有较低 ARPD 或更靠前的性能分布；
- 与表3的 ARPD / Rank 数值相互印证。

应避免：

- 不使用包含 FIFO 的 ARPD 或 Rank reference；
- 不声称 HGCR-PPO 在每一个实例都最优。

## Fig_8_scale_generalization_no_fifo

文件状态：已发现  
路径：`figures/main/Fig_8_scale_generalization_no_fifo.png`

建议图名：

> 图7 small、medium、large 多规模泛化结果

论文用途：

- 放在第 5.6 节“多规模泛化分析”；
- 支撑 HGCR-PPO 在不同规模下的竞争性。

可表达结论：

- HGCR-PPO 在 small、medium、large 三个规模下均保持竞争性；
- 表2显示总体 `all` 中 HGCR-PPO 的 Cmax_mean、ARPD_mean 和 rank_mean 均可作为主要证据。

应避免：

- large 规模下 GreedyECT 的 rank_mean 优于 HGCR-PPO，因此不能写 HGCR-PPO 在所有规模、所有指标上绝对最优；
- 不使用 unknown size 数据。

## Fig_A1_dynamic_heatmap_3x3_no_fifo

文件状态：已发现  
路径：`figures/main/Fig_A1_dynamic_heatmap_3x3_no_fifo.png`

建议图名：

> 图8 不同 arrival intensity 与 carryover ratio 下的动态场景适应性

论文用途：

- 可放主文第 5.7 节，也可放附录作为动态场景分析；
- 用于说明动态到达强度和结转比例变化下的方法表现。

可表达结论：

- HGCR-PPO 的动态规则选择机制可用于应对不同 arrival / carryover 组合；
- heatmap 支撑“多动态场景”而不是单一固定场景的实验叙事。

应避免：

- 不把 heatmap 解读为真实工厂所有动态扰动类型；
- 不超出 arrival intensity 与 carryover ratio 两个维度。

## gantt_case1_comparison_MLP_Ranker_vs_HGCR

文件状态：已发现  
路径：`figures/main/gantt_case1_comparison_MLP_Ranker_vs_HGCR.png`

配套文件：

- `gantt_case1_caption.txt`
- `gantt_case1_metadata.json`

建议图名：

> 图9 代表性实例中 MLP-Ranker 与 HGCR-PPO 的甘特图对比

已读取数值：

- 场景：`HGCRDYN_stageG_small_k5_e5000_s0_medium_low_b5.0_20260609-211440_f780be55`
- 实例：`scenario_0044_seed_99900044`
- MLP-Ranker Cmax：299.989
- HGCR-PPO Cmax：209.447
- Cmax reduction：90.541

论文用途：

- 放在第 5.8 节“代表性调度案例机制分析”；
- 用于解释 HGCR-PPO 如何缩短瓶颈尾部、降低最大完工时间。

可表达结论：

- 在该代表性实例中，HGCR-PPO 相比 MLP-Ranker 明显降低 Cmax；
- 甘特图可帮助解释具体机器负载和尾部任务压缩机制。

应避免：

- 不把单一甘特图作为总体性能结论；
- 不写该实例代表所有实例；
- 不出现外部 FIFO 对比。

## 附录甘特图补充说明

已发现并建议用于附录：

- `gantt_case1_comparison_GreedyECT_vs_HGCR.png`：GreedyECT Cmax 267.975，HGCR-PPO Cmax 210.284，降低 57.691；
- `gantt_case1_comparison_Lookahead_vs_HGCR.png`：Lookahead Cmax 406.513，HGCR-PPO Cmax 356.518，降低 49.995；
- `gantt_case1_comparison_MinLoad_vs_HGCR.png`：MinLoad Cmax 276.463，HGCR-PPO Cmax 191.869，降低 84.594。

