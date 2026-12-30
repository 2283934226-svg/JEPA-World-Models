# JEPA World Models

**Physical Representation Learning and Counterfactual Reasoning in JEPA-Based World Models**

基于联合嵌入预测架构的世界模型物理表征与反事实推理研究

[实验四 · 水平滑块](experiments/04_slider/) · [研究设计](research/) · [历史研究与实验一至三](https://github.com/2283934226-svg/JEPA-World-Models/tree/background-research)

## 最新结果 · 4E 分布外物理推理

[4E 完整报告与复现](experiments/04e_ood/) · [首批结果](experiments/04e_ood/summary.csv) · [第二批复测](experiments/04e_ood/replication.csv)

两批共 1200 对新滑块。加入本地 JEPA 辅助目标后，GRU 的平均选力损失下降，MLP 的损失上升。固定 5 N 总体平均损失最低，在低摩擦环境中却仅有 3/120 个首批场景最优。另有 41/120 组孪生场景具有相同历史和不同最优动作。

![分布外选力对照](experiments/04e_ood/results.png)

[4B 主动选力](experiments/04b_active/) · [4C 骨干与辅助目标](experiments/04c_factorial/) · [4D 非线性限位](experiments/04d_nonlinear/)

## 4A 物理表征

给定不同长度的运动历史，模型能读出多少质量和摩擦信息？当两组物理参数产生同一段轨迹时，什么样的干预能让它们显现出差异？

实验四首轮使用 MuJoCo 的一维滑块和精确位置序列，比较外力可见与隐藏两种条件。用相同的线性探针读取冻结编码器的表征。仅留出外力序列，物理参数组合在训练阶段出现过。

![质量和摩擦读出误差](experiments/04_slider/history.png)

[三种子结果](experiments/04_slider/summary.csv) · [匹配轨迹物理对照](experiments/04_slider/matched_control.csv)

## 历史资料

旧版完整目录、OmniHand 3 仿真、Fast-JEPA 参考代码、模型权重、原始数据、报告和录像保存在 [background-research 分支](https://github.com/2283934226-svg/JEPA-World-Models/tree/background-research)。[历史索引](https://github.com/2283934226-svg/JEPA-World-Models/blob/background-research/HISTORY.md) 和 [反事实配对表](https://github.com/2283934226-svg/JEPA-World-Models/tree/background-research/data) 可直接查阅。
