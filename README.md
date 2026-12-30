# JEPA World Models

**Physical Representation Learning and Counterfactual Reasoning in JEPA-Based World Models**

基于联合嵌入预测架构的世界模型物理表征与反事实推理研究

我们研究两个问题。模型能从观测历史中读出哪些物理属性？给定相同的初始状态，如果改变动作，模型能否判断结果将向哪个方向变化？

[研究设计](research/README.md) · [数据目录与字段](data/README.md) · [720 对干预结果](data/intervention_pairs.csv) · [实验图册](output/pdf/OmniHand3-JEPA.pdf) · [原项目记录](HISTORY.md)

## 从一个反例开始

在 144 个 MuJoCo 场景里，腕转目标增加 5° 后，19 个场景从失败变为成功，5 个场景从成功变为失败。本地 JEPA 三种子集成判对了全部 19 个获益场景，却漏掉了全部 5 个受损场景。即使总收益预测接近实测，也需要逐场景检查模型能否识别风险。

[逐场景分布图](output/pdf/OmniHand3-figures/06.png) · [原始分支](counter3/raw/) · [预测与实测](counter3/predictions.csv)

## 研究框架

| 方向 | 已有证据 | 数据与实验 |
|---|---|---|
| RQ1 物理表征 | 起抬前质量难以从接触表征线性读出。起抬后读出误差下降。 | [线性探测](linear_probe/) · [表征消融](collapse2/) |
| RQ2 反事实推理 | 720 对干预中，63 对改变了抓放成败。需同时评估有利与有害干预。 | [动作干预](counter3/) · [配对表](data/intervention_pairs.csv) |
| RQ3 泛化 | 已有按物体尺寸留出的评估。新位置与新物体需要分别报告。 | [视觉扰动](robustness_1227/) · [历史配对试验](prism1000/) |
| RQ4 时序动力学 | 预测滑动速度时，JEPA 与 MLP 的相对表现随阶段改变。 | [时间探测](temporal_probe/) · [历史记忆](horizon_memory/) |
| RQ5 预测与决策 | 原六动作条件下，两组模型每个种子平均完成 70/144 次抓放。 | [选择结果](counter3/selection.csv) · [动作覆盖](candidates4/) |

OmniHand 3 与 MuJoCo 是当前的物理实验平台。抓放结果用于检验预测的决策价值。面向实际应用的灵巧操作工程另行开展。

## 复核数据

在仓库根目录使用 Python 3.10 或更新版本运行以下命令。无需 GPU 或仿真环境。

```bash
python3 data/build.py --check
```

该命令从归档分支和预测记录重建配对表，在内存中比对结果并核验来源清单。完整仿真依赖原始资产、运行环境与各实验脚本，详见对应目录。

## 研究边界

- 本地接触状态 JEPA、[缩小的视觉实验](visual_compare/) 和 [Fast-JEPA 上游代码](Fast-JEPA/) 分开记录。官方 Cube 完整复现仍待开展。
- 当前主要结论来自开发集。事后候选覆盖率、模型自主选择成功率和满足力约束的成功率分别报告。
- 原仓库名为 OmniHand3-JEPA。所有历史实验沿用原路径，以保留数据引用和校验记录。[原始快照](https://github.com/2283934226-svg/JEPA-World-Models/tree/1a07cb1639c8aa1691a8e3f6ef3cfee690debda5)
