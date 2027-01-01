# JEPA World Models

**Physical Representation Learning and Counterfactual Reasoning in JEPA-Based World Models**

基于联合嵌入预测架构的世界模型物理表征与反事实推理研究

[实验四 · 水平滑块](experiments/04_slider/) · [研究设计](research/) · [历史研究与实验一至三](https://github.com/2283934226-svg/JEPA-World-Models/tree/background-research)

## 最新结果 · 4F-6 动作效应预测与决策质量

[分析报告](experiments/04f6_ranking/) · [五种方法汇总](experiments/04f6_ranking/summary.csv) · [逐种子与分层结果](experiments/04f6_ranking/scores.csv) · [配对区间](experiments/04f6_ranking/effects.csv) · [交互案例](experiments/04f6_ranking/explore.html)

本轮复用 4F-5 的冻结预测，分析 3,200 组开发场景中的 230.4 万次决策。加入 JEPA 辅助目标后，GRU 区分真实最优与次优动作的准确率在三个种子上均下降，平均下降 2.71 个百分点。MLP 的排序准确率平均提高 1.24 个百分点，但平均选力损失上升。

GRU-JEPA 的总损失有 75.53% 来自选中真实排名第三或更低的动作。下载交互页后可离线切换 36 个案例和五种方法，对照十种外力的预测间距与 MuJoCo 真值。

![4F-6 动作排序与选力损失分解](experiments/04f6_ranking/results.png)

## 4F-5 匹配触限率与最优动作反转率

[研究报告](experiments/04f5_match/) · [匹配核查](experiments/04f5_match/balance.csv) · [逐种子数据](experiments/04f5_match/seeds.csv) · [配对区间](experiments/04f5_match/effects.csv) · [交互回放](experiments/04f5_match/replay.html)

在 3,200 组新开发场景中，我们沿用 4F-4 的三种子模型，将 128、152、180 mm 三档的触限率统一为 33.33%，最优动作反转率统一为 66.67%。GRU-JEPA 平均比 GRU 多损失 0.0320 mm，三个种子中两次改善、一次变差。主比较没有达到预设的改善标准。

![4F-5 匹配结果和种子差异](experiments/04f5_match/results.png)

下载回放 HTML 后可离线查看同一物理世界中五种方法的选力和真实仿真轨迹。运行环境和复核步骤见[报告](experiments/04f5_match/README.md)。逐次决策与损失已保存在 decisions.npz，逐动作预测缓存可运行 infer5.py 重新生成。

## 4F-4 机械限位与动作效应

[研究报告](experiments/04f4_limits/) · [物理难度](experiments/04f4_limits/physical.csv) · [训练与仿真回放](experiments/04f4_limits/replay.html)

正确的机械限位信息能帮助五种方法选力。但在 180 mm 外推档，只有 9/400 个世界触限。这一发现促成了 4F-5 的难度匹配实验。

## 4F-3 冻结表征与机械限位

[4F-3 实验报告](experiments/04f3_heads/) · [逐种子数据](experiments/04f3_heads/seeds.csv) · [独立限位对照](experiments/04f3_heads/physics.csv) · [训练与仿真回放](experiments/04f3_heads/replay.html)

在 200 组开发场景中，冻结 GRU-JEPA 的融合表征后，差值头比直接间距头降低了 0.4877 mm 的平均选力损失，仍比原头高 0.2670 mm。单独将最终执行的行程上限从 118 mm 放宽到 300 mm，两个世界没有共同最优力的场景由 59 组降到 10 组。模型没有接收新限位信息。

![4F-3 评分头和机械限位对照](experiments/04f3_heads/results.png)

下载回放文件后用浏览器打开，可切换模型、种子、外力与物理世界。复现时先按[运行说明](experiments/04f3_heads/README.md#运行与复核)配置环境，把示例中的 Python 路径替换为自己的解释器路径。两次开发诊断均使用自研 JEPA 辅助目标，未使用官方 Fast-JEPA 权重。

### 上游证据

- [4F 固定试探](experiments/04f_probe/) 在 600 组正式场景中，GRU-JEPA 相对等待的收益为 0.0017 mm，未达到预定目标。
- [4F-2 新增观测与动作排序](experiments/04f2_diagnosis/) 用孪生世界互换试探响应，检验可解码的间距能否改善选力。[四页讨论稿](output/pdf/JEPA-4F2-diagnosis.pdf)
- [实验索引与研究逻辑](research/experiment-map.md) · [设计与结项模板](research/experiment-template.md)

## 4E 分布外物理推理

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
