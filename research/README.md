# 研究设计

[实验总索引与研究逻辑](experiment-map.md) · [导师讨论稿 PDF](../output/pdf/JEPA-research-logic.pdf) · [下一轮设计与结项模板](experiment-template.md)

1. **物理表征与可辨识性**。先确定哪些观测在物理上能区分不同参数，再比较冻结表征的线性读出。当前进度见[实验四](../experiments/04_slider/)。
2. **反事实推理**。从完全相同的历史分叉不同作用力，记录各分支的真实变化。比较预测差与物理差，同时检验不确定性。对完全相同且缺乏辨识信息的输入，避免以恢复唯一真值作为评价要求。
3. **泛化与时间尺度**。将未见力序列、未见质量摩擦组合、范围外参数和不同环境分开评估。保留原始状态与视觉观测两条实验路径。
4. **决策价值**。在固定候选和固定预算下，研究模型能否主动选择最有信息量的干预。

所有实验保留种子、数据分组键、物理真值和观察定义。模型输入与特权标签分离。线性可读性、未来预测精度与规划收益分开报告。冻结集保持隔离。

[前期研究设计与物理抓放研究](https://github.com/2283934226-svg/JEPA-World-Models/tree/background-research/research)

## 4E 更新

[分布外泛化与孪生诊断](../experiments/04e_ood/) 已完成。下一步优先检验短试探动作能否降低相同历史下的歧义，保留等时长不试探对照。

## 4F 固定试探 · 已完成

[短时探测与反事实选力](04F-protocol.md) · [四页讨论稿](../output/pdf/JEPA-4F-protocol.pdf)

[正式结果与复核](../experiments/04f_probe/README.md) · [配对区间](../experiments/04f_probe/test/effects.csv)

600 组孪生场景上，GRU-JEPA 的平均收益为 0.0017 mm，未达到预设的 0.05 mm。按方案不作第二层确认性检验。10 近邻改善 0.0887 mm，提示后续先检查响应输入和候选排序。上方方案及总索引保留设计时的状态。

## 4F-2 新增物理响应与动作排序 · 开发诊断完成

[方案](../experiments/04f2_diagnosis/DESIGN.md) · [三种子结果](../experiments/04f2_diagnosis/README.md) · [讨论稿](../output/pdf/JEPA-4F2-diagnosis.pdf) · [复核与案例](../experiments/04f2_diagnosis/RUN.md)

同组互换试探响应后，按真实世界评分。标准化让 GRU-JEPA 融合层的间距更容易读出，匹配响应的平均收益仍为负。下一步优先检验评分目标，保留独立确认样本。

## 4F-3 冻结表征与独立限位对照 · 开发诊断完成

[结果与复核](../experiments/04f3_heads/README.md) · [方案](../experiments/04f3_heads/DESIGN.md) · [训练与仿真回放](../experiments/04f3_heads/replay.html)

GRU-JEPA 差值头优于直接间距头，但未胜过原头。单独放宽执行限位使两世界最优力冲突从 59/200 降至 10/200。建议下一轮检验模型是否能利用显式限位条件。

## 4F-4 机械限位与动作效应 · 开发诊断完成

[报告](../experiments/04f4_limits/) · [配对结果](../experiments/04f4_limits/effects.csv) · [回放](../experiments/04f4_limits/replay.html)

在三档未见限位上，GRU-JEPA 的真实、隐藏、错排输入平均选力损失依次为 0.5178、0.8916、1.3317 mm。正确限位对五种方法都有效，同骨干对照尚不支持 JEPA 带来额外收益。外推档只有 9/400 个世界触限，后续应匹配物理难度。

## 4F-5 匹配触限率与最优动作反转率 · 开发诊断完成

[研究报告](../experiments/04f5_match/README.md) · [匹配核查](../experiments/04f5_match/balance.csv) · [交互回放](../experiments/04f5_match/replay.html)

3,200 组新场景，沿用 4F-4 的三种子模型。三档触限率和反转率统一为 33.33%、66.67% 后，GRU 减 GRU-JEPA 的损失差为 −0.0320 mm，三个种子的方向不一致。细分触限动作数并改变配比后差值为 +0.0127 mm，区间跨零。下一步检查触限且反转时最优候选的排序。

## 4F-6 动作效应预测与决策质量 · 开发集二次分析完成

[分析报告](../experiments/04f6_ranking/README.md) · [配对区间](../experiments/04f6_ranking/effects.csv) · [交互案例](../experiments/04f6_ranking/explore.html)

沿用 4F-5 的冻结预测。GRU 加入 JEPA 后，前两名排序准确率在三个种子上均下降，平均下降 2.71 个百分点。MLP 加入 JEPA 后排序平均提高 1.24 个百分点，但错选代价上升。GRU-JEPA 的总损失有 75.53% 来自选中第三名及以后的动作，边界附近尚未显示稳定优势。建议独立检验高外力触限后的间距高估。

## 4F-7 机械限位下的大外力效应高估 · 独立开发验证完成

[研究报告](../experiments/04f7_saturation/README.md) · [配对区间](../experiments/04f7_saturation/effects.csv) · [交互回放](../experiments/04f7_saturation/replay.html)

在 3,200 组新场景上复用冻结模型。5 N 触限时，GRU-JEPA 对 4.5→5 N 间距变化平均高估 1.226 mm，识别出 8.83% 的平台和 46.57% 的反转。普通网络也存在高估。事后分层显示，两档均只有轻滑块触限的 650 个组合贡献了 GRU-JEPA 在触限组有符号增量偏差总和的 60.1%。下一轮应在新样本中验证这一机制，分别分析两块滑块的运动与触限时间。

## 4F-8 分段动力学与端点误差 · 独立开发验证完成

[研究报告](../experiments/04f8_dynamics/) · [误差归因](../experiments/04f8_dynamics/effects.csv) · [分支回放](../experiments/04f8_dynamics/replay.html)

两档都仅轻块触限时，GRU-JEPA 对轻块增量的高估比对重块增量的低估多 2.487 mm，三个种子同向，替换终点检验也指向轻块。两档下均近静止的子组未显示明确主导项。下一轮建议检验冻结表征中能否读出触限与剩余行程，并与当前终点预测对照。

## 4F-9 触限信息的线性可读性 · 独立开发验证完成

[实验报告](../experiments/04f9_probe/) · [配对结果](../experiments/04f9_probe/effects.csv) · [交互案例](../experiments/04f9_probe/explore.html)

冻结表征可以线性读出轻块触限信息。GRU-JEPA 相对完整原始输入的平衡准确率提高 0.858 个百分点，未达预设幅度。辅助分析显示，两个骨干加入 JEPA 后都更常把真实触限的世界排在前面，但余量回归误差都增大了。下一轮应在新组中复核排序改善能否转化为逐例阈值判断与连续物理量预测。

## 4F-10 相对排序与绝对物理量 · 独立复验完成

[实验报告](../experiments/04f10_rank/) · [判据](../experiments/04f10_rank/DESIGN.md) · [配对区间](../experiments/04f10_rank/effects.csv) · [交互回放](../experiments/04f10_rank/replay.html)

在新场景上冻结模型与探针，两种骨干的触限排序优势重现。回归探针的误差在 MLP 的一个种子下降，未满足预设的跨骨干、跨种子一致性。用同一原模型终点预测比较全部 32,327 对可排序样本，加入 JEPA 后排序和毫米误差均改善，但两侧都触限时排序平均下降。下一步应控制读出目标和起点信息，检验直接估计余量与预测位移再换算余量之间的差异。

## 4F-11 从触限判断到选力决策 · 独立验证完成

[实验报告](../experiments/04f11_transfer/) · [判据](../experiments/04f11_transfer/DESIGN.md) · [配对区间](../experiments/04f11_transfer/effects.csv) · [交互回放](../experiments/04f11_transfer/replay.html)

GRU-JEPA 的触限排序与选力响应相差 78.82 个百分点，95% 配对区间为 [76.78, 80.79]，三个种子差值均超过预设的 50 个百分点。普通网络也出现类似差距。坐标对照可降低绝对误差，所测共享偏置校正增加了全体损失。替换轻块终点的影响远大于替换重块，下一步应拆分轻块两档力的位移误差并检验首次触限时刻的影响。

## 4F-12 触限时间与持续翻转 · 独立验证完成

[实验报告](../experiments/04f12_timing/) · [事前设计](../experiments/04f12_timing/DESIGN.md) · [配对差值](../experiments/04f12_timing/comparisons.csv) · [逐帧回放](../experiments/04f12_timing/replay.html)

GRU-JEPA 在负侧选错与选对时，快速翻转占比相差 −9.84 个百分点，95% 配对区间 [−13.38, −6.28]。按物理延迟分组，晚翻转组更易错选，且终点优势较小，4.5 N 同样触限的比例较低。建议用新开发样本匹配这些条件，检验翻转时间与决策误差的关系能否保持。
