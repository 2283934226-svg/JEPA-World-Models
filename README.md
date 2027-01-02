# JEPA World Models

**Physical Representation Learning and Counterfactual Reasoning in JEPA-Based World Models**

基于联合嵌入预测架构的世界模型物理表征与反事实推理研究

[实验四 · 水平滑块](experiments/04_slider/) · [研究设计](research/) · [历史研究与实验一至三](https://github.com/2283934226-svg/JEPA-World-Models/tree/background-research)

在 MuJoCo 中，两块滑块过去的运动完全相同时，模型能否预测换一种外力会发生什么，并选出让两块滑块分得最开的动作？**选力损失**是最优动作与所选动作的真实终点间距之差，越小越好。本系列采用自研 JEPA 模型，未使用官方 Fast-JEPA 权重。

**图表导航**　[4F-12 触限与翻转时间](#chart-4f12) · [4F-11 触限与选力](#chart-4f11) · [4F-10 相对排序与绝对量](#chart-4f10) · [4F-9 线性探针](#chart-4f9) · [4F-8 端点误差](#chart-4f8) · [4F-7 触限与高估](#chart-4f7) · [4F-6 动作排序](#chart-4f6) · [4F-5 难度匹配](#chart-4f5) · [4F-4 限位信息](#chart-4f4) · [4F-3 冻结表征](#chart-4f3) · [4F-2 响应互换](#chart-4f2)

[4F 固定试探](#chart-4f) · [4E 分布外推理](#chart-4e) · [4D 非线性限位](#chart-4d) · [4C 辅助目标](#chart-4c) · [4B 主动选力](#chart-4b) · [4A 物理表征](#chart-4a)

<a name="chart-4f12"></a>

## 最新结果 · 4F-12 轻块触限后，最优外力何时翻转？

[研究报告](experiments/04f12_timing/) · [设计与判据](experiments/04f12_timing/DESIGN.md) · [区间及逐种子数据](experiments/04f12_timing/effects.csv) · [逐帧回放](experiments/04f12_timing/replay.html)

在 883 对困难场景中，真实最优外力在轻块触限后翻转，延迟中位数为 7 ms。GRU-JEPA 错选 5 N 的测量中，85.66% 在触限后 10 ms 内翻转。选对时该比例为 95.50%，快速翻转不能单独解释错误。全体真实触限分支上，冻结特征的线性探针能以 4.92 ms 的平均绝对误差读出首次触限时间。困难样本上，轨迹探针漏判了 62.80% 的翻转。

![4F-12 物理曲线、分组错误率与双侧决策](experiments/04f12_timing/results.png)

<a name="chart-4f11"></a>

## 4F-11 从触限判断到选力决策

[研究报告](experiments/04f11_transfer/) · [设计与判据](experiments/04f11_transfer/DESIGN.md) · [区间及逐种子数据](experiments/04f11_transfer/effects.csv) · [可切换终点真值的回放](experiments/04f11_transfer/replay.html)

6,400 组独立开发场景中，842 对满足两边最优力相反且 5 N 仅一侧轻块触限的筛选条件。GRU-JEPA 的触限排序正确率为 95.66%，选力响应正确率为 16.84%，两边都选对的比例为 4.44%。仅将轻块终点预测替换成仿真真值后，双侧选对率升至 82.33%，仅替换重块时为 8.28%。两项替换只用于诊断。原模型在全体场景中的单侧选力准确率为 83.72%。

![4F-11 触限排序、选力响应和终点替换诊断](experiments/04f11_transfer/results.png)

<a name="chart-4f10"></a>

## 4F-10 相对排序与绝对物理量

[研究报告](experiments/04f10_rank/) · [逐种子结果](experiments/04f10_rank/scores.csv) · [配对区间](experiments/04f10_rank/effects.csv) · [同一余量的两种评分](experiments/04f10_rank/quantity.png) · [仿真回放](experiments/04f10_rank/replay.html)

冻结模型和 4F-9 的探针，使用 6,400 组新开发场景。在仅一方触限的 2,254 对中，加入 JEPA 后，MLP 和 GRU 的触限排序正确率分别提高 5.03 和 3.41 个百分点，三个种子同向。余量回归探针的平均误差增大，但 MLP 在种子 2702 的误差下降，预设联合判据未通过。原模型终点误差平均减少 0.076 和 0.081 mm。

![4F-10 触限排序、余量误差与逐种子验证](experiments/04f10_rank/results.png)

<a name="chart-4f9"></a>

## 4F-9 冻结表征中的触限信息

[研究报告](experiments/04f9_probe/) · [五种方法和对照](experiments/04f9_probe/summary.csv) · [区间与种子](experiments/04f9_probe/effects.csv) · [交互案例](experiments/04f9_probe/explore.html)

用 3,200 个新孪生组拟合线性探针，另取 3,200 组独立评测。GRU-JEPA 表征的触限平衡准确率为 97.36%，比完整原始输入高 0.86 个百分点，未达到预设的 1 个百分点。对触限结果不同的 1,121 对孪生世界，加入 JEPA 后，MLP 和 GRU 的排序正确率分别提高 5.69 和 4.03 个百分点。但两种骨干对剩余行程的线性回归误差均增大。

![4F-9 触限信息与连续动作效应](experiments/04f9_probe/results.png)

<a name="chart-4f8"></a>

## 4F-8 机械约束下的分段动力学

[研究报告](experiments/04f8_dynamics/) · [五种方法](experiments/04f8_dynamics/summary.csv) · [配对区间](experiments/04f8_dynamics/effects.csv) · [分支回放](experiments/04f8_dynamics/replay.html)

3,200 组新开发场景中，613 个组合在两档外力下均仅轻块触限。加力后，轻块终点平均回退 0.158 mm，GRU-JEPA 却预测前进 3.125 mm。诊断时仅将轻块预测换成真值，间距变化的平均绝对误差下降 73.1%，只换重块下降 10.0%。主要差异集中在较晚触限的组合。两档下轻块都已近静止的 59 个组合中，尚无法判定哪块贡献更大。

![4F-8 分解轻重滑块的预测误差](experiments/04f8_dynamics/results.png)

<a name="chart-4f7"></a>

## 4F-7 机械限位下的大外力效应高估

[实验报告](experiments/04f7_saturation/) · [五种方法汇总](experiments/04f7_saturation/summary.csv) · [配对区间](experiments/04f7_saturation/effects.csv) · [轻重滑块分解](experiments/04f7_saturation/mechanism.png) · [交互回放](experiments/04f7_saturation/replay.html)

3,200 组独立开发场景中，5 N 触限的 3,822 个世界与限位组合来自 1,514 个孪生组。从同一初态分别施加 4.5 N 和 5 N，真实间距平均缩小 0.975 mm，GRU-JEPA 却预测增大 0.251 mm。四个神经网络都高估了加力收益，尚无证据表明 JEPA 在两个骨干、三个种子上都加重了高估。

![4F-7 触限后的增量偏差、平台与反转识别](experiments/04f7_saturation/results.png)

<a name="chart-4f6"></a>

## 4F-6 动作效应预测与决策质量

[分析报告](experiments/04f6_ranking/) · [五种方法汇总](experiments/04f6_ranking/summary.csv) · [逐种子与分层结果](experiments/04f6_ranking/scores.csv) · [配对区间](experiments/04f6_ranking/effects.csv) · [交互案例](experiments/04f6_ranking/explore.html)

本轮复用 4F-5 的冻结预测，分析 3,200 组开发场景中的 230.4 万次决策。加入 JEPA 辅助目标后，GRU 区分真实最优与次优动作的准确率在三个种子上均下降，平均下降 2.71 个百分点。MLP 的排序准确率平均提高 1.24 个百分点，但平均选力损失上升。

GRU-JEPA 的总损失有 75.53% 来自选中真实排名第三或更低的动作。下载交互页后可离线切换 36 个案例和五种方法，对照十种外力的预测间距与 MuJoCo 真值。

![4F-6 动作排序与选力损失分解](experiments/04f6_ranking/results.png)

<a name="chart-4f5"></a>

## 4F-5 匹配触限率与最优动作反转率

[研究报告](experiments/04f5_match/) · [匹配核查](experiments/04f5_match/balance.csv) · [逐种子数据](experiments/04f5_match/seeds.csv) · [配对区间](experiments/04f5_match/effects.csv) · [交互回放](experiments/04f5_match/replay.html)

在 3,200 组新开发场景中，我们沿用 4F-4 的三种子模型，将 128、152、180 mm 三档的触限率统一为 33.33%，最优动作反转率统一为 66.67%。GRU-JEPA 平均比 GRU 多损失 0.0320 mm，三个种子中两次改善、一次变差。主比较没有达到预设的改善标准。

![4F-5 匹配结果和种子差异](experiments/04f5_match/results.png)

下载回放 HTML 后可离线查看同一物理世界中五种方法的选力和真实仿真轨迹。运行环境和复核步骤见[报告](experiments/04f5_match/README.md)。逐次决策与损失已保存在 decisions.npz，逐动作预测缓存可运行 infer5.py 重新生成。

<a name="chart-4f4"></a>

## 4F-4 机械限位与动作效应

[研究报告](experiments/04f4_limits/) · [五种方法汇总](experiments/04f4_limits/summary.csv) · [逐种子数据](experiments/04f4_limits/seeds.csv) · [物理难度](experiments/04f4_limits/physical.csv) · [训练与仿真回放](experiments/04f4_limits/replay.html)

在训练未见的三档限位上，GRU-JEPA 得到正确限位时，平均选力损失为 0.5178 mm。隐藏限位时为 0.8916 mm，打乱限位时为 1.3317 mm。五种方法都受益于正确的限位信息。但在 180 mm 外推档，只有 9/400 个世界触限，因此 4F-5 进一步匹配了物理难度。

![4F-4 五种方法在真实、隐藏和错排限位下的选力损失及动作效应](experiments/04f4_limits/results.png)

<a name="chart-4f3"></a>

## 4F-3 冻结表征与机械限位

[4F-3 实验报告](experiments/04f3_heads/) · [逐种子数据](experiments/04f3_heads/seeds.csv) · [独立限位对照](experiments/04f3_heads/physics.csv) · [训练与仿真回放](experiments/04f3_heads/replay.html)

在 200 组开发场景中，冻结 GRU-JEPA 的融合表征后，差值头比直接间距头降低了 0.4877 mm 的平均选力损失，仍比原头高 0.2670 mm。单独将最终执行的行程上限从 118 mm 放宽到 300 mm，两个世界没有共同最优力的场景由 59 组降到 10 组。模型没有接收新限位信息。

![4F-3 评分头和机械限位对照](experiments/04f3_heads/results.png)

下载回放文件后用浏览器打开，可切换模型、种子、外力与物理世界。复现时先按[运行说明](experiments/04f3_heads/README.md#运行与复核)配置环境，把示例中的 Python 路径替换为自己的解释器路径。

<a name="chart-4f2"></a>

## 4F-2 互换试探响应，检验信息价值

[研究报告](experiments/04f2_diagnosis/) · [五种方法汇总](experiments/04f2_diagnosis/summary.csv) · [逐种子数据](experiments/04f2_diagnosis/seeds.csv) · [线性探针](experiments/04f2_diagnosis/probe.csv) · [四页讨论稿](output/pdf/JEPA-4F2-diagnosis.pdf)

在 200 组开发场景中，保持动作和运动历史不变，只互换两个世界的试探响应。输入标准化后，给 GRU-JEPA 正确响应时，平均选力损失比互换响应时高 0.0346 mm。相同条件下，十近邻（10NN）的损失降低了 0.1519 mm。

![4F-2 五种方法的选力损失与响应匹配收益，十近邻的平均收益为正](research/figures/4f2.png)

<a name="chart-4f"></a>

## 4F 短时试探与等时等待

[研究报告](experiments/04f_probe/) · [实验方案](research/04F-protocol.md) · [五种方法汇总](experiments/04f_probe/summary.csv) · [执行与复核](experiments/04f_probe/RUN.md)

在 600 组正式评估场景中，先改变外力试探 60 ms，相比等时等待，GRU-JEPA 的平均选力损失仅降低 0.0017 mm。场景配对 95% 区间为 [−0.0086, +0.0117] mm，低于预定的 0.05 mm 改善目标。

![4F 固定试探相对等时等待的选力收益和动作切换率](experiments/04f_probe/comparison.png)

<a name="chart-4e"></a>

## 4E 分布外物理推理

[4E 完整报告与复现](experiments/04e_ood/) · [首批结果](experiments/04e_ood/summary.csv) · [第二批复测](experiments/04e_ood/replication.csv)

两批共 1200 对新滑块。加入本地 JEPA 辅助目标后，GRU 的平均选力损失下降，MLP 的损失上升。固定 5 N 总体平均损失最低，在低摩擦环境中却仅有 3/120 个首批场景最优。另有 41/120 组孪生场景具有相同历史和不同最优动作。

![分布外选力对照](experiments/04e_ood/results.png)

<a name="chart-4d"></a>

## 4D 非线性运动与机械限位

[研究报告](experiments/04d_nonlinear/) · [逐种子数据](experiments/04d_nonlinear/scores.csv) · [规则与近邻对照](experiments/04d_nonlinear/policies.csv) · [配对区间](experiments/04d_nonlinear/effects.csv)

在 120 对留出滑块上，固定 5 N 在关闭限位时命中最优动作 102 次，加入 118 mm 软限位后只命中 50 次。4B 中始终最优的最大力变化规则，在这里命中 48 次。

![4D 机械限位下固定外力、近邻和学习模型的选力对照](experiments/04d_nonlinear/results.png)

<a name="chart-4c"></a>

## 4C JEPA 辅助目标的独立贡献

[研究报告](experiments/04c_factorial/) · [逐种子数据](experiments/04c_factorial/scores.csv) · [配对区间](experiments/04c_factorial/effects.csv)

分别在 MLP 和 GRU 上加入 JEPA 辅助目标，同一骨干共享初始化和样本顺序。GRU 的最优动作命中率平均提高 1.11 个百分点，位移差的平均绝对误差也增加了 0.0480 mm。命中率提高并不保证预测更准确。

![4C 加入 JEPA 后两种骨干的命中率变化和位移差预测误差变化](research/figures/4c.png)

<a name="chart-4b"></a>

## 4B 从相同运动历史中主动选力

[研究报告](experiments/04b_active/) · [逐种子数据](experiments/04b_active/scores.csv) · [选力记录](experiments/04b_active/decisions.csv) · [候选动作预测](experiments/04b_active/predictions.csv)

在 120 对留出滑块上，选择与初始外力相差最大的候选力，120 次全部命中最优动作。固定 5 N 只命中 69 次。简单的力差规则就能完成这项任务，因此仅凭高命中率还无法判断模型是否学到了质量和摩擦。

![4B 三种网络和三种规则的最优外力命中率与平均分离间距](research/figures/4b.png)

<a name="chart-4a"></a>

## 4A 物理表征

[研究报告](experiments/04_slider/) · [三种子结果](experiments/04_slider/summary.csv) · [匹配轨迹物理对照](experiments/04_slider/matched_control.csv)

用线性探针从冻结表征中读出质量和摩擦。外力可见时，JEPA 的质量平均绝对误差从单帧的 0.433 kg 降至 4 帧的 0.302 kg，增加到 16 帧后回升至 0.336 kg。本轮只留出外力序列，训练中已出现相同的质量和摩擦组合。

![4A 不同历史长度和外力可见条件下的质量、摩擦读出误差](experiments/04_slider/history.png)

[实验索引与研究逻辑](research/experiment-map.md) · [设计与结项模板](research/experiment-template.md) · [4B、4C、4F-2 绘图脚本](research/figures/plot.py)

## 历史资料

旧版完整目录、OmniHand 3 仿真、Fast-JEPA 参考代码、模型权重、原始数据、报告和录像保存在 [background-research 分支](https://github.com/2283934226-svg/JEPA-World-Models/tree/background-research)。[历史索引](https://github.com/2283934226-svg/JEPA-World-Models/blob/background-research/HISTORY.md) 和 [反事实配对表](https://github.com/2283934226-svg/JEPA-World-Models/tree/background-research/data) 可直接查阅。
