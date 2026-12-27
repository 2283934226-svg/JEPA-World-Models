# OmniHand 3 抓放研究阶段归档 · 2026 年 12 月 23–27 日

[阅读七页中文报告](OmniHand3-JEPA-20261227.pdf) · [GitHub 版本](https://github.com/2283934226-svg/OmniHand3-JEPA/tree/2026-12-27)

**汇报主线**　当前视觉距离没有稳定排出可行抓法。随机排列缓解候选编号依赖，但成功数几乎不变。高层接触反馈在 432 对中挽回 3 场，新增失败 8 场。建议先保留近邻基线，检验接触风险评价和更早的闭合阶段反馈。

## 展示顺序

1. [八组对照视频](../visual_compare/matched.webm) 与 [基线表](../visual_compare/summary.csv)。重点看同场成功与失败的区别。
2. [视觉与编号干预](../robustness_1227/old.webm) 和 [新尺寸](../robustness_1227/new.webm)。这是第一阶段，编号是离散抓法输入，三个种子共用同一批场景。
3. [原尺寸反馈配对](../feedback_1227/old.webm) 和 [新尺寸反馈配对](../feedback_1227/new.webm)。第二阶段采用编号和实际动作参数联合编码。每段先放视觉组，再放反馈组。两个视频分别包含正反案例，均按结局挑选，不能估计整体成功率。

## 复核材料

| 报告内容 | 原始记录与汇总 |
|---|---|
| 历史纠错与 V12、V13 | [12 月 26 日记录](../report-20261226/ARCHIVE_NOTES_20261226.md)、[双筷复测](../jepa-v11/paired.csv)、[V13](../jepa-v13/scores.csv) |
| 八组主测试与候选覆盖 | [576 次测试](../visual_compare/test.jsonl)、[四动作复核](../visual_compare/audit4.csv) |
| 三个种子与视觉干预 | [原尺寸](../robustness_1227/summary_old.csv)、[新尺寸](../robustness_1227/summary_new.csv) |
| 编号、视觉距离与实际成败 | [顺序效应](../feedback_1227/order_effect.csv)、[同场排序](../feedback_1227/distance_summary.csv)、[闭环选择](../feedback_1227/chosen_summary.csv) |
| 接触反馈 | [分种子汇总](../feedback_1227/feedback_summary.csv)、[432 对结果](../feedback_1227/paired_results.csv) |

从解压目录运行以下命令检查文件校验值和数据一致性。统计脚本需要 Python 3 和 NumPy，无需连接机器人。重新训练依赖本机 MuJoCo 项目和 Python 环境，参见各实验目录 README。归档中没有虚拟环境。原始接触信号为模拟器估计值，未经硬件验证。

```bash
sha256sum -c MANIFEST.sha256
python3 report-20261227/verify.py
```

报告生成脚本 make.py 采用 Cairo、Pango 和 Noto Sans CJK SC 字体。主要代码、权重、训练图像、候选库、CSV、逐场日志、视频和历史勘误一同保存。反馈训练目录的 old.jsonl、new.jsonl 是上一阶段四动作数据副本，不能重复计数。
