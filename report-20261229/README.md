# 12 月 29 日 · 物理信息与动作选择

[七页图册](../output/pdf/OmniHand3-JEPA.pdf) · [可编辑表格](../output/pdf/OmniHand3-charts.html) · [高清图](../output/pdf/OmniHand3-figures) · [校验清单](../SHA256SUMS-20261229)

本地 MuJoCo 开发场景，训练种子 2701、2702、2703。未使用冻结测试集。近期试验采用本地接触状态模型，未完成官方 Fast-JEPA Cube 复现。

|研究问题|样本与对照|主要观察|
|---|---|---|
|[实验一](../linear_probe/) 能否读出成败|576 条轨迹，留一物体|起抬门控表征的完整抓放 AUROC 为 JEPA 0.768，MLP 0.758。该指标衡量排序能力。|
|[时间探测](../temporal_probe/) 何时读出质量|复用上述轨迹，持续搬运子集 321 条|960 ms 的质量 MAE 为 JEPA 12.52 g，MLP 10.22 g。子集偏向稳持。|
|[实验二](../collapse2/) 表征分散度能否改善控制|144 个场景 × 5 个物理分支，六组各 432 次选择|各组成功 199 或 200 次，未见稳定提升。|
|[实验三](../counter3/) 动作改变会怎样|144 个场景 × 6 个分支，另有 48 组独立补测|JEPA 和 MLP 三种子各平均成功 70/144。固定腕转成功 71/144。JEPA 集成判断出全部 19 个腕转获益案例，漏掉全部 5 个受损案例。|

实验三采用离线分支评分。手指关节目标改变不保证受力改变，中指卸力尚未有效验证。下一步应验证实际承重变化及反向风险。试跑分支 pilot、临时日志与缓存未纳入归档。

## 复核方式

本地 ZIP 是本次新增研究资料包。完整项目依赖见同一 Git 标签下的 lift_gate 等目录。仿真另需原机器的手模型资产和 Python 环境。各目录 README 说明分析步骤。仓库根目录运行 sha256sum -c SHA256SUMS-20261229 可校验本批资料。安装 NumPy、Matplotlib、ReportLab 和 Noto Sans CJK 字体后可运行 python3 report-20261229/fig.py 重绘图册。

## 官方模型复现准备

[官方源码版本](https://github.com/DeepCybo-PhysAI/Fast-JEPA/tree/6d61766a952e567e4a165553d04d3ffe6b9de9e3) · [Cube 数据](https://huggingface.co/datasets/quentinll/lewm-cube)

Cube 压缩包 46,184,624,478 字节，超过此前 20 GB 下载额度。未下载数据或官方权重。以下命令仅为后续计划，需另备解压、训练空间及可用的 CUDA 环境。在官方仓库根目录执行。

```bash
bash scripts/install.sh
bash scripts/check_environment.sh --gpu
export STABLEWM_HOME="$PWD/cache"
bash scripts/prepare_data.sh --tasks cube --dry-run
bash scripts/prepare_data.sh --tasks cube
for seed in 0 42 3072; do
  bash scripts/train.sh cube "$seed"
  bash scripts/eval.sh cube "$STABLEWM_HOME/checkpoints/fast_cube_s${seed}_e1/weights_epoch_1.pt" 42
done
```

官方基准的训练种子与本地对照不同。复现后仍需适配 OmniHand 的观测与动作空间。
