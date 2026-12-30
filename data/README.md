# 数据目录与使用约定

[研究设计](../research/README.md) · [仓库首页](../README.md)

## 已有数据

| 数据 | 观察单位 | 使用限制 |
|---|---|---|
| [物理标签](../linear_probe/labels.csv) · [线性读出](../linear_probe/metrics.csv) | 576 条轨迹，8 个物体规格 | 线性探针按物体留出，旧编码器可能见过这些规格 |
| [时序汇总](../temporal_probe/summary.csv) · [配对差](../temporal_probe/paired.csv) | 同一批轨迹，间隔 80 ms | 持续搬运的 321 条是事后筛选子集 |
| [消融汇总](../collapse2/summary.csv) | 六组各 432 次选择 | 三个种子复用 144 个场景 |
| [原始干预](../counter3/raw/) · [模型预测](../counter3/predictions.csv) | 144 个闭合状态，各六个动作 | 四折按物体留出。其他实验的同号场景不能直接合并 |
| [动作覆盖复核](../candidates4/validation.csv) | 72 个同尺寸新场景 | 事后可达上限。仅 1 组存在成功且峰值不超过 12 N 的新候选，阈值只作仿真诊断 |

## 干预配对表

[intervention_pairs.csv](intervention_pairs.csv) 是从实验三导出的分析数据。每行将一个干预与同一状态的立即起抬基线配对。每个基线复用五次。行数 720，独立起始状态数 144。分折时至少按场景分组，研究跨物体迁移时按物体分组。

| 字段 | 含义 |
|---|---|
| case、object、pose | 实验三场景编号、物体规格、抓姿编号 |
| mass_g、friction | 质量（克）和摩擦系数。仿真真值只用于标注与分层分析 |
| state_sha256 | 闭合结束后的 MuJoCo 积分状态摘要。每个场景六个分支一致 |
| action_id、intervention | 1 拇指滚转 +0.04 rad，2 中指 PIP −0.04 rad，3 腕转 +5°，4 延迟 80 ms，5 无名指 PIP +0.06 rad。关节指令无法保证实际受力改变 |
| baseline_ok、intervention_ok | 原动作与干预动作的完整任务成败，成功为 1 |
| delta_ok、delta_stable、delta_risk | 干预结果减去基线结果。前两项 +1 表示改善，风险 +1 表示新增重叠超限 |
| JEPA_delta_p_*、MLP_delta_p_* | 扩展模型三种子平均概率的差，单位为概率，乘 100 得百分点 |

模型输出、结果标签和物理真值应与推理输入隔离。对新模型做验证时不能把这张表直接作为输入特征。干预表不含另行补测的姿态、原门控模型或冻结集。

## 重建与校验

[sources.csv](sources.csv) 记录本页主要表格与 144 个原始分支文件的字节数和 SHA-256。它只覆盖本批研究索引。保留实验目录原有校验清单。执行下列命令前先确认本地来源文件未被修改。

```bash
python3 data/build.py --check
# 有意更新衍生表时执行
python3 data/build.py
```
