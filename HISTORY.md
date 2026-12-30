# OmniHand 3 + Fast-JEPA 抓放研究（2026-12-21 → 12-29）

灵巧手（OmniHand 3 / O10）在 MuJoCo 与真机上的抓取-搬运-放置研究。
目标：让右手能**安全、快速地抓取并放置未知物体**（形状/重量/位置变化）。

## 12 月 29 日 · 抓姿与候选动作覆盖

[实验记录](candidates4/) · [接触点录像](candidates4/comparison.webm) · [新场景对照](candidates4/validation.csv) · [校验清单](candidates4/SHA256SUMS)

在原 144 个开发场景中，分两轮补测后，至少有一个动作成功的场景从 82 个增至 135 个。另取同尺寸的 72 个新场景，每组固定六个候选，覆盖数从 42 增至 65。新组仅 1 个场景有成功动作同时通过 12 N 峰值筛查。以上为事后覆盖率，模型自主选取和实机安全性均未验证。

## 12 月 29 日 · 线性探测、表征消融和反事实动作预测

[研究摘要与复现计划](report-20261229/) · [图册](output/pdf/OmniHand3-JEPA.pdf) · [逐场景数据](counter3/predictions.csv)

实验三中，JEPA 和 MLP 三种子平均成功次数均为 70/144，固定腕转为 71/144。结果限于开发场景与本地模型。

## 12 月 28 日 · 不规则九棱柱，1,000 对场景

[实验报告](prism1000/) · [配对数据](prism1000/pairs.csv) · [场景及权重摘要](prism1000/plan.json) · [校验清单](prism1000/SHA256SUMS)

同一物体、同一训练种子 2701，随机改变起点、朝向和放置目标。MLP 成功 999/1000，JEPA 成功 998/1000。仅一对成功结果不同，无法据此判定优劣。独立统计本轮 2,000 次，不含先前试抓或 100 对先导试验。两对原始相机图像摘要不同，排除后结论不变。

## 12 月 28 日 · 胶囊抓取的减速阶段与自主起抬

[分阶段减速试验](phase_idm/) · [自主起抬试验](lift_gate/) · [接触点视频](lift_gate/lift.webm) · [逐场决策](lift_gate/decisions.csv)

两组实验沿用训练种子 2701、2702、2703 和 36 个胶囊场景，每场两种抓姿。抬升前 240 ms 限制手指闭合速度后，成功数由 189/432 增至 198/432，重叠超限由 190 次降至 182 次，滑移超过 6 mm 的回合由 78 增至 82。

在该减速方案下，自主起抬平均等待 36.85 ms，成功 201/432 次。固定等待 80 ms 成功 206/432 次。自主组 JEPA 成功 103/216 次，MLP 成功 98/216 次，配对差值的 95% 区间覆盖零。当前证据不足以确认自主决策优于固定等待或 JEPA 稳定领先。两轮共用基线，请勿将回合数视为独立样本。归档校验命令为 `sha256sum --check --quiet SHA256SUMS-20261228-lift`。

## 12 月 28 日 · 多时间尺度目标、逆动力学与物理约束

[本轮结论与方法](physical_idm/README.md) · [逐种子统计](physical_idm/results.csv) · [物理约束视频](physical_idm/physical.webm) · [混合控制视频](physical_idm/hybrid.webm)

在 MuJoCo 中复测了五种控制方案，每种 648 回合。胶囊双姿态组汇总三个训练种子和两种模型，混合控制使成功数从 155/432 增至 189/432，重叠超限从 206 次降至 190 次，但滑移超过 6 mm 的回合从 21 增至 78。混合控制下 JEPA 成功 95/216，MLP 成功 94/216。没有证据表明 JEPA 在这里稳定领先，也没有一种方案同时降低握力峰值、滑移和重叠超限。

| 实验 | 可复核内容 |
|---|---|
| [接触前自主选姿](pose_risk/) | 12 个候选动作、早期和全程风险分数 |
| [滑移预测](slip_control/) | 80 ms 位移预测、腕部与手指反馈 |
| [逆动力学模型](idm/) | 四路动作反推和腕角目标消融 |
| [多时间尺度目标预测](horizon_idm/) | 80、320、640 ms 目标、单步对照、共用 IDM |
| [物理约束](physical_idm/) | 原始轨迹、碰撞分类、配对统计、接触点回放 |

各阶段共享部分场景和基线，回合数不能直接相加。使用本地状态空间 JEPA 和仿真真值，未验证真机安全性。归档含权重、训练与评测脚本、数据及七段回放。原始机器人资产与 Python 环境需另备。可在仓库根目录运行 `sha256sum --check --quiet SHA256SUMS-20261228` 校验文件。

## 12 月 27 日 · 稳定初态与曲面抓姿校准

[实验与复核](stable_grasp/) · [中文报告](stable_grasp/OmniHand3-Stable-Grasp.pdf) · [接触回放](stable_grasp/new.webm)

椭球 740 ms 内无手漂移达到 5 mm 的场景由 21/36 降至 0/36。校准后固定控制 58/72，单步加记忆 MLP 178/216，JEPA 168/216。配对区间覆盖零。四种规格参与过姿态校准，尚不能证明未见形状泛化。

## 12 月 27 日 · 多时间尺度、历史记忆与无手对照

[三页报告](horizon_memory/OmniHand3-Horizon-Memory.pdf) · [实验与复现说明](horizon_memory/) · [接触诊断慢放](horizon_memory/contact_audit.webm) · [新尺寸回放](horizon_memory/new.webm) · [原尺寸胶囊](horizon_memory/old.webm) · [统计表](horizon_memory/results.csv)

三种子主对照共 3888 次。新尺寸组，单步 JEPA 和单步加记忆均为 107/216，多尺度加记忆为 85/216。同权重仅用 80 ms 评分回升至 103/216。另有无手对照发现，18 个新尺寸椭球场景中有 12 个在闭合前自行偏移至少 5 mm，最短轴竖直后为 0 个。

[固定归档 2026-12-27-horizon-memory](https://github.com/2283934226-svg/OmniHand3-JEPA/tree/2026-12-27-horizon-memory/horizon_memory)

## 12 月 27 日 · 接触前运动预测与腕指控制

[中文报告](precontact/OmniHand3-Precontact.pdf) · [接触点回放](precontact/new.webm) · [逐组结果](precontact/results.csv) · [预测误差](precontact/prediction.csv) · [实验方法与复现](precontact/) · [上一轮闭合调速](motion_jepa/)

使用种子 2701、2702、2703 完成 2160 次 MuJoCo 闭环测试。调姿与调速同时启用时，MLP 和 JEPA 各成功 231/432 次。新尺寸组 JEPA 的位移预测误差更小，但抓放成功数为 101/216，MLP 为 107/216。这里使用仿真位姿和状态空间 JEPA，尚未验证实机表现。

[固定版本 2026-12-27-precontact](https://github.com/2283934226-svg/OmniHand3-JEPA/tree/2026-12-27-precontact) · [116 个归档文件的 SHA-256 清单](precontact/SHA256SUMS.txt)

## 12 月 27 日 · 导师汇报与配对复核

[阶段报告 PDF](report-20261227/OmniHand3-JEPA-20261227.pdf) · [视频及研究数据索引](report-20261227/) · [视觉与编号](robustness_1227/) · [距离与接触反馈](feedback_1227/)

随机排列平均降低了编号敏感性，成功数几乎不变。视觉距离未稳定选出可行抓法。432 对闭环试验中，高层反馈挽回 3 场，新增失败 8 场。以上结果限于本地 MuJoCo 适配与已知类别中的不同尺寸。

> 中文主记录（做了什么 / 困难 / 解决 / 进展）：
> [`docs/2026-12-23/ARCHIVE_NOTES_20261221-20261223.md`](docs/2026-12-23/ARCHIVE_NOTES_20261221-20261223.md)（12-21→12-23）
> 日报 PDF：`docs/2026-12-23/`（12-23）、`report-20261224/OmniHand3-JEPA-20261224.pdf`（12-24）。
> 历史（12-25）：`docs/2026-12-25/`、`report-20261225/OmniHand3-JEPA-20261225.pdf`。

## 12 月 26 日晚 · 视觉 Fast-JEPA 配对实验

[中文 PDF](visual_compare/report/OmniHand3-Visual-Fast-JEPA-20261226.pdf) · [研究发现](visual_compare/report/FINDINGS.md) · [五组配对视频](visual_compare/matched.webm) · [指标表](visual_compare/summary.csv) · [复现方法](visual_compare/) · [前期消融](comparability/)

72 场中，视觉 Fast-JEPA 通过 17 场，几何最近邻、PPO 和 MLP 各通过 48 场。视觉模型 67 场选同一固定抓法。单独关闭腕部附加调节后，四选一核验发现 18 场无成功候选，另有 37 场 JEPA 错过可行抓法。仅一个训练种子和已知类别中的新尺寸，结果限于本次 MuJoCo 适配。

## 12 月 26 日复核与专项训练

[中文报告](docs/2026-12-26/OmniHand3-JEPA-20261226.pdf) · [历史勘误](docs/2026-12-26/ARCHIVE_NOTES_20261226.md) · [V12](jepa-v12/) · [V13](jepa-v13/) · [接触点回放](jepa-v13/V13-contacts.webm)

V13 在已训练几何的新位置成功 24/36，固定首选 25/36。保留固定首选作为基线。旧标签保留当时快照，以下历史数据以 12 月 26 日勘误为准。

> **2026-12-26 勘误**  双筷 V11 前端严格通过 2/15。旧多物体搜索有平移单位和接触摩擦问题，历史成绩仅作追溯。81/96 为重置后离线覆盖，库外自搜 20/24 复用了测试场景。详见 12 月 26 日报告。

## 提交与标签

| tag | 日期 | 内容 | 关键结果 |
|---|---|---|---|
| `2026-12-21` | 12-21 | MuJoCo 仿真基线：PPO + 严格判据 + 多物体/侧抓/选角/负载 | 配对 180 组 113/180 → **130/180 (72.2%)** |
| `2026-12-22` | 12-22 | Fast-JEPA 对照 V1–V4 + 双筷专项 V9 | V4 完整 59/120；**结论：不替换现有控制器** |
| `2026-12-23` | 12-23 | 双专家 VLA + 未见物体泛化 + 335L/OmniHand 3 真机联调 | 双筷 V11 复测严格 2/15；未见直径 top-1 9/16；**首次真机抓-提-放** |
| `2026-12-24` | 12-24 | 多物体泛化 + per-object 候选搜索 + 几何生成器 | 13 物体 top-1 **33%→84–92%**；候选覆盖是关键杠杆 |
| `2026-12-25` | 12-25 | 32 物体库与插值尺寸 | 旧参数下 NN 19/24，自搜数据不独立 |
| `2026-12-26` | 12-26 | 双筷复核、V12 与 V13 | V12 44/72，V13 专项 24/36，测试集不同 |
| `2026-12-26-visual` | 12-26 晚 | 视觉模型与八组配对实验 | 576 次主测试，288 次四候选核验 |
| `2026-12-27` | 12-27 | 三种子复核、训练随机排列及接触反馈 | 432 对高层反馈实验，阶段报告及复核脚本 |

## 目录结构

```
docs/                 报告与中文主记录（2026-12-21 / 22 / 23 / 24 / 25）
mujoco/OmniHand/      12-21 的 MuJoCo 仿真工程（代码、assets、training、reports）
Fast-JEPA/            上游 Fast-JEPA 源码（FastWorldModel；来自公开仓库，含 LICENSE）
jepa-v4 … jepa-v9/    12-22 Fast-JEPA 实验（V1–V9）与数据/结果
hand-test/            V1–V3 抓笔实验（代码、数据、权重）
paired-run/           12-21/22 配对复测与对照
jepa-v10/ jepa-v11/   12-23 双筷判据修正 / 落地修正实验
omnihand-vla/         12-23/24/25 双专家结构、Fast-JEPA、多物体泛化、最近邻抓法、335L、真手控制与测试
report-20261222/      12-22 报告生成脚本与数据
report-20261223/      12-23 报告生成脚本；归档脚本
report-20261224/      12-24 报告生成脚本；归档脚本
report-20261225/      12-25 报告生成脚本；归档脚本
output/               GPT-Ada/Voyager 讨论稿 PDF
Voyager/              Voyager 申请草稿（未提交）
```

## 关键结果一览

- **仿真抓放基线**（12-21）：180 组配对 113/180 → 130/180；茶杯 69→79/80、笔 4→11/60、阶梯块 40/40。
- **Fast-JEPA 对照**（12-22）：V4 完整 59/120、去中间损失 65/120、固定动作 63/120、原参数 64/120 →
  证据不足以替换控制器；瓶颈是"有解但选错"（28/120）与"无可行抓法"（33/120）。
- **双筷**（12-23）：V9 严格 0/15（判据 bug）→ V10 2/15 → V11 2/15，搬运并放置 4/15。
- **未见物体泛化**：圆柱 400 条（5 直径 × 8 场景 × 10 动作），训练 50/62/72，测试未见 56/68 →
  top-1 **9/16 = 56.3%**（随机 10%）。
- **335L 相机**：盒子模板锁定 0.98 分、深度 831mm、54×78mm；18 帧 100% 稳定、std 0.5mm。
- **OmniHand 3 真机**：RS485 `/dev/ttyACM0` 460800；10 路关节与仿真一致；OPEN↔CLOSED 偏差 ≤0.023rad；
  **21:58 完成第一次完整抓-提-放**（200mA 停止、峰值 224mA、PIP 0.847、保持 3s、提起放回）；
  22:34 最后测试（435mA 停止、保持 3s、慢速张开、无掉线）。
- **多物体泛化**（12-24）：13 物体，全局 10 库动作 top-1 33%（穿透率 52%）
  → per-object 候选（每物体 K=4）top-1 **84–92%**（穿透率 12%）。模型没变大、没加数据、纯 CPU。
- **几何候选生成器**（12-24）：13 物体训的小 MLP 留一法 0/3（泛化不动）；最近邻复用 **87%**（强基线）；
  ellipsoid/capsule 等滑、圆物体仍难（换 seed 连 oracle 都 0/3、2/3）。
- **12-25 历史数据**  JEPA 单选 64/96，前两项独立重置后覆盖 81/96。八种插值尺寸 NN 为 19/24。旧摩擦和搜索扰动配置有误，未按新条件整批重训。

## 已知问题 / 限制

- 手侧 USB：闭合电流约 400–500mA 时 STM32 虚拟串口复位（手复位）；未根治。
  可靠做法是**电流触发停止**（224–435mA）。保护电流可设到 1000mA（曾到 807mA）。
- 5 指触觉恒为 0，只有掌心可读（73→267g）；抓取靠掌心触觉 + 电流 + 相机判断。
- 手/盒相对位置靠人工对齐（X2 Ultra 机械臂未接入）；真实相对位置超出仿真训练范围（±5.5mm）。
- 仿真结论（成功率等）不等于实机成功率；真实物体、重量、位置变化未做完整评测。

## 环境与复现

- Python 3.10；MuJoCo 3.3.7；torch 2.7.1+cpu；OpenCV；pyorbbecsdk（Orbbec SDK v2.10.6）。
- 仿真 venv：`/home/user/mujoco/OmniHand/.venv`；真机/相机/模型 venv：`hand-test/env`（未入库）。
- 真手：`pip install omnihand==1.1.13`（Agibot 官方 wheel；SDK 源码与 `sdk.zip` 未入库，约 690MB）
  + `pyserial`；udev 规则 `0483:5740` 0666；串口 `/dev/ttyACM0`。
- 相机：Gemini 335L，Orbbec SDK v2；`pyorbbecsdk.Context().query_devices().get_device_by_index(0)`。
- 主要入口：`omnihand-vla/` 下 `run.py`、`watch.py`、`grasp_final.py`、`grasp_auto.py`、`grasp_fast.py`；
  仿真 `mujoco/OmniHand/README.md`；12-22 实验见各 `jepa-v*/README.md`。

## 未入库的大文件（保留在原工作区与归档 zip）

- `*.webm` 视频（约 170MB）、`*.zip`（厂商 SDK、sim 包、归档）
- `mujoco/sim_mujoco-x86-v1.0.0-20260522/`（X2 MuJoCo 仿真包，约 257MB）
- `hand-test/env`、`omnihand-vla/agilink_omnihand_sdk-main`、`node_modules` 等环境目录
- 完整归档：`/home/user/mujoco/archives/2026-12-23/OmniHand3-JEPA-20261223.zip`、
  `/home/user/mujoco/archives/2026-12-24/OmniHand3-JEPA-20261224.zip`、
  `/home/user/mujoco/archives/2026-12-25/OmniHand3-JEPA-20261225.zip`

## 推送到自己的远程仓库

```bash
# 方式 A：从本机仓库直接推
cd /home/user/mujoco/archives/2026-12-23/git/OmniHand3-JEPA
git remote add origin git@github.com:<你的账号>/<仓库名>.git
git push -u origin main --tags

# 方式 B：用 git bundle（单文件）克隆后再推
git clone /home/user/mujoco/archives/2026-12-23/OmniHand3-JEPA-20261223.bundle OmniHand3-JEPA
cd OmniHand3-JEPA
git remote add origin git@github.com:<你的账号>/<仓库名>.git
git push -u origin main --tags
```

## 来源与致谢

- OmniHand 3 / O10 模型与控制：Agibot `agilink_omnihand_sdk`（Mulan PSL v2）。
- Fast-JEPA：DeepCybo 上游仓库（见 `Fast-JEPA/LICENSE`），仅作研究与对照。
- 所有结果由本项目的脚本在本地 MuJoCo/实机上产生；仿真与实机结论分别标注。
