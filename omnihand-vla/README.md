# omnihand-vla · 双专家 VLA 结构（MuJoCo 版）

依据《2026 具身大模型进展技术报告》第 20 页「通用模型、JEPA 预测器与近场 VLA 的协同机制」，
在 MuJoCo 里搭建的可运行双专家结构。**与 jepa-v5~v11 的实验轮次完全分开**，本目录只放 VLA 框架。

## 结构（对应第 20 页）

```
              task / instruction
                      │
   ┌──────────────────┴───────────────────┐
   │ 上层·规划层（异步低频）                 │
   │  general_model.py  通用模型·分解任务/重规划 │
   │  jepa_predictor.py JEPA 预测器·评估动作后果 │
   └──────────────────┬───────────────────┘
                      │ 子目标 / 候选动作排序
                      ▼
   ┌──────────────────────────────────────┐
   │ 下层·执行层（连续高频）                 │
   │  near_field_vla.py 近场 VLA·生成/执行动作 │
   │  controller.py     控制器·限位/安全停止   │
   └──────────────────┬───────────────────┘
                      ▼
        sim.py → MuJoCo（复用 jepa-v11 的 Wrist/Trial）
```

| 模块 | 角色 | 现状 | 替换点 |
|---|---|---|---|
| `general_model.py` | 通用模型（规划专家） | 脚本化规划器（front/middle/near 轮换） | π1 / GPT-Ada |
| `fast_jepa_predictor.py` | JEPA 预测器（评价器） | **FastWorldModel（Fast-JEPA，torch）**：世界模型损失 + 风险头 | 视觉编码器/V-JEPA |
| `near_field_vla.py` | 近场 VLA（执行专家） | 现有动作库 + 控制器执行整段（多物体 d=1/2） | π1 近场 / GR00T N1.7 |
| `controller.py` | 控制器（安全层） | 安全判据集中 + 违规检查 | — |
| `coordinator.py` | 协调状态机（第 20 页五状态） | RECEIVED/APPROACH/FINE_CONTACT/FIRST_MISS/REPLAN | — |
| `sim.py` | MuJoCo 环境封装 | 复用 jepa-v11 的 Wrist/Trial/场景（多物体） | — |
| `train_fast_jepa.py` + `collect_data.py` | 训练管线 | 采集带 trace 数据 + 训练 FastWorldModel | — |
| `watch.py` | 实时可视化 | Fast-JEPA 选动作 + 近场 VLA 执行 + 接触点 | — |

## 运行

```bash
# 1. 采集带 trace 的数据（多物体 d=1/2，用 mujoco venv）
/home/user/mujoco/OmniHand/.venv/bin/python collect_data.py

# 2. 训练 FastWorldModel（Fast-JEPA，用 hand-test/env 的 torch）
/home/user/桌面/jepa+omnihand3/hand-test/env/bin/python train_fast_jepa.py

# 3. 端到端 demo（双专家协调器，多物体）
cd /home/user/桌面/jepa+omnihand3/omnihand-vla
/home/user/桌面/jepa+omnihand3/hand-test/env/bin/python run.py --scenes 12

# 4. 实时观看（Fast-JEPA 选动作 + 近场 VLA 执行 + 接触点）
export DISPLAY=:0; /home/user/桌面/jepa+omnihand3/hand-test/env/bin/python watch.py
```

`run.py` 输出：**JEPA top-1 单次命中** vs **协调器（含局部重试/重规划）成功率**，
用于证明「Fast-JEPA 评价 + 近场 VLA 执行 + 通用模型重规划」的协同价值。

## 当前 Demo 结果（seed 94600，多物体）

| 物体 | 协调器成功 | JEPA top-1 单次 |
|---|---|---|
| 双筷 two chopsticks | 5/12 (42%) | 3/12 |
| 单筷 single chopstick | 0/12 | 0/12 |

结论与待改进：
1. 双筷上协调器通过「失败 → 重试 → 换候选」多挽回 2 个场景（3→5）。
2. **单筷 0/12**：front/middle/near 候选动作是为「双筷包夹」优化的，对单筷不适用——
   「更多物体」需要按物体单独搜索候选动作（下一轮）。
3. Fast-JEPA 的排序目前偏「动作主导」（对场景 spawn/target 不够敏感），需更多样化的场景/动作数据。

## 待接入（真机实验前）

1. `near_field_vla.propose()` 换成真实 VLA（RGB-D + 本体 → 动作块）。
2. `jepa_predictor` 换成 Fast-JEPA 世界模型（现在只用小 MLP 验证链路）。
3. `general_model` 换 π1 / GPT-Ada（输出同样 Subgoal 结构即可）。
