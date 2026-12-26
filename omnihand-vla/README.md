> **2026-12-26 勘误**  双筷 V11 前端严格通过 2/15。旧多物体搜索有平移单位和接触摩擦问题，历史成绩仅作追溯。81/96 为重置后离线覆盖，库外自搜 20/24 复用了测试场景。详见 12 月 26 日报告。

# omnihand-vla · 双专家 VLA 结构（MuJoCo 版）

依据《2026 具身大模型进展技术报告》第 20 页「通用模型、JEPA 预测器与近场 VLA 的协同机制」，
在 MuJoCo 里搭建的可运行双专家结构。**与 jepa-v5~v11 的实验轮次完全分开**，本目录放 VLA 框架
及「未见物体泛化」实验（12-23/12-24）。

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
| `near_field_vla.py` | 近场 VLA（执行专家） | 现有动作库 + 控制器执行整段 | π1 近场 / GR00T N1.7 |
| `controller.py` | 控制器（安全层） | 安全判据集中 + 违规检查 | — |
| `coordinator.py` | 协调状态机（五状态） | RECEIVED/APPROACH/FINE_CONTACT/FIRST_MISS/REPLAN | — |
| `sim.py` | MuJoCo 环境封装 | 复用 jepa-v11 的 Wrist/Trial/场景 | — |
| `train_fast_jepa.py` + `collect_data.py` | 训练管线 | 采集带 trace 数据 + 训练 FastWorldModel | — |
| `watch.py` / `watch_gen.py` / `watch_multi.py` / `watch_multi2.py` | 实时可视化 | Fast-JEPA 选动作 + 执行 + 接触点 | — |
| `multi.py` / `collect_multi.py` / `train_multi.py` | 多物体泛化（13 物体） | 全局 10 库动作 → 训练 + 评估 top-1 | — |
| `search_multi.py` → `multi_library.npy` | per-object 候选搜索 | 每物体随机搜索 + 贪心选 K=4 | 抓取提议器（AnyGrasp/大 VLA） |
| `collect_multi2.py` / `train_multi2.py` | per-object 候选上重训 | K=4 候选 → top-1 | — |
| `geom.py` / `geo_gen.py` / `test_geo_gen.py` | 几何条件化候选生成器 | 小 MLP（留一法评估） | 点云级提议网络 |
| `lib_objects.py` / `search_lib.py` → `lib_library.npy` | 32 物体库 + 候选搜索 | 原 13 + 新 19 = 32 种；新物体随机搜索 + 贪心覆盖 | 真实几何（点云/尺寸估计） |
| `nn_grasp.py` / `test_nn.py` / `watch_nn.py` | **最近邻抓法模块**（正式） | 9 维几何特征 → 最近邻复用候选；留一法 84.4% | 用真实几何查询 |
| `collect_nnjepa.py` / `train_nnjepa.py` / `watch_nnjepa.py` | NN→Fast-JEPA 打分 | 768 条训练；JEPA 选 1 个 66.7%、排序前两项离线覆盖 84.4% | 大 VLA 打分 |
| `novel_objects.py` / `eval_novel.py` | 库外新物体验证 | 8 种插值尺寸；NN 19/24 = 79.2% vs 同场景自搜 20/24 = 83.3% | — |

## 实验结果

### 12-23：未见直径泛化（圆柱）

`collect_gen.py` → `gen.jsonl`（400 条 = 5 直径 × 8 场景 × 10 动作），`train_gen.py` → `gen_jepa.pt`。
训练直径 {50,62,72}，测试未见 {56,68}：**未见直径 top-1 9/16 = 56.3%**（随机 10%；训练 17/24 = 71%）。

### 12-24：多物体泛化（13 种物体）

`collect_multi.py` → `multi.jsonl`（780 条），`train_multi.py`。

| 方案 | 训练 top-1 | 未见 top-1 | 穿透率 | 通过率 |
|---|---|---|---|---|
| 全局 10 库动作 | 15/42 = 35.7% | 12/36 = 33.3% | 52% | 27% |
| **per-object 4 候选**（`search_multi.py`） | **35/42 = 83.3%** | **33/36 = 91.7%** | **12%** | **42%** |

未见物体：capsule 5/6、small_cube 6/6、flat_oval 6/6、medium_cylinder 6/6、new_cube 4/6、new_cylinder 6/6。
per-object 随机基线 25%。**关键结论：瓶颈是「候选动作覆盖」，不是算力/模型大小。**

### 12-24：几何条件化候选生成器（留一法）

`geom.py`（几何特征）→ `geo_gen.py`（MLP 生成器）→ `test_geo_gen.py`（每次留一个物体当「新物体」，
全新 seed × 3 场景）：

| 方法 | 场景覆盖 |
|---|---|
| 几何→动作 MLP 生成器 | **0/3 × 全部 13 物体（完全失败）** |
| 最近邻复用（抄最像物体的候选） | **≈87%**（11/13 物体 3/3；capsule 2/3；ellipsoid 0/3） |
| oracle（该物体自己搜的候选） | ≈87% |

结论：13 物体训的小 MLP 泛化不动；**最近邻复用是零训练强基线**；ellipsoid/capsule 等滑、圆物体才是真难点。
真正应对复杂新物体：**视觉/点云 → 抓取提议器（分析式 AnyGrasp/GraspNet 或大 VLA π0/π1/GPT-Ada）
→ Fast-JEPA 打分 → 近场执行 + 安全**——这一步才需要 GPU 与真实数据。

### 12-25：32 物体库 + 最近邻抓法模块 + NN→Fast-JEPA

`lib_objects.py` 扩到 32 种物体（原 13 + 新 19）；`search_lib.py` 给新物体搜候选 → `lib_library.npy [32,4,21]`。

| 方法（96 个全新场景，留一法） | 覆盖 |
|---|---|
| 最近邻 4 个候选（`nn_grasp.py`） | **81/96 = 84.4%**（= oracle） |
| 最近邻单个最佳候选 | 65/96 = 67.7% |
| JEPA 单次选 1 个 | 64/96 = 66.7% |
| JEPA 排序前两项离线覆盖 | **81/96 = 84.4%**（上限） |

结论：几何最近邻复用候选与 oracle 持平（84.4%），纯 CPU、无需训练；JEPA 单次打分未超过 NN 排序
（768 条数据学的是"哪个候选通常好"的先验），但「JEPA 排序 + 前两项离线覆盖」达到本批四项覆盖。
难例：ellipsoid / oval_a / oval_b = 0/3，capsule / cap_s / cap_l = 1–2/3。

### 12-25：库外新物体验证（同类别插值尺寸）

`novel_objects.py` 定义 8 种**插值尺寸**（不在 32 物体库内）：cyl43/55/67、cube18/24、sphere24、oval_c、cap_m。
`eval_novel.py` 在全新 seed × 3 场景 = 24 场景上比较：

| 方法 | 覆盖 |
|---|---|
| NN 几何最近邻复用候选 | **19/24 = 79.2%** |
| 同场景自搜（非独立验证） | **20/24 = 83.3%** |
| JEPA 排序（top1/top2/all） | 19/24 = 79.2% |

唯一差距：oval_c 的最近邻是 oval_a（库内坏邻居，覆盖 0）→ NN 0/3 vs oracle 1/3；
圆柱/立方体/球类插值尺寸全部 3/3。JEPA 排序对库外物体没有额外提升（候选 1 次即过）。

## 运行

```bash
# 多物体泛化：采集 + 训练
/home/user/mujoco/OmniHand/.venv/bin/python collect_multi.py          # 全局 10 动作 → multi.jsonl
/home/user/桌面/jepa+omnihand3/hand-test/env/bin/python train_multi.py

# per-object 候选：搜索 + 重采 + 重训
/home/user/mujoco/OmniHand/.venv/bin/python search_multi.py            # → multi_library.npy
/home/user/mujoco/OmniHand/.venv/bin/python collect_multi2.py          # → multi2.jsonl
/home/user/桌面/jepa+omnihand3/hand-test/env/bin/python train_multi2.py

# 几何生成器：训练 + 留一法评估
/home/user/桌面/jepa+omnihand3/hand-test/env/bin/python train_geo_gen.py
/home/user/桌面/jepa+omnihand3/hand-test/env/bin/python test_geo_gen.py

# 12-25：建 32 物体库 + 候选搜索
/home/user/mujoco/OmniHand/.venv/bin/python search_lib.py

# 最近邻模块评估 + 实时观看
/home/user/mujoco/OmniHand/.venv/bin/python test_nn.py
export DISPLAY=:0; /home/user/mujoco/OmniHand/.venv/bin/python watch_nn.py

# NN→Fast-JEPA：采集 + 训练 + 评估 + 观看（手输）
/home/user/mujoco/OmniHand/.venv/bin/python collect_nnjepa.py
/home/user/桌面/jepa+omnihand3/hand-test/env/bin/python train_nnjepa.py
/home/user/桌面/jepa+omnihand3/hand-test/env/bin/python test_nnjepa_order.py
export DISPLAY=:0; /home/user/桌面/jepa+omnihand3/hand-test/env/bin/python watch_nnjepa.py

# 实时观看（per-object 候选）
export DISPLAY=:0; /home/user/桌面/jepa+omnihand3/hand-test/env/bin/python watch_multi2.py
```

## 待接入（真机实验前）

1. `near_field_vla.propose()` 换成真实 VLA（RGB-D + 本体 → 动作块）。
2. `general_model` 换 π1 / GPT-Ada（输出同样 Subgoal 结构即可）。
3. **候选来源**从「搜索好的库 / 最近邻」换成**几何/点云驱动的抓取提议器**（AnyGrasp/GraspNet 或大 VLA）。
4. 真实数据 + GPU 上做大模型训练（见 README 根目录「环境与复现」）。
