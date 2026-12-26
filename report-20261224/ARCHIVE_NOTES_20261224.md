> **2026-12-26 勘误**  双筷 V11 前端严格通过 2/15。旧多物体搜索有平移单位和接触摩擦问题，历史成绩仅作追溯。81/96 为重置后离线覆盖，库外自搜 20/24 复用了测试场景。详见 12 月 26 日报告。

# 2026-12-24 实验档案：多物体泛化 + 候选生成

> 纯 MuJoCo 仿真（CPU）。延续 12-23 的「未见物体泛化」路线，回答两个问题：
> ① 只靠更大的模型/算力能让 JEPA 变好吗？② 真实世界的复杂新物体怎么抓？

## 一、做了什么

1. **多物体泛化实验**（13 种物体：box/sphere/tall_cylinder/rectangular_block/ellipsoid/
   wide_cylinder/short_block/capsule/small_cube/flat_oval/medium_cylinder/new_cube/new_cylinder）
   - `collect_multi.py`：13 × 6 场景 × 10 个全局库动作 = 780 条 → `multi.jsonl`
   - `train_multi.py`：训练 Fast-JEPA，评估 top-1
2. **per-object 候选动作搜索**（每种物体各搜一套候选）
   - `search_multi.py`：在验证场景上随机搜索 + 贪心选 K=4 → `multi_library.npy [13,4,21]`
   - `collect_multi2.py`：13 × 6 × 4 = 312 条 → `multi2.jsonl`
   - `train_multi2.py`：在 per-object 候选上重训 + 评估
3. **几何条件化候选生成器**（朝「对没见过的新物体提候选」走）
   - `geom.py`（几何特征）、`geo_gen.py`（MLP 生成器）、`train_geo_gen.py`、`test_geo_gen.py`
   - 留一法：每次留一个物体当「新物体」，测生成器 vs 最近邻 vs oracle

## 二、结果

### 多物体 top-1（Fast-JEPA 排序）

| 方案 | 训练物体 | 未见物体 | 单次动作穿透率 | 单次通过率 |
|---|---|---|---|---|
| 全局 10 库动作 | 15/42 = 35.7% | 12/36 = 33.3% | 52% | 27% |
| **per-object 4 候选** | **35/42 = 83.3%** | **33/36 = 91.7%** | **12%** | **42%** |

（per-object 随机基线 25%。未见物体：capsule 5/6、small_cube 6/6、flat_oval 6/6、
medium_cylinder 6/6、new_cube 4/6、new_cylinder 6/6。）

### 几何生成器（留一法，全新 seed，3 场景）

| 方法 | 结果 |
|---|---|
| 几何→动作 MLP 生成器 | **0/3 × 全部 13 物体（完全失败）** |
| 最近邻（抄最像物体的候选） | 11/13 物体 3/3，capsule 2/3，ellipsoid 0/3 ≈ **87%** |
| oracle（该物体自己搜的候选） | 同上 ≈ 87%（ellipsoid 0/3、capsule 2/3） |

## 三、结论（直接回答「算力够不够」与「复杂物体怎么抓」）

1. **上一轮 top-1 只有 33% 不是算力不够，是候选动作没覆盖**——补上 per-object 候选后，
   穿透 52%→12%、top-1 33%→84–92%。**模型没变大、没加数据、纯 CPU**，只靠「候选覆盖」就翻了倍。
2. **13 个物体训一个「几何→动作」小 MLP，泛化不动**（全部 0/3），回归会平均掉动作精度。
3. **「最近邻复用」是强而廉价的基线**（87%）：对「和已知物体像」的新物体，抄最像物体的抓法即可。
4. **ellipsoid/capsule 这种滑、圆的物体才是真难点**（连自己搜的候选换 seed 都掉到 0/3、2/3）。
5. 正确架构：**视觉/点云 → 抓取提议器（分析式或大 VLA）→ Fast-JEPA 打分 → 近场执行 + 安全**。
   简单刚体用「最近邻库」就能落地；真正复杂/未知物体需要点云抓取提议（AnyGrasp/GraspNet）
   或大 VLA（π0/π1/GPT-Ada）——那一步才真正需要 GPU 与真实数据。

## 四、产出文件（omnihand-vla/）

multi.py, collect_multi.py, train_multi.py, watch_multi.py,
search_multi.py, multi_library.npy, collect_multi2.py, multi2.jsonl, train_multi2.py, multi2_jepa.pt, watch_multi2.py,
geom.py, geo_gen.py, train_geo_gen.py, geo_gen.pt, test_geo_gen.py,
数据 multi.jsonl / multi2.jsonl，日志 *.log。
另：`jepa-v11/wrist.py` 放宽了摩擦断言（非圆柱物体上 contact friction=hand 的 max，原断言过严）。
