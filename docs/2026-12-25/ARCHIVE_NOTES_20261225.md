> **2026-12-26 勘误**  双筷 V11 前端严格通过 2/15。旧多物体搜索有平移单位和接触摩擦问题，历史成绩仅作追溯。81/96 为重置后离线覆盖，库外自搜 20/24 复用了测试场景。详见 12 月 26 日报告。

# 2026-12-25 实验档案：多物体库 + 最近邻抓法模块 + NN→Fast-JEPA 打分

> 纯 MuJoCo 仿真（CPU）。延续 12-23/24 的「未见物体泛化」路线：
> 把「最近邻」做成正式模块（更大物体库 + 几何相似度选抓法），并接入 Fast-JEPA 打分。

## 一、做了什么

1. **扩展物体库**（`lib_objects.py`）：原 13 种 + 新 19 种 = **32 种物体**
   - 新圆柱 36–70mm（7 种）、方块/薄板/高块（5）、球（3）、椭球（2）、胶囊（2）
   - 通过 patch 各模块的 `ITEMS/NAMES/LABELS`，让仿真使用扩展库
2. **给新 19 种搜候选**（`search_lib.py`）：旧 13 种复用 `multi_library.npy`；
   新物体对 10 个全局库动作 + 24 次随机扰动评估，按贪心覆盖选 K=4
   - 输出 `lib_library.npy [32,4,21]`、`lib_cov.npy [32,4]`、`lib_meta.json`
3. **最近邻抓法模块**（`nn_grasp.py`，正式模块，纯 CPU）
   - 几何特征 9 维 = 种类 one-hot(5) + 尺寸(3) + 高度(1)
   - `GraspLibrary.nearest(feat, k, exclude)` / `propose(feat, k, exclude)` → 候选抓法
4. **留一法评估**（`test_nn.py`，全新 seed 82000+obj，32 物体 × 3 场景 = 96）
5. **接入 Fast-JEPA 打分**：`collect_nnjepa.py`（768 条）→ `train_nnjepa.py`（几何条件化 Fast-JEPA）→ `watch_nnjepa.py`
6. **JEPA 排序 + 依次尝试**（`test_nnjepa_order.py`）；实时窗口 `watch_nnjepa.py` 改为按 JEPA 分数顺序尝试

## 二、结果

### 最近邻模块（留一法，96 场景）

| 方法 | 覆盖 |
|---|---|
| 最近邻单个最佳候选（top1） | 65/96 = 67.7% |
| 最近邻 4 个候选（nn4） | **81/96 = 84.4%** |
| 前 2 个最近邻（k2） | 81/96 = 84.4% |
| oracle（该物体自己搜的 4 个） | 81/96 = 84.4% |

**几何最近邻复用候选 = oracle，完全持平（84.4%）；纯 CPU、无需训练。**

### NN → Fast-JEPA 打分（96 场景）

| 策略 | 成功 |
|---|---|
| JEPA 单次选 1 个 | 64/96 = 66.7% |
| NN 按覆盖数取第 1 个 | 65/96 = 67.7% |
| **JEPA 排序前两项离线覆盖** | **81/96 = 84.4%（上限）** |
| NN 覆盖数排序前两项离线覆盖 | 81/96 = 84.4% |
| 试全部 4 个 | 81/96 = 84.4% |

## 三、结论

1. **最近邻抓法模块可用**：按几何相似度从 32 物体库选抓法，覆盖与 oracle 持平（84.4%），
   无需训练、纯 CPU，仍需独立验证。
2. **JEPA 单次打分没有超过 NN 覆盖数排序**（64 vs 65）：768 条数据、4 个候选下，
   JEPA 学到的是「这个几何下哪个候选通常好」的先验（几乎总选 #0），没学会按场景挑。
3. **「JEPA 排序 + 前两项离线覆盖」即可到 84.4% 上限**（与试全部 4 个一样），
   每个动作独立重置后测试，未评估连续重抓。
4. **难点**：椭球（ellipsoid / oval_a / oval_b = 0/3）、胶囊（capsule / cap_s / cap_l = 1–2/3）——
   库本身没覆盖好的抓法，NN 也无能为力；`rect_tall` 试全部也只 0/3。

## 四、下一步

- 给椭圆体/胶囊补搜更多候选（或加入抓取点变化）→ 把库的短板补上
- JEPA 要真的学会「按场景挑」，需要更多数据/更丰富的观测（如物体位移、接触力）；
  或把 JEPA 只用于「排序」，执行侧保留 top-2 尝试
- 真机：把 NN 模块接到真实几何（点云/尺寸估计），用 Fast-JEPA 做安全过滤

## 五、产出文件（`omnihand-vla/`）

lib_objects.py, search_lib.py, lib_library.npy, lib_cov.npy, lib_meta.json,
nn_grasp.py, test_nn.py, watch_nn.py,
collect_nnjepa.py, nnjepa_train.jsonl, train_nnjepa.py, nnjepa.pt,
test_nnjepa_order.py, watch_nnjepa.py,
日志：search_lib.log, collect_nnjepa.log, train_nnjepa.log, test_nn.log, test_nnjepa_order.log, watch_nnjepa.log

## 六、库外新物体验证（同类别插值尺寸）

`novel_objects.py`（8 种**插值尺寸**，不在 32 物体库内）：
cyl43 / cyl55 / cyl67（圆柱 43/55/67mm）、cube18 / cube24、sphere24、oval_c、cap_m。

`eval_novel.py`：NN（几何最近邻）vs Fast-JEPA 排序 vs 同场景自搜（非独立验证），
全新 seed 82000+obj × 3 场景 = 24 场景：

| 对象 | NN 最近邻 | nn_top1 | nn4 | JEPA 排序(top1/2/all) | oracle |
|---|---|---|---|---|---|
| cyl43 | cyl46 | 3 | 3 | 3/3/3 | 3/3 |
| cyl55 | cyl58 | 3 | 3 | 3/3/3 | 3/3 |
| cyl67 | cyl64 | 3 | 3 | 3/3/3 | 3/3 |
| cube18 | cube16 | 3 | 3 | 3/3/3 | 3/3 |
| cube24 | box | 3 | 3 | 3/3/3 | 3/3 |
| sphere24 | sphere | 3 | 3 | 3/3/3 | 3/3 |
| oval_c | oval_a | 0 | 0 | 0/0/0 | 1/1 |
| cap_m | capsule | 1 | 1 | 1/1/1 | 1/1 |
| **合计** | | **19/24 = 79.2%** | **19/24 = 79.2%** | **19/24 = 79.2%** | **20/24 = 83.3%** |

**结论**：
- 对**库外插值尺寸**，NN 几何最近邻复用候选 = **19/24 = 79.2%**，自搜 20/24 使用相同场景拟合，不可作独立对照。
- 唯一差距：oval_c 的最近邻是 oval_a（库内坏邻居，覆盖 0）→ NN 0/3 vs oracle 1/3。
- 圆柱/立方体/球类插值尺寸全部 3/3；胶囊 cap_m 1/3。
- JEPA 排序对库外物体没有额外提升（top1 = top2 = all = 19/24，候选 1 次即过）。

产出：`novel_objects.py`、`eval_novel.py`、`eval_novel.log`。
