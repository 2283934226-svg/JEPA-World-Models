"""多物体类型的 Fast-JEPA 泛化实验共享模块。

把 jepa-v11 的 Wrist 泛化到任意物体类型（object index 1..13）。
唯一需要的改动是 prepare()：把质量/摩擦从写死的 'wide_cylinder' 改成
按 NAMES[i] / {name}_geom 作用于真实目标物体（Trial.setup 已会把其余
物体挪到远处，只有目标物体会参与碰撞）。
"""
import sys

import mujoco as mj
import numpy as np

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

from search import Wrist      # noqa: E402  (jepa-v11 的 Wrist，Side->Dual)
from dual_rgb import NAMES    # noqa: E402  (14 个物体名，index 0..13)
import wrist as _wrist        # noqa: E402  (jepa-v11 的 wrist 模块，用于临时替换 library)

OBJ_IDS = list(range(1, 14))        # 物体类型 1..13（跳过 0='part'）
TRAIN_OBJ = [1, 2, 3, 4, 5, 6, 7]   # 训练：box/sphere/tall/rect/ellipsoid/wide_cyl/short_block
TEST_OBJ = [8, 9, 10, 11, 12, 13]   # 未见：capsule/small_cube/flat_oval/medium_cyl/new_cube/new_cyl
D = 62                              # 统一 d 哨兵值（>2 即走圆柱路径，不触发筷子分支）


class MultiWrist(Wrist):
    """与 Wrist 相同，但 prepare() 作用于 case 里指定的真实物体。"""

    def __init__(self, obj, d=D):
        super().__init__(d)
        self.obj = obj
        self.obj_inertia = self.trial.model.body(NAMES[obj]).inertia.copy()

    def prepare(self, case):
        i, spawn, goal, d, mass, mu = case
        tr = self.trial
        m = tr.model
        name = NAMES[i]
        body = m.body(name)
        body.mass[0] = mass / 1000.0
        body.inertia[:] = self.obj_inertia * (mass / 55.0)
        m.geom(f"{name}_geom").priority[0] = 1
        m.geom(f"{name}_geom").friction[0] = mu
        m.body_quat[tr.wrist] = [0, 1, 0, 0]
        m.jnt_axis[self.xyz] = np.diag([1, -1, -1])
        mj.mj_setConst(m, tr.data)
        self.scan(i, spawn, goal)
        self.conditions = d, mass, mu


def onehot(r):
    """观测 → 潜在向量：物体类型 one-hot(13) + spawn(2) + target(2) + mu + mass。"""
    z = np.zeros(32, np.float32)
    z[r["obj"] - 1] = 1.0
    z[13], z[14] = r["spawn"]
    z[15], z[16] = r["target"]
    z[17], z[18] = float(r["mu"]), float(r["mass"])
    return z


def z_from_case(case):
    """从 case 元组 (i, spawn, goal, d, mass, mu) 构建潜在向量。"""
    i, spawn, goal, d, mass, mu = case
    z = np.zeros(32, np.float32)
    z[i - 1] = 1.0
    z[13], z[14] = spawn
    z[15], z[16] = goal
    z[17], z[18] = float(mu), float(mass)
    return z


def run_action(env, case, action21, title=None):
    """用指定的 21 维动作向量跑一局（临时替换 wrist.library）。"""
    old = _wrist.library
    _wrist.library = lambda: np.array([action21])
    try:
        return env.run7(case, 0, title)
    finally:
        _wrist.library = old
