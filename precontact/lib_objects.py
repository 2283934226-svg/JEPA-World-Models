"""扩展物体库：原 13 种 + 新 19 种 = 32 种物体，供最近邻抓法模块使用。

新物体覆盖更多圆柱直径（36–70mm）、方块/薄板/高块、球、椭球、胶囊，
与原有的 13 种一起构成「更大、更多样」的库。
"""
import sys

import mujoco as mj
import numpy as np

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

from dual_rgb import ITEMS as ORIG_ITEMS  # noqa: E402
from dual_rgb import NAMES as ORIG_NAMES  # noqa: E402

KIND = mj.mjtGeom
NEW_ITEMS = (
    # 圆柱（直径 36–70 mm）
    ("cyl36", KIND.mjGEOM_CYLINDER, [0.018, 0.023, 0], 0.023, 0),
    ("cyl40", KIND.mjGEOM_CYLINDER, [0.020, 0.023, 0], 0.023, 0),
    ("cyl46", KIND.mjGEOM_CYLINDER, [0.023, 0.023, 0], 0.023, 0),
    ("cyl52", KIND.mjGEOM_CYLINDER, [0.026, 0.023, 0], 0.023, 0),
    ("cyl58", KIND.mjGEOM_CYLINDER, [0.029, 0.023, 0], 0.023, 0),
    ("cyl64", KIND.mjGEOM_CYLINDER, [0.032, 0.023, 0], 0.023, 0),
    ("cyl70", KIND.mjGEOM_CYLINDER, [0.035, 0.023, 0], 0.023, 0),
    # 方块 / 薄板 / 高块
    ("cube16", KIND.mjGEOM_BOX, [0.016, 0.016, 0.016], 0.016, 1),
    ("cube26", KIND.mjGEOM_BOX, [0.026, 0.026, 0.026], 0.026, 1),
    ("rect_thin", KIND.mjGEOM_BOX, [0.020, 0.030, 0.018], 0.018, 1),
    ("rect_tall", KIND.mjGEOM_BOX, [0.022, 0.020, 0.030], 0.030, 1),
    ("box_flat", KIND.mjGEOM_BOX, [0.028, 0.028, 0.014], 0.014, 1),
    # 球
    ("sphere18", KIND.mjGEOM_SPHERE, [0.018, 0, 0], 0.018, 2),
    ("sphere22", KIND.mjGEOM_SPHERE, [0.022, 0, 0], 0.022, 2),
    ("sphere30", KIND.mjGEOM_SPHERE, [0.030, 0, 0], 0.030, 2),
    # 椭球
    ("oval_a", KIND.mjGEOM_ELLIPSOID, [0.018, 0.024, 0.022], 0.022, 2),
    ("oval_b", KIND.mjGEOM_ELLIPSOID, [0.028, 0.020, 0.024], 0.024, 2),
    # 胶囊
    ("cap_s", KIND.mjGEOM_CAPSULE, [0.017, 0.012, 0], 0.029, 2),
    ("cap_l", KIND.mjGEOM_CAPSULE, [0.024, 0.014, 0], 0.038, 2),
)

ALL_ITEMS = tuple(ORIG_ITEMS) + NEW_ITEMS
ALL_NAMES = tuple(o[0] for o in ALL_ITEMS)
ALL_LABELS = ("cylinder", *ALL_NAMES[1:])
LIB_IDS = list(range(1, len(ALL_ITEMS)))          # 1..32
NEW_IDS = list(range(len(ORIG_ITEMS), len(ALL_ITEMS)))  # 14..32

KIND2IDX = {
    KIND.mjGEOM_CYLINDER: 0,
    KIND.mjGEOM_BOX: 1,
    KIND.mjGEOM_SPHERE: 2,
    KIND.mjGEOM_ELLIPSOID: 3,
    KIND.mjGEOM_CAPSULE: 4,
}


def feat_from_item(item):
    """(name, kind, size, height, yaw) → 9 维几何特征。"""
    name, kind, size, height, yaw = item
    f = np.zeros(9, np.float32)
    f[KIND2IDX[kind]] = 1.0
    s = list(size) + [0.0] * (3 - len(size))
    f[5:8] = s
    f[8] = float(height)
    return f


def geom_feature(obj):
    return feat_from_item(ALL_ITEMS[obj])


def patch():
    """把扩展库写入各模块的全局 ITEMS/NAMES/LABELS（仿真沿用这些名字）。"""
    import dual_rgb, side_grasp, wrist, search, multi, geom
    for mod in (dual_rgb, side_grasp, wrist, search, multi, geom):
        if hasattr(mod, "ITEMS"):
            mod.ITEMS = ALL_ITEMS
        if hasattr(mod, "NAMES"):
            mod.NAMES = ALL_NAMES
        if hasattr(mod, "LABELS"):
            mod.LABELS = ALL_LABELS
