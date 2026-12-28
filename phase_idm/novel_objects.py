"""库外新物体（插值尺寸）：测试最近邻模块对「真正没见过」的物体的泛化。

这些物体的几何尺寸落在库里相邻物体之间（如 cyl43 在 cyl40 与 cyl46 之间），
不在 32 物体库中；NN 需要靠几何相似度从库里选邻居。
"""
import sys

import mujoco as mj
import numpy as np

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

import lib_objects as LO  # noqa: E402

KIND = mj.mjtGeom
NOVEL_ITEMS = (
    ("cyl43", KIND.mjGEOM_CYLINDER, [0.0215, 0.023, 0], 0.023, 0),
    ("cyl55", KIND.mjGEOM_CYLINDER, [0.0275, 0.023, 0], 0.023, 0),
    ("cyl67", KIND.mjGEOM_CYLINDER, [0.0335, 0.023, 0], 0.023, 0),
    ("cube18", KIND.mjGEOM_BOX, [0.018, 0.018, 0.018], 0.018, 1),
    ("cube24", KIND.mjGEOM_BOX, [0.024, 0.024, 0.024], 0.024, 1),
    ("sphere24", KIND.mjGEOM_SPHERE, [0.024, 0, 0], 0.024, 2),
    ("oval_c", KIND.mjGEOM_ELLIPSOID, [0.021, 0.026, 0.022], 0.022, 2),
    ("cap_m", KIND.mjGEOM_CAPSULE, [0.020, 0.013, 0], 0.033, 2),
)

import os
if os.getenv('CATALOG')=='new':
    from fresh import NEW
    assert all(not any(a[1]==b[1] and np.allclose(a[2],b[2]) for b in tuple(LO.ALL_ITEMS)+NOVEL_ITEMS) for a in NEW)
    NOVEL_ITEMS=NEW
ALL_ITEMS = tuple(LO.ALL_ITEMS) + NOVEL_ITEMS
ALL_NAMES = tuple(o[0] for o in ALL_ITEMS)
ALL_LABELS = ("cylinder", *ALL_NAMES[1:])
NOVEL_IDS = list(range(len(LO.ALL_ITEMS), len(ALL_ITEMS)))  # 33..40


def feat_from_item(item):
    return LO.feat_from_item(item)


def geom_feature(obj):
    return feat_from_item(ALL_ITEMS[obj])


def patch():
    """把 32 库 + 8 库外 的扩展库写入各模块全局。"""
    import dual_rgb, side_grasp, wrist, search, multi, geom
    for mod in (dual_rgb, side_grasp, wrist, search, multi, geom):
        if hasattr(mod, "ITEMS"):
            mod.ITEMS = ALL_ITEMS
        if hasattr(mod, "NAMES"):
            mod.NAMES = ALL_NAMES
        if hasattr(mod, "LABELS"):
            mod.LABELS = ALL_LABELS
