"""物体几何特征：种类 one-hot(5) + 尺寸(3) + 高度(1)。"""
import numpy as np
import mujoco as mj

from dual_rgb import ITEMS  # noqa: E402  (14 个 (name,kind,size,height,yaw))

KIND2IDX = {
    mj.mjtGeom.mjGEOM_CYLINDER: 0,
    mj.mjtGeom.mjGEOM_BOX: 1,
    mj.mjtGeom.mjGEOM_SPHERE: 2,
    mj.mjtGeom.mjGEOM_ELLIPSOID: 3,
    mj.mjtGeom.mjGEOM_CAPSULE: 4,
}
GDIM = 9


def geom_feature(obj):
    name, kind, size, height, yaw = ITEMS[obj]
    f = np.zeros(GDIM, np.float32)
    f[KIND2IDX[kind]] = 1.0
    s = list(size) + [0.0] * (3 - len(size))
    f[5:8] = s
    f[8] = float(height)
    return f


def nearest_other(obj, candidates):
    g = geom_feature(obj)
    best, bestd = None, 1e9
    for o in candidates:
        if o == obj:
            continue
        d = float(np.linalg.norm(geom_feature(o) - g))
        if d < bestd:
            best, bestd = o, d
    return best
