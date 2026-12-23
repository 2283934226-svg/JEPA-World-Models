"""MuJoCo 环境封装：复用 jepa-v11 的 Wrist/Trial/场景生成，供 VLA 结构调用。"""
import os
import sys
import numpy as np

import config

# 让复用的仿真代码可导入（jepa-v11 里 import 了官方 OmniHand 工作区）
sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

from search import Wrist, scene, trial  # noqa: E402


def make_env(d=2):
    """构造一个双筷（d=2）OmniHand 3 仿真环境。"""
    return Wrist(d)


def make_case(seed, k, d=2):
    """生成一个测试场景（object_type=d），返回 case 元组。"""
    i, spawn, goal, _, mass, mu = scene(seed, k)
    return (i, spawn, goal, d, mass, mu)


def scene_features(case):
    """场景观测 → 特征向量：spawn(2) + target(2) + mu + mass + object_type(d)。"""
    i, spawn, goal, d, mass, mu = case
    return np.asarray([*spawn, *goal, float(mu), float(mass), float(d)], dtype=float)


def run_episode(env, case, v):
    """近场执行：给定场景与动作向量 v，跑完整抓放，返回结果 dict。"""
    return trial(env, case, np.asarray(v, dtype=float))
