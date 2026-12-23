"""Fast-JEPA（FastWorldModel, torch）预测器：观测 + 候选动作 → 动作后果。

替换原来的 numpy 小 MLP。世界模型核心沿用 Fast-JEPA 的 FastWorldModel，
风险头预测 [carry, placed, penetration, slip]。运行需要 torch（用 hand-test/env）。
"""
import os
import sys

import numpy as np
import torch as t

import config

sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from fast_world_model import FastWorldModel  # noqa: E402

LATENT = 32
ACTION = 21
RISK = 4


class FastJEPAPredictor:
    def __init__(self, path=os.path.join(config.ROOT, "fast_jepa.pt")):
        self.net = FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)
        if not os.path.exists(path):
            raise RuntimeError("Fast-JEPA 未训练，先运行 train_fast_jepa.py")
        ck = t.load(path, weights_only=True)
        self.net.load_state_dict(ck["net"])
        self.net.eval()

    def _inputs(self, obs, v):
        z = np.zeros(LATENT, np.float32)
        z[:7] = np.asarray(obs, np.float32)[:7]
        v = list(v)
        if len(v) < 18:
            v = v + [0.008] * (18 - len(v))
        v = v[:18]
        u = np.array(v, np.float32)[None, :].repeat(3, 0)
        u = np.concatenate([u, np.eye(3, dtype=np.float32)], 1)
        return t.tensor(z[None]), t.tensor(u[None])

    def predict(self, obs, v):
        """返回 [carry, placed, penetration, slip]（均约 [0,1]）。"""
        z, u = self._inputs(obs, v)
        with t.no_grad():
            p = self.net(z, u)[:, -1, :RISK][0]
        return np.array([p[0].sigmoid().item(), p[1].sigmoid().item(),
                         p[2].sigmoid().item(), p[3].item()])

    def score(self, p):
        return float(p[0] + 0.8 * p[1] - 0.6 * p[2])

    def rank(self, obs, actions):
        """按质量分给候选动作排序，返回 [(score, action, pred), ...] 降序。"""
        scored = []
        for a in actions:
            p = self.predict(obs, a["v"])
            scored.append((self.score(p), a,
                           dict(zip(("carry", "placed", "penetration", "slip"),
                                    [float(x) for x in p]))))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored
