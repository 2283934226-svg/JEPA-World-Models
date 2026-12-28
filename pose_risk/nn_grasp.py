"""最近邻抓法模块（纯 CPU，无需训练）。

核心思想：物体库里每个已知物体都有一套（K=4 个）搜索好的候选抓法；
来了一个没见过的物体，按**几何特征**找最相似的已知物体，直接复用它的候选抓法。

几何特征（9 维）：种类 one-hot(5) + 尺寸 size(3) + 高度 height(1)。

用法：
    lib = GraspLibrary()
    rows, acts = lib.propose(feat)            # 最近邻的候选动作
    rows, acts = lib.propose(feat, k=2)       # 前 2 个最近邻合并
"""
import json
import os

import numpy as np

import config

K = 4


class GraspLibrary:
    def __init__(self, root=None):
        root = root or config.ROOT
        self.meta = json.load(open(os.path.join(root, "lib_meta.json"), encoding="utf-8"))
        self.actions = np.load(os.path.join(root, "lib_library.npy"))  # [N,K,21]
        self.cov = np.load(os.path.join(root, "lib_cov.npy"))          # [N,K]
        self.names = [m["name"] for m in self.meta]
        self.feats = np.array([self.feat(m) for m in self.meta], np.float32)  # [N,9]
        self.n = len(self.meta)

    @staticmethod
    def feat(m):
        f = np.zeros(9, np.float32)
        f[int(m["kind_idx"])] = 1.0
        s = list(m["size"]) + [0.0] * (3 - len(m["size"]))
        f[5:8] = s
        f[8] = float(m["height"])
        return f

    def distances(self, feat, exclude=None):
        d = np.linalg.norm(self.feats - np.asarray(feat, np.float32)[None, :], axis=1)
        if exclude is not None:
            for e in np.atleast_1d(exclude):
                d[int(e) - 1] = 1e9
        return d

    def nearest(self, feat, k=1, exclude=None):
        return np.argsort(self.distances(feat, exclude))[:k]

    def propose(self, feat, k=1, exclude=None, order="cov"):
        """返回 (邻居行号列表, 候选动作列表)。

        k=1 只用最近邻；k>1 合并前 k 个邻居的候选（按 cov 从高到低排）。
        """
        rows = self.nearest(feat, k, exclude)
        out_rows, out_acts = [], []
        for r in rows:
            idx = np.argsort(-self.cov[r]) if order == "cov" else np.arange(K)
            for j in idx:
                out_rows.append(int(r))
                out_acts.append(self.actions[r][j])
        return out_rows, out_acts

    def info(self, row):
        return self.names[row], float(self.cov[row].max())
