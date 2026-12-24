"""几何条件化的候选生成器：Gen(geometry, slot) -> 21 维动作。"""
import os

import numpy as np
import torch
from torch import nn

import config
from geom import geom_feature, GDIM  # noqa: E402

K = 4
ADIM = 21
LIB = np.load(os.path.join(config.ROOT, "multi_library.npy"))  # [13,K,21]


class Gen(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(GDIM + K, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, ADIM))

    def forward(self, g, slot):
        return self.net(torch.cat([g, slot], dim=-1))


def make_data(objs):
    G, S, Y = [], [], []
    for o in objs:
        g = geom_feature(o)
        for k in range(K):
            s = np.zeros(K, np.float32)
            s[k] = 1.0
            G.append(g)
            S.append(s)
            Y.append(LIB[o - 1][k])
    return (torch.tensor(np.array(G)), torch.tensor(np.array(S)), torch.tensor(np.array(Y)))


def train(objs, steps=3000, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    net = Gen()
    G, S, Y = make_data(objs)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        pred = net(G, S)
        loss = (pred - Y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, float(loss.detach())
