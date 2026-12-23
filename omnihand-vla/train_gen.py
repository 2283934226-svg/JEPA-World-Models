"""未见物体泛化实验：训练 Fast-JEPA 于直径 {50,62,72}，测试未见直径 {56,68}。

量化指标：对每个测试场景的 10 个库动作，Fast-JEPA 排序的 top-1 是否命中真实最优动作。
"""
import json
import os
import sys

import numpy as np
import torch as t

import config

sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from fast_world_model import FastWorldModel  # noqa: E402

t.set_num_threads(4)

LATENT = 32
ACTION = 13          # one-hot(10) + 步序 onehot(3)
TRACE = 9
RISK = 3             # [passed, penetration, slip/12]
TRAIN_D = [50, 62, 72]
TEST_D = [56, 68]


def load(path):
    return [json.loads(l) for l in open(path)]


def build(rows):
    Z, U, Y, MID, MASK = [], [], [], [], []
    for r in rows:
        d, j = r["d"], r["j"]
        z = np.zeros(LATENT, np.float32)
        z[:7] = [d, *r["spawn"], *r["target"], float(r["mu"]), float(r["mass"])]
        oh = np.zeros(10, np.float32)
        oh[j] = 1.0
        u = np.repeat(oh[None, :], 3, 0)
        u = np.concatenate([u, np.eye(3, dtype=np.float32)], 1)
        Z.append(z)
        U.append(u)
        Y.append(np.array([
            float(r["passed"]),
            1.0 if r["reason"] == "penetration limit" else 0.0,
            min(1.0, float(r["max_relative_slip_mm"]) / 12.0),
        ], np.float32))
        mid = np.zeros((2, TRACE), np.float32)
        mask = np.zeros(2, np.float32)
        for k, row in enumerate(r.get("trace", [])[:2]):
            if len(row) >= TRACE:
                mid[k] = np.array(row[:TRACE], np.float32)
                mask[k] = 1.0
        MID.append(mid)
        MASK.append(mask)
    return (t.tensor(np.array(Z)), t.tensor(np.array(U)), t.tensor(np.array(Y)),
            t.tensor(np.array(MID)), t.tensor(np.array(MASK)))


def model():
    return FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)


def score_p(p):
    return float(p[0].sigmoid() - 0.6 * p[1].sigmoid())


def rank_eval(net, group):
    """group = 按场景分组的 10 动作行。返回 top-1 命中真实最优的次数。"""
    hits = 0
    for s in range(len(group) // 10):
        acts = group[s * 10:(s + 1) * 10]
        Z, U = [], []
        for r in acts:
            d, j = r["d"], r["j"]
            z = np.zeros(LATENT, np.float32)
            z[:7] = [d, *r["spawn"], *r["target"], float(r["mu"]), float(r["mass"])]
            oh = np.zeros(10, np.float32)
            oh[j] = 1.0
            uu = np.repeat(oh[None, :], 3, 0)
            uu = np.concatenate([uu, np.eye(3, dtype=np.float32)], 1)
            Z.append(z)
            U.append(uu)
        with t.no_grad():
            p = net(t.tensor(np.array(Z)), t.tensor(np.array(U)))[:, -1, :RISK]
        pred = [score_p(p[i]) for i in range(10)]
        true = [float(r["passed"]) - 0.6 * (r["reason"] == "penetration limit") for r in acts]
        hits += int(int(np.argmax(pred)) == int(np.argmax(true)))
    return hits


def main():
    rows = load(os.path.join(config.ROOT, "gen.jsonl"))
    tr = [r for r in rows if r["d"] in TRAIN_D]
    te = [r for r in rows if r["d"] in TEST_D]
    Z, U, Y, MID, MASK = build(tr)
    valid = MID[MASK.bool()]
    mu, sd = valid.mean(0), valid.std(0).clamp_min(0.001)
    MIDn = ((MID - mu) / sd).clamp(-4, 4)
    print(f"train={len(tr)} test={len(te)}  train passed={int(Y[:,0].sum())} pen={int(Y[:,1].sum())}")

    net = model()
    opt = t.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.02)
    for ep in range(80):
        net.train()
        for ix in t.randperm(len(tr)).split(64):
            i = [j for j in ix.tolist()]
            pred = net(Z[i], U[i])
            world = ((pred[:, :2, :TRACE] - MIDn[i]).square().mean(-1) * MASK[i]).mean()
            f = pred[:, -1, :RISK]
            risk = t.nn.functional.binary_cross_entropy_with_logits(f[:, :2], Y[i, :2]) \
                + (f[:, 2] - Y[i, 2]).square().mean()
            loss = world + risk
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if (ep + 1) % 20 == 0:
            print(f"ep {ep+1:2d} world={world.item():.3f} risk={risk.item():.3f}")

    net.eval()
    tr_hits = rank_eval(net, [r for r in tr])
    print(f"训练直径 {TRAIN_D}: top-1 命中 {tr_hits}/{len(tr)//10}")
    for d in TEST_D:
        g = [r for r in te if r["d"] == d]
        hits = rank_eval(net, g)
        print(f"未见直径 {d}: top-1 命中 {hits}/{len(g)//10}")
    t.save(dict(net=net.state_dict(), mu=mu, sd=sd), os.path.join(config.ROOT, "gen_jepa.pt"))


if __name__ == "__main__":
    main()
