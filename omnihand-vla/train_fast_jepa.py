"""训练 Fast-JEPA（FastWorldModel）动作后果预测器。

世界模型：pred[:, :2, :9] 预测 Carry/Release 的 9 维物体状态（trace）。
风险头：  pred[:, -1, :4] 预测 [carry/900, placed, penetration, slip/12]。
loss = world + risk（沿用 V4 的 FastWorldModel 结构与配置）。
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
ACTION = 21          # v(18) + 步序 onehot(3)
TRACE = 9            # xpos(3)+xquat(4)+upward(1)+npoints(1)
RISK = 4             # [carry, placed, penetration, slip]


def load_rows(path):
    return [json.loads(l) for l in open(path)]


def build(rows):
    Z, U, Y, MID, MASK = [], [], [], [], []
    for r in rows:
        d = r.get("d", 2)
        z = np.zeros(LATENT, np.float32)
        z[:7] = [*r["spawn"], *r["target"], float(r["mu"]), float(r["mass"]), float(d)]
        v = list(r["v"])
        if len(v) < 18:
            v = v + [0.008] * (18 - len(v))
        v = v[:18]
        u = np.array(v, np.float32)[None, :].repeat(3, 0)
        u = np.concatenate([u, np.eye(3, dtype=np.float32)], 1)
        Z.append(z)
        U.append(u)
        carry = (r["both_carry"] if d == 2 else min(r.get("airborne_ms", 0), 900)) / 900.0
        placed = float(r["both_placed"]) if d == 2 else float(r["passed"])
        Y.append(np.array([
            min(1.0, float(carry)),
            placed,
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
    return (t.tensor(np.array(Z)), t.tensor(np.array(U)),
            t.tensor(np.array(Y)), t.tensor(np.array(MID)), t.tensor(np.array(MASK)))


def model():
    return FastWorldModel(LATENT, ACTION, 1, 2, 16, 64, 2, 64, 2, 16, 0.05, 64)


def main():
    rows = load_rows(os.path.join(config.ROOT, "vla_train.jsonl"))
    Z, U, Y, MID, MASK = build(rows)
    valid = MID[MASK.bool()]
    mu, sd = valid.mean(0), valid.std(0).clamp_min(0.001)
    MIDn = ((MID - mu) / sd).clamp(-4, 4)
    print(f"samples={len(rows)} carry={int((Y[:,0]>0.97).sum())} placed={int(Y[:,1].sum())} "
          f"pen={int(Y[:,2].sum())}")

    nsc = len(rows) // 3
    rng = np.random.default_rng(0)
    order = rng.permutation(nsc)
    nval = max(1, nsc // 5)
    val_sc = set(order[:nval].tolist())
    tr = [i for i in range(len(rows)) if i // 3 not in val_sc]
    va = [i for i in range(len(rows)) if i // 3 in val_sc]

    net = model()
    opt = t.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.02)
    best = -1e9
    for ep in range(80):
        net.train()
        for ix in t.randperm(len(tr)).split(64):
            i = [tr[j] for j in ix.tolist()]
            pred = net(Z[i], U[i])
            world = ((pred[:, :2, :TRACE] - MIDn[i]).square().mean(-1) * MASK[i]).mean()
            f = pred[:, -1, :RISK]
            risk = t.nn.functional.binary_cross_entropy_with_logits(f[:, :3], Y[i, :3]) \
                + (f[:, 3] - Y[i, 3]).square().mean()
            loss = world + risk
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if (ep + 1) % 10 == 0:
            net.eval()
            with t.no_grad():
                p = net(Z[va], U[va])[:, -1, :RISK]
                score = p[:, 0].sigmoid() + 0.8 * p[:, 1].sigmoid() - 0.6 * p[:, 2].sigmoid()
                # 每个场景取 top-1 的候选，看其真实 (carry+place) 是否最好
                true = Y[va, 0] + 0.8 * Y[va, 1] - 0.6 * Y[va, 2]
                top_ok = bot_ok = 0
                for s in range(len(va) // 3):
                    sl = slice(3 * s, 3 * s + 3)
                    j = int(t.argmax(score[sl]))
                    top_ok += int(true[sl][j] == true[sl].max())
                    bot_ok += int(true[sl][j] == true[sl].min())
                print(f"ep {ep+1:2d} world={world.item():.3f} risk={risk.item():.3f} "
                      f"top1={top_ok}/{len(va)//3} worst1={bot_ok}")
            if top_ok > best:
                best = top_ok
                t.save(dict(net=net.state_dict(), mu=mu, sd=sd), os.path.join(config.ROOT, "fast_jepa.pt"))
    print("saved", os.path.join(config.ROOT, "fast_jepa.pt"), "best top1", best)


if __name__ == "__main__":
    main()
