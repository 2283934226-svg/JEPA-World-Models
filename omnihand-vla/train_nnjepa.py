"""训练「几何条件化」Fast-JEPA（NN 候选打分器），并评估「NN 出候选 → JEPA 选 1 个」。

训练输入：z = [几何特征(9), spawn(2), target(2), mu, mass] ; u = 动作 one-hot(K=4) + 步序(3)。
评估：留一法（排除自己）NN 给出 4 个候选，JEPA 打分选 1 个执行，统计 96 个场景的成功数。
"""
import json
import os
import sys

import numpy as np
import torch as t

import config

sys.path.insert(0, config.OMNIHAND_DIR)
sys.path.insert(0, config.SIM_DIR)

import lib_objects as LO  # noqa: E402

LO.patch()

sys.path.insert(0, os.path.join(config.PROJECT, "Fast-JEPA", "training"))
from fast_world_model import FastWorldModel  # noqa: E402
from multi import MultiWrist, run_action, D  # noqa: E402
from side_grasp import cases                 # noqa: E402
from nn_grasp import GraspLibrary            # noqa: E402

t.set_num_threads(4)

LATENT = 32
K = 4
ACTION = K + 3
TRACE = 9
RISK = 3


def load(path):
    return [json.loads(l) for l in open(path)]


def zf(obj, spawn, target, mu, mass):
    z = np.zeros(LATENT, np.float32)
    z[:9] = LO.geom_feature(obj)
    z[9], z[10] = spawn
    z[11], z[12] = target
    z[13], z[14] = float(mu), float(mass)
    return z


def uf(j):
    oh = np.zeros(K, np.float32)
    oh[j] = 1.0
    u = np.repeat(oh[None, :], 3, 0)
    return np.concatenate([u, np.eye(3, dtype=np.float32)], 1)


def build(rows):
    Z, U, Y, MID, MASK = [], [], [], [], []
    for r in rows:
        Z.append(zf(r["obj"], r["spawn"], r["target"], r["mu"], r["mass"]))
        U.append(uf(r["j"]))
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


def score_risk(p):
    return float(p[0].sigmoid() - 0.6 * p[1].sigmoid())


def evalscenes(o):
    return [(*c, D, [55, 95, 125][k % 3], [0.5, 0.85, 1.1][k % 3])
            for k, c in enumerate(cases(82000 + o, [o], 3))]


def main():
    rows = load(os.path.join(config.ROOT, "nnjepa_train.jsonl"))
    Z, U, Y, MID, MASK = build(rows)
    valid = MID[MASK.bool()]
    mu, sd = valid.mean(0), valid.std(0).clamp_min(0.001)
    MIDn = ((MID - mu) / sd).clamp(-4, 4)
    print(f"rows={len(rows)} passed={int(Y[:,0].sum())} pen={int(Y[:,1].sum())}")

    net = model()
    opt = t.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.02)
    for ep in range(80):
        net.train()
        for ix in t.randperm(len(rows)).split(64):
            i = ix.tolist()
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
            print(f"ep {ep+1:2d} world={world.item():.3f} risk={risk.item():.3f}", flush=True)

    net.eval()
    lib = GraspLibrary()
    tot = dict(jepa=0, top1=0, any4=0)
    rows_out = []
    for obj in LO.LIB_IDS:
        env = MultiWrist(obj)
        env.gains = [1.0, 1.0, 12.0]
        env.shift = np.zeros(3)
        env.v = np.zeros(18)
        nn_row = int(lib.nearest(LO.geom_feature(obj), 1, exclude=obj)[0])
        order = np.argsort(-lib.cov[nn_row])        # 覆盖数从高到低
        acts = lib.actions[nn_row]                  # 原始顺序（= 训练时的 j 索引）
        cands = [acts[int(j)] for j in order]       # top1 用：覆盖数最高的候选
        sc = evalscenes(obj)
        res = dict(obj=obj, name=LO.ALL_NAMES[obj], nn=lib.names[nn_row], jepa=0, top1=0, any4=0)
        for case in sc:
            i, spawn, goal, d, mass, mu = case
            z = zf(i, spawn, goal, mu, mass)
            # JEPA 给 4 个候选打分
            zz = t.tensor(np.stack([z] * K))
            uu = t.tensor(np.stack([uf(j) for j in range(K)]))
            with t.no_grad():
                p = net(zz, uu)[:, -1, :RISK]
            scores = [score_risk(p[j]) for j in range(K)]
            jbest = int(np.argmax(scores))
            r = run_action(env, case, acts[jbest])   # acts 与 uf(j) 同序
            if r["passed"]:
                res["jepa"] += 1
        # top1 / any4（用同一批候选）
        for case in sc:
            r0 = run_action(env, case, cands[0])
            if r0["passed"]:
                res["top1"] += 1
            ok = r0["passed"]
            if not ok:
                for a in cands[1:]:
                    if run_action(env, case, a)["passed"]:
                        ok = True
                        break
            if ok:
                res["any4"] += 1
        env.camera.close()
        for k in tot:
            tot[k] += res[k]
        rows_out.append(res)
        print(f"{res['name']:16s} NN={res['nn']:14s} jepa={res['jepa']} top1={res['top1']} any4={res['any4']}", flush=True)

    n = len(LO.LIB_IDS) * 3
    print(f"\nTOTAL ({n} scenes): JEPA-pick={tot['jepa']}/{n}  NN-top1={tot['top1']}/{n}  any4={tot['any4']}/{n}", flush=True)
    t.save(dict(net=net.state_dict(), mu=mu, sd=sd), os.path.join(config.ROOT, "nnjepa.pt"))
    print("saved nnjepa.pt", flush=True)


if __name__ == "__main__":
    main()
