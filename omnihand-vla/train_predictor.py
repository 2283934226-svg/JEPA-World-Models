"""训练 JEPA 动作后果预测器：聚合 V9/V10/V11 的配对数据 (场景+动作→结果)。"""
import json
import os

import numpy as np

import config
from jepa_predictor import MLP


def load_rows():
    rows = []
    for d in config.DATA_DIRS:
        for name in sorted(os.listdir(d)):
            if not name.endswith(".jsonl"):
                continue
            if name == "live.jsonl" or "round1" in name:
                continue  # 回放 / 与 test 重复
            path = os.path.join(d, name)
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if "v" not in r or "passed" not in r:
                        continue
                    rows.append(r)
    return rows


def make_xy(rows):
    X, Y = [], []
    for r in rows:
        v = r["v"]
        if len(v) == 17:
            v = list(v) + [0.008]
        if len(v) != config.ACTION_DIM:
            continue
        x = [*r["spawn"], *r["target"], float(r["mu"]), float(r["mass"]), *v]
        y = [
            min(1.0, float(r["both_carry"]) / 900.0),
            float(r["both_placed"]),
            1.0 if r["reason"] == "penetration limit" else 0.0,
            min(1.0, float(r["max_relative_slip_mm"]) / 12.0),
        ]
        X.append(x)
        Y.append(y)
    return np.asarray(X, float), np.asarray(Y, float)


def main():
    rows = load_rows()
    X, Y = make_xy(rows)
    print(f"samples={len(X)}  carry={int((Y[:,0]>0.97).sum())} "
          f"placed={int(Y[:,1].sum())} penetration={int(Y[:,2].sum())} slip_mean={Y[:,3].mean():.2f}")

    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(Xn))
    nval = int(0.2 * len(Xn))
    Xtr, Xva = Xn[idx[nval:]], Xn[idx[:nval]]
    Ytr, Yva = Y[idx[nval:]], Y[idx[:nval]]

    model = MLP(config.INPUT_DIM, 64, config.OUTPUT_DIM)
    lr = 0.5
    for ep in range(400):
        model.forward(Xtr)
        model.backward(Xtr, Ytr, lr)
        if ep % 100 == 0:
            p = model.forward(Xva)
            mae = float(np.abs(p - Yva).mean())
            print(f"ep {ep:3d}: val MAE={mae:.3f}")

    np.savez(config.MODEL_PATH, W1=model.W1, b1=model.b1, W2=model.W2, b2=model.b2,
             mu=mu, sd=sd)
    print("saved", config.MODEL_PATH)

    # 排序能力评估：按复合分 carry+0.8*placed-0.6*penetration 排序，看 top/bottom 的真实分
    p = model.forward(Xva)
    score_pred = p[:, 0] + 0.8 * p[:, 1] - 0.6 * p[:, 2]
    score_true = Yva[:, 0] + 0.8 * Yva[:, 1] - 0.6 * Yva[:, 2]
    order = np.argsort(-score_pred)
    top = score_true[order[:len(order)//2]].mean()
    bot = score_true[order[len(order)//2:]].mean()
    print(f"val top-half true score={top:.3f}  bottom-half={bot:.3f}")


if __name__ == "__main__":
    main()
