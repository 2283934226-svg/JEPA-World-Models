"""JEPA 预测器（上层·评价器）：观测 + 候选动作 → 动作后果。

预测四个后果信号：[passed, penetration, held, placed]。
训练在 MuJoCo 用特权状态监督（见 train_predictor.py）；部署时输入只有
场景观测 + 动作向量，不读 MuJoCo 真值。占位实现为纯 numpy 小 MLP（零依赖）。
"""
import numpy as np

import config


class MLP:
    """两层 MLP（tanh + sigmoid），纯 numpy，供预测器训练/推理。"""

    def __init__(self, din, hidden, dout):
        rng = np.random.default_rng(0)
        self.W1 = rng.normal(0, 0.4, (din, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.4, (hidden, dout))
        self.b2 = np.zeros(dout)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.tanh(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.y = 1.0 / (1.0 + np.exp(-self.z2))
        return self.y

    def backward(self, X, Y, lr):
        n = X.shape[0]
        dz2 = (self.y - Y) / n
        self.W2 -= lr * (self.a1.T @ dz2)
        self.b2 -= lr * dz2.sum(0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (1.0 - np.tanh(self.z1) ** 2)
        self.W1 -= lr * (X.T @ dz1)
        self.b1 -= lr * dz1.sum(0)


class JEPAPredictor:
    """观测 + 候选动作 → 后果预测。"""

    def __init__(self, path=config.MODEL_PATH):
        self.model = MLP(config.INPUT_DIM, 64, config.OUTPUT_DIM)
        self.mu = np.zeros(config.INPUT_DIM)
        self.sd = np.ones(config.INPUT_DIM)
        if path and __import__("os").path.exists(path):
            self.load(path)
        else:
            # 未训练时退化为特权 oracle 占位（用一次真实执行代替预测，仅演示用）
            self.model = None

    def load(self, path):
        z = np.load(path)
        self.model.W1, self.model.b1 = z["W1"], z["b1"]
        self.model.W2, self.model.b2 = z["W2"], z["b2"]
        if "mu" in z:
            self.mu, self.sd = z["mu"], z["sd"]

    def save(self, path=config.MODEL_PATH):
        np.savez(path, W1=self.model.W1, b1=self.model.b1,
                 W2=self.model.W2, b2=self.model.b2)

    def features(self, obs, v):
        return np.concatenate([np.asarray(obs, float), np.asarray(v, float)])

    def predict(self, obs, v):
        """返回 [carry/900, placed, penetration, slip/12] 四路预测（均 ~[0,1]）。"""
        if self.model is None:
            raise RuntimeError("JEPA 预测器未训练，先运行 train_predictor.py")
        x = (self.features(obs, v) - self.mu) / self.sd
        return self.model.forward(x[None, :])[0]

    def score(self, p):
        """把四路预测合成一个"候选动作质量分"（越高越好，风险向下扣）。"""
        return float(p[0] + 0.8 * p[1] - 0.6 * p[2])

    def rank(self, obs, actions):
        """按质量分给候选动作排序，返回 [(score, action, pred), ...] 降序。"""
        scored = []
        for a in actions:
            p = self.predict(obs, a["v"])
            scored.append((self.score(p), a, {k: float(v) for k, v in
                                              zip(("carry", "placed", "penetration", "slip"), p)}))
        scored.sort(key=lambda t: t[0], reverse=True)
        return scored
