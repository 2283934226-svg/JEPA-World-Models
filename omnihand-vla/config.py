"""omnihand-vla 全局配置：路径与常量。"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)                     # jepa+omnihand3
SIM_DIR = os.path.join(PROJECT, "jepa-v11")         # 复用的 MuJoCo 仿真代码
OMNIHAND_DIR = "/home/user/mujoco/OmniHand"         # 官方 OmniHand 工作区
POLICY_PATH = os.path.join(SIM_DIR, "policy.json")  # front/middle/near 动作向量
MODEL_PATH = os.path.join(ROOT, "jepa_predictor.npz")

# 用于训练 JEPA 预测器的数据目录（V9/V10/V11 的 search/test jsonl，排除 live 回放）
DATA_DIRS = [os.path.join(PROJECT, d) for d in ("jepa-v9", "jepa-v10", "jepa-v11")]

# 动作向量维度（v10/v11 为 18，v9 为 17，补 0.008 挤压力）
ACTION_DIM = 18
SCENE_DIM = 7          # spawn(2) + target(2) + mu + mass + object_type(d)
INPUT_DIM = SCENE_DIM + ACTION_DIM
OUTPUT_DIM = 4         # [both_carry/900, both_placed, penetration, slip/12]

# 控制器安全限位（与 contact7.py 判据一致）
SAFETY = dict(max_overlap_mm=0.5, max_slip_mm=6.0, place_tol_mm=33.0,
              min_air_ms=350, min_carry_ms=880)
