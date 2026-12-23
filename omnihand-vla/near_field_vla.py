"""近场 VLA（下层·执行专家）：腕部视觉 + 本体状态 → 短动作段。

占位实现 = 现有动作库（front/middle/near 的 v 向量）+ 现有控制器执行整段抓放。
支持多物体：为每个 object_type(d) 懒加载对应 MuJoCo 环境。
真实 π1 / GR00T 替换此接口时，只需实现 observe() 与 propose()，让 propose 从
RGB-D + 本体状态直接生成动作块；execute() 沿用仿真执行。
"""
import json

import config
import sim


class NearFieldVLA:
    def __init__(self):
        self.envs = {}
        with open(config.POLICY_PATH) as f:
            policy = json.load(f)
        # 占位动作库：三种抓取策略的动作向量（参数化对 d=1/2 通用）
        self.policies = {name: policy[name] for name in ("front", "middle", "near")}

    def env_for(self, d):
        if d not in self.envs:
            self.envs[d] = sim.make_env(d)
        return self.envs[d]

    def observe(self, case):
        """观测：占位=场景特征；真实近场 VLA 输入 RGB-D + 本体状态。"""
        return sim.scene_features(case)

    def propose(self, obs):
        """生成候选动作。占位=返回三个策略动作；真实近场 VLA 生成动作块。"""
        return [{"name": name, "v": v} for name, v in self.policies.items()]

    def execute(self, case, action):
        """执行一个候选动作，跑完整抓放，返回结果 dict。"""
        return sim.run_episode(self.env_for(case[3]), case, action["v"])
