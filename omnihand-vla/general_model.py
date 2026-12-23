"""通用模型（上层·规划专家）：任务 → 子目标/约束/完成条件。

占位实现为脚本化规划器；真实 π1 / GPT-Ada 只需替换 plan()/replan() 两个接口，
输出同样的 Subgoal 结构即可。
"""
from dataclasses import dataclass, field

import config


@dataclass
class Subgoal:
    kind: str                       # 子目标类型，如 "pick_and_place"
    target: str                     # 放置目标描述
    completion: dict = field(default_factory=dict)


class GeneralModel:
    """通用模型接口。"""

    def __init__(self):
        self.strategy = "front"     # 当前抓取策略（脚本化规划器的"计划"）

    def plan(self, task):
        """收到新任务 → 分解任务，返回子目标序列。"""
        return [Subgoal(
            kind="pick_and_place",
            target=task.get("target", "green tray"),
            completion=dict(config.SAFETY),
        )]

    def replan(self, task, history):
        """连续失败或改令 → 重新规划。占位=轮换抓取策略。"""
        order = {"front": "middle", "middle": "near", "near": "front"}
        self.strategy = order[self.strategy]
        return self.plan(task)
