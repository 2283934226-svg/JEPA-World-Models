"""协调器：第 20 页「双专家」五状态机。

状态机：
  RECEIVED    收到新任务 → 通用模型分解任务，近场 VLA 等待子目标
  APPROACH    正常接近 → JEPA 评估候选动作，近场 VLA 持续执行
  FINE_CONTACT 精细接触 → JEPA 按需评估，近场 VLA 持续纠偏（占位=整段执行+风险预测）
  FIRST_MISS  首次抓空 → JEPA 预测重试结果，近场 VLA 局部重试（换下一候选）
  REPLAN      连续失败 → 通用模型重新规划，近场 VLA 暂停并重来
"""
import sim
from general_model import GeneralModel
from near_field_vla import NearFieldVLA
from fast_jepa_predictor import FastJEPAPredictor
from controller import Controller


class Coordinator:
    def __init__(self):
        self.gm = GeneralModel()
        self.vla = NearFieldVLA()
        self.jepa = FastJEPAPredictor()
        self.controller = Controller()

    def run_task(self, task, case, max_attempts=6):
        trace = []
        self.gm.strategy = "front"
        trace.append(("RECEIVED", {"plan": "decompose task -> subgoals"}))
        self.gm.plan(task)

        obs = self.vla.observe(case)
        candidates = self.vla.propose(obs)
        trace.append(("APPROACH", {"candidates": len(candidates)}))

        result = None
        for attempt in range(max_attempts):
            ranked = self.jepa.rank(obs, candidates)
            action = ranked[0][1]
            pred = ranked[0][2]
            result = self.vla.execute(case, action)
            viol, kind = self.controller.check_violation(result)
            d = case[3]
            carried = bool(result["both_carry"] >= 880) if d == 2 else bool(result["passed"])
            placed = bool(result["both_placed"]) if d == 2 else bool(result["passed"])
            trace.append(("FINE_CONTACT", {
                "action": action["name"], "reason": result["reason"],
                "carried": carried, "placed": placed,
                "pred_carry": round(pred["carry"], 2),
                "pred_placed": round(pred["placed"], 2),
                "pred_penetration": round(pred["penetration"], 2),
                "safety": kind or "ok",
            }))
            # 任务成功 = 双筷全程搬运且稳定放置（d=1 单筷 = 严格 passed）
            if carried and placed:
                trace.append(("DONE", {"action": action["name"]}))
                return {"success": True, "result": result, "trace": trace}

            candidates = [a for _, a, _ in ranked[1:]]
            trace.append(("FIRST_MISS", {"action": action["name"],
                                         "reason": result["reason"],
                                         "remaining": len(candidates)}))
            if not candidates:
                trace.append(("REPLAN", {"strategy": self.gm.strategy}))
                self.gm.replan(task, trace)
                candidates = self.vla.propose(obs)

        return {"success": False, "result": result, "trace": trace}
