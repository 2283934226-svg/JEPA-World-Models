"""控制器（下层·安全层）：轨迹跟踪、限位、安全停止。

占位实现把安全判据集中在这里；真实执行里轨迹跟踪与限位已由 wrist.py 的反馈控制器
(qfrc_applied + actuator_ctrlrange) 承担。此处提供统一的安全接口，供协调器在
收尾阶段判断是否需要安全停止。
"""
import config


class Controller:
    def __init__(self):
        self.limits = dict(config.SAFETY)
        self.stopped = False

    def safety_limits(self):
        return self.limits

    def check_violation(self, result):
        """根据一次执行结果判断是否触发安全停止。"""
        if result.get("max_overlap_mm", 0) > self.limits["max_overlap_mm"]:
            return True, "penetration"
        if result.get("max_relative_slip_mm", 0) > self.limits["max_slip_mm"]:
            return True, "slip"
        return False, None

    def stop(self):
        self.stopped = True
