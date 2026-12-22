# OmniHand 3 抓笔松手实验

本机重播可在此目录执行 `MUJOCO_GL=egl /home/user/mujoco/OmniHand/.venv/bin/python live.py`，Q 退出。replay.webm 依次展示模型选择的场景 50、48、49，分别为一次通过和两次穿透超限。

## 方法和限制

原项目的优化抓笔控制器负责视觉定位、夹持和搬运。放笔前从 MuJoCo 读取物体位姿、关节位置、接触状态和视觉目标。输入不含质量标签、未来观测或结果。6 个候选的参数为松手步数、指组延迟比例和腕部抬升量，详见 simulate.py 中的 plans。方案 0 为原有 530 步同步松手。使用固定仿真状态特征和官方 FastWorldModel 缩小版，预测释放中段特征及最终通过、穿透和若干物理统计量。若中段前已经中止，用起始帧代替中段标签。以预测通过概率减穿透概率排序。只预测松手后的结果，早先抓持失败无法靠松手挽回。未复现完整视觉 JEPA、动作生成器或 CEM。

训练 48 组场景，留出 20 组，每组 6 次完整物理仿真。先执行所有候选，再按留出场景起始观测离线选取对应结果。每个场景的候选放在同一分区。原控制器 3/20 通过，模型 1/20 通过。即使事后总能选中成功候选，也只有 3/20 能通过。下一轮应扩展到落笔高度、姿态和抓取阶段。无实机运行。

## 本机重跑

以下命令依次重新生成仿真数据、训练并评估、导出视频，会覆盖同名结果。依赖上级 Fast-JEPA 源码 6d61766 和本机原有 OmniHand 项目及其训练参数。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
/home/user/mujoco/OmniHand/.venv/bin/python simulate.py
env/bin/python learn.py
/home/user/mujoco/OmniHand/.venv/bin/python simulate.py film
```
