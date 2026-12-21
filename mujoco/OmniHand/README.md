# OmniHand 3 右手抓放仿真

## 双目标 RGB 定位、宽圆柱和抓取角度

在 `/home/user/mujoco/OmniHand` 中运行。第一条重现训练过程中窗口抽样展示的回合，含失败记录。第二条只看宽圆柱的最终策略，去掉 `--wide` 可循环看全部物体。

```bash
.venv/bin/python dual_rgb.py --training-replay
.venv/bin/python dual_rgb.py --play --wide
```

左下角是抓取前的仿真 RGB 图像，红十字对应橙色物体，绿十字对应蓝色放置标记。模型从颜色分割的像素中心和相机标定估算两个平面位置。下面两幅图显示接触点的俯视和侧视投影，青色为拇指，黄色为其他手部接触。画面中的 yaw 是本回合手腕绕竖直轴的固定角度。仿真先在手移开的姿态采集图像，再初始化手的接近姿态，两姿态之间没有规划机械臂路径。物体类别和尺寸已知，提起后的物体位置来自仿真状态。此实验没有连接实体设备。

在前一轮 focused 权重的基础上，分别搜索手腕朝向、抓取与释放参数，再用 PPO 微调连续动作。12 类训练物体包含之前的八类及胶囊体、小立方体、扁椭球和中等直径圆柱。宽圆柱有额外的独立搜索批次。另留两种未训练尺寸做测试。通过条件沿用限力手腕场景，最大重叠 0.5 mm，最大相对滑移 6 mm，释放后中心距目标小于 33 mm。

以下命令分别重新训练和单独比较宽圆柱的七种角度。重新训练会覆盖 `training/strict_rgb/dual_rgb/` 中的模型与日志。训练使用 10 个后台进程，窗口展示部分实际训练回合，批次计算时画面会暂停。结束后窗口切换到策略回放，可关窗后再运行角度测试。

```bash
.venv/bin/python dual_rgb.py
.venv/bin/python angle_check.py
```

`policy.npy` 每行存储一种物体的 10 个动作偏移和手腕角度。`rollouts.jsonl` 记录实际动作参数、起点、目标、相机误差和物理判定。`evaluation.json` 使用相同的相机输入流程和随机场景比较训练前后的策略。`angles.json` 在另一组相同起点和目标下固定其他参数，仅改变手腕角度。

在当前电脑的终端运行：

```bash
cd /home/user/mujoco/OmniHand
.venv/bin/python demo.py
```

MuJoCo 窗口会循环播放接近、合拢、提起、转移和释放。青色点标示拇指接触，黄色点标示其他手部接触，箭头表示法向作用方向。只显示当前具有有效法向力的手与物体接触。终端会打印每次判定及测量值。使用 `--headless` 可运行正常抓放、强制穿透和禁用手部碰撞三项检查。

此回归场景使用已知圆柱位置、窄托台和重新标定的手指与腕部目标。腕部通过有限力的滑动关节伺服，手指由原模型的驱动器控制。圆柱由重力、接触和摩擦驱动。通过条件包含全程重叠不超过 0.5 mm、空中持续相对接触及向上支撑、物体相对手腕的滑移在阈值内，以及释放后在目标台上稳定停住。

右手关节、驱动器、耦合和网格来自 [AGILINK OmniHand 3 技术文档的模型包](https://www.agilink-ai.com/OmniHand/15.html)。演示场景为 `assets/MJCF/pick_place.xml`。在另一台电脑复现时，可在 Python 虚拟环境中用 `python -m pip install -r requirements.txt` 安装依赖。

## 限力手腕、多物体与 RGB 目标训练

在本目录运行以下命令。第一条回放已保存的策略，第二条重新训练并覆盖 `training/strict_rgb/` 中的训练记录、权重和评测。

```bash
.venv/bin/python train_checked.py --play
.venv/bin/python train_checked.py --episodes 216 --watch-every 19
```

TRAIN PPO 显示带探索噪声的实际训练回合。每次显示结束后，窗口会停在判定画面，直到下一个抽样回合。红色表示重叠超限。关闭窗口后计算继续，也可以用 `--headless` 从头无窗口训练。评测结束后，窗口循环展示所选策略，REPLAY unseen 表示未参与训练和选模的尺寸。

训练从固定的圆柱抓放轨迹和零残差权重开始。两个 PPO 策略分别调整手腕和手指，以及搬运距离和放低高度。圆柱、方块、球、高圆柱、长方块和椭球每批各练四次。物体中心从窄托台中心向两个方向各随机偏移最多 5.5 mm。放置目标在托盘上随机变化，控制器用仿真俯视 RGB 图像中的蓝标估计目标。形状、起点和提起后的位置使用仿真状态。此脚本不连接 Gemini 335L、X2 或实体手。

手与物体、手与台面或物体与环境的重叠超过 0.5 mm 时立即结束并给 −2 分。持续对向接触可得部分奖励。完整成功还要求通过搬运支撑、接触连续性和滑移检查，释放后物体稳定接触目标台，脱离手指，中心距目标小于 33 mm。

每 24 回合在固定的 12 个验证场景上比较更新后的策略，优先选成功次数最多的，再比较平均奖励。`progress.csv` 逐回合记录训练数据。`policy.npz` 保存选中的权重。`evaluation.json` 比较零残差和所选策略在相同独立场景中的表现，每种物体各测五次。宽圆柱和矮方块仅用于测试与回放。

### 后续实验与接触点回放

```bash
.venv/bin/python train_checked.py --training-replay
.venv/bin/python train_checked.py --refined
.venv/bin/python train_checked.py --focused
```

第一条从第二轮带探索噪声的 PPO 训练记录中每隔 37 回合取一条，用记录的动作、物体起点和目标重新运行物理仿真，包含失败回合。后两条分别循环测试第二轮和第三轮的策略。左下角显示每回合开始时的目标相机图像，下面两幅图是以物体为中心的受力接触点俯视图和侧视图，圆环间隔 10 mm。箭头表示法向，侧视图中重叠的点可在俯视图中区分。

复现实验时先运行第一轮训练，再依次运行以下命令。默认使用 12 个仿真进程。第二轮会覆盖 refined 目录的结果，第三轮会读取 focused 目录已有的完整批次并从断点继续。如需重新计算第三轮，请先将 focused 目录移到其他位置保存。

```bash
.venv/bin/python refine_checked.py
.venv/bin/python focus_checked.py
```

第二轮在固定反馈控制器上为六种物体分别搜索动作偏移，再用 PPO 微调，逐类按验证成绩保留策略。部分形状保留搜索阶段的参数。第三轮仅对高圆柱和椭球追加采样搜索，其他参数保持原样。结果分别保存在 `training/strict_rgb/refined/` 和 `training/strict_rgb/focused/`。每个目录包含 `policy.npz`、`evaluation.json` 和逐回合的 `rollouts.jsonl`。每轮测试种子不同，请在同一轮内比较策略。未训练的宽圆柱和矮方块分别使用圆柱和方块的策略。

## 历史版强化学习与观看

旧 PPO 权重与已有评测文件是在原接触设置下生成的历史记录。策略评测和相机预演现在用接触力、对向接触、滑移及 0.5 mm 重叠上限重新判定，超过上限会给负奖励。当前通过的动作是限力腕部场景中的单圆柱回归动作。

```bash
.venv/bin/python train.py --episodes 480 --watch-every 17
.venv/bin/python train.py --play
.venv/bin/python train.py --play --calibrated
```

第一条命令训练并播放抽样的实际训练回合，第二条命令播放保存的策略。训练过程中关闭窗口会继续执行剩余回合。加上 `--headless` 可以从终端训练。每次训练都会更新 `training/progress.csv`、`training/policy.npz` 和最终的 `training/evaluation.txt`。带 `--calibrated` 的策略从每种物体单独标定的抓放动作开始，训练结果写入 `training/calibrated/`，第三条命令播放该策略。

策略使用两阶段残差 PPO。抓取阶段调整腕部位置和手指闭合角，搬运阶段根据提起后的物体位置和指定目标调整移动距离和释放高度。基础轨迹提供接近、抓、抬升、搬运、释放的动作顺序。训练随机改变圆柱、盒子、球的起点和目标。蓝色圆标表示运行时给出的目标，控制器直接读取仿真坐标和形状标识。

独立测试对每种形状使用 20 个新起点和新目标，比较训练前的控制器和验证集选出的策略。成功需要物体被提起、搬运后仍离开台面，且释放后在目标台上停稳并落在目标点 4.3 cm 内。这一版本只测试了三种预设形状，腕部由仿真程序移动。

## 历史版多物体与 RGB 放置目标

```bash
.venv/bin/python train_camera.py --episodes 392 --watch-every 17
.venv/bin/python train_camera.py --play
```

第一条命令从上次标定版 PPO 权重继续训练，并在 MuJoCo 里显示抽样的实际训练回合。第二条命令在训练结束后观看保存的策略。每个回合的蓝色圆标随机移动。俯视 RGB 相机找到蓝色标记后，使用相机标定和托台高度换算得到放置坐标。策略以这个估计位置为输入，仿真真值用于计算奖励和评测。物体起点、形状类别和提起后的物体状态仍来自仿真。

训练物体包括圆柱、方块、球、高圆柱、长方块、椭球和胶囊体。宽圆柱和矮方块仅用于评测与回放，训练和模型选择均未使用它们。训练记录、策略和独立测试结果位于 `training/camera/`。

## Gemini 335L 与 X2 只读预演

```bash
.venv/bin/python dry_run.py             # 用仿真 RGB 样例检查窗口
.venv/bin/python dry_run.py --camera   # 只读取 Gemini 335L 的 RGB
```

当前预演针对约 50 mm 高的橙色圆柱和蓝色放置标记。使用实际相机时，把 7×5 ChArUco 标定板平贴在桌面上，方格边长 25 mm，标签边长 18 mm，字典为 DICT_4X4_50。让标定板、圆柱和蓝标同时出现在画面中。蓝标应位于圆柱沿标定板右向约 0.7–10.3 cm、板的上向约 10.4–19.6 cm 的范围内。真机阶段的目标和圆柱水平位置由 RGB 图像与已知平面高度得到。

看到识别标记后按 **P** 固定相机帧并计算预演。左侧显示相机识别结果和投影到图像的候选腕部路径，中间显示 OmniHand 3 仿真，右侧显示 X2 的位置逆解。**空格**播放或暂停纯仿真动作，**R**重新取景，**Q**或 **Esc**退出。

X2 默认使用示意性的台面变换。测得实际外参后，可向 `--camera` 追加 `--x2-registration path.json`，其中 `board_to_x2_world_4x4` 是从标定板右、上、离台面三轴到 X2 站立仿真世界坐标的 4×4 刚体变换，平移单位为米。右侧仅做腕部位置逆解，实际安装偏移、姿态、碰撞和真机关节起始状态需单独校验。预演全程没有 ROS 发布器、机械臂控制连接或灵巧手写入。

## 宽圆柱水平侧抓

用 `.venv/bin/python side_test.py --play` 回放 90° 侧抓和接触减速放置，录像在 `training/strict_rgb/dual_rgb/side/side.webm`。场景用固定腕部倾角，水平接近和退出，竖直提起。托盘受力信号来自仿真。

要重新生成数据，按顺序运行 side_grasp.py、side_test.py、side_release.py、touchdown.py 和 export_side.py。前两步搜索水平侧抓参数并与不同倾角比较，接着比较释放高度，最后测试接触反馈并导出录像。脚本覆盖 side 目录下对应文件。导出需要 GStreamer 和 VP8 插件。各组起点不同，应在各自的 JSON 报告中比较。

## 14 种物体的水平侧抓

```bash
.venv/bin/python multi_side.py --play
```

窗口按物体轮换，每回合读取最近保存的参数和新的随机起点、放置目标。左下角显示抓取前 RGB 图像和受力接触点。手腕倾角固定为 90°，按物体选择水平接近方向、手腕滚转、闭合和放置参数，最后 20 mm 减速并在检测到托盘支撑时停止下降。

用 `.venv/bin/python multi_side.py` 重新搜索参数并覆盖 `training/strict_rgb/dual_rgb/side/multi/` 中的模型和测试记录。初始参数取自宽圆柱侧抓和原有俯抓策略。使用 12 种物体做三轮随机搜索，每轮在固定验证集上按逐类成功次数和平均奖励选参。另两种尺寸不参加搜索或选择，分别沿用小立方体和宽圆柱的侧抓参数。形状类别与尺寸由仿真提供。每种物体独立测试 10 次，俯抓和侧抓使用配对的随机起点和放置目标。两套策略的闭合、释放方式也有差异，测试比较完整策略。

`evaluation.json` 汇总成功次数，`rollouts.jsonl` 包含逐回合动作和接触测量。用 `.venv/bin/python export_multi.py` 核对测试配对与成功记录，按每种物体的首个侧抓测试重新仿真并导出 `multi.webm`，包含失败样本。导出使用 GStreamer VP8。

## 由 RGB-D 图像选择抓取角度

```bash
.venv/bin/python vision_angle.py --play
```

AUTO 窗口显示视觉匹配的形状、所选倾角和估计高度。0° 是俯抓，90° 是水平侧抓，另有 30°、45° 和 70° 三种斜抓。左下角是接近前的 RGB 帧及接触点投影，青色为拇指，黄色为其他手部接触。遇到未训练尺寸时界面显示最接近的训练形状。仿真场景固定为托台上一个橙色物体和蓝色目标，物体无随机旋转。

策略使用同一仿真相机的 RGB 掩膜和深度图，测量投影宽度、长度、高度、轮廓填充率和表面深度变化。用 12 种训练物体各 6 帧建立形状参考，动作选择仅接收这些视觉特征、已学习的统计量和训练探索噪声。它按视觉相似度加权估算五个倾角的回报，从最相近的参考形状取得手指、手腕和释放参数。斜抓复用侧抓参数并调整倾角。场景编号用于生成物体和记录判定，执行时沿用视觉匹配出的参考尺寸和提起后的仿真物体位置。未接入 Gemini 335L 或 X2。

本轮使用上下文多臂老虎机算法。每批 36 回合，先探索未试过的倾角，再根据累计回报、采样次数和随机扰动选角度。回报中 90% 来自严格成功判定，10% 来自归一化的原抓放奖励。之前的手指和手腕控制参数固定。用以下命令重新训练并生成两段录像。训练覆盖 `training/strict_rgb/dual_rgb/side/multi/vision_angle/` 下的同名结果。窗口显示每隔一批及最后一批的一个实际训练回合，批次之间画面暂停。训练结束后自动评测，再循环播放。导出录像使用 GStreamer VP8。

```bash
.venv/bin/python vision_angle.py
.venv/bin/python export_vision_angle.py --training
.venv/bin/python export_vision_angle.py
```

`policy.npz` 包含视觉参考、样本计数和回报总和，依赖上级目录已保存的俯抓和侧抓策略。`training.webm` 按原探索随机种子和逐批回报重建训练窗口展示的回合。`auto.webm` 展示独立测试中每种物体的首个自动选角回合。`evaluation.json` 对照固定俯抓、固定侧抓和自动选角，三者使用相同起点、目标和视觉输入。测试中有两种未参与训练的尺寸。`rollouts.jsonl` 记录每回合图像特征、参数、倾角和接触指标。

## 带把茶杯、笔和不规则阶梯块

运行 `.venv/bin/python complex_grasp.py --play` 循环查看仿真相机、抓取姿态和受力接触点。结果位于 `training/strict_rgb/dual_rgb/side/multi/vision_angle/complex/`。录像 `final.webm` 选取配对测试中茶杯、阶梯块的首个回合和笔的首个失败、首个成功回合。

物体均为多几何体组成的单个自由刚体。空杯由底、20 段杯壁、10 段环形把手组成，杯身直径约 56 mm，高 58 mm。笔长约 137 mm，包括笔帽、笔夹、握把和笔尖。阶梯块带偏心凸台和突出臂。每个部件都参与接触力与穿透检查。茶杯额外要求落稳后轴线偏离竖直不超过 15°。没有模拟液体、物体破损或机械臂完整路径。

复现时依次运行 complex_grasp.py、pen_pinch.py、complex_test.py 和 export_complex.py。前两步分别做逐类参数搜索和指尖捏取搜索，沿用上一轮控制器与仿真 RGB-D 特征。最终按相机特征匹配三个形状参考，读取 pinch.json 中的抓取参数。complex_test.py 在每种物体 20 个新场景中比较原策略和适配策略，汇总为 paired.json，逐回合数据保存在 original_test.json 和 final_test.json。只随机变化托台上的起点和蓝色放置标记，物体初始朝向固定。导出需要 GStreamer VP8。重新运行会覆盖相应结果。

## 未知重量与杯中负载

```bash
.venv/bin/python watch_payload.py
.venv/bin/python watch_payload.py --video
```

窗口循环播放独立测试中的部分回合，第二条命令导出相同样本。窗口标出的总重是供观察者核对的仿真真值。估计重量来自手指与物体之间向上合力的时间平均，抬升结束时首次估计，搬运时更新。未形成有效对向支撑时可能无法估计。控制器只接收接触反馈，依据估计载荷修正腕部竖直跟踪和手指指令。底层力限制、滑移和碰撞判定沿用此前场景。真实机器人使用该控制方法还需要相应的传感测量和标定。

杯子空重 74 g。水按 1 g/mL 计算，以半径 24 mm、高度随水量变化的同轴圆柱近似。可用深度 54 mm，估算容量 97.7 mL。模型合并质量、重心和惯性张量，更新惯性坐标下的碰撞包围盒。蓝色水位只在观察窗口和录像中绘制，不进入策略输入。测试以全程最大倾角和杯口余量筛查静态溢出风险。倾角达到 arctan(剩余高度 / 内半径) 时判为有风险，不能算成功。这是保守几何检查，未模拟晃动、加速度引起的液面变化、溅出或失水。笔和阶梯块采用相同外形、均匀缩放密度。

按顺序运行 train_payload.py、check_payload.py 和 tune_load.py 可复现初次调参、物理核对与第二次调参。运行会覆盖对应结果。第二轮的固定控制器和载荷反馈控制器使用相同的起点、目标和物体重量，每组各 10 次。结果文件位于 `training/strict_rgb/dual_rgb/side/multi/vision_angle/complex/payload/refined/`，其中 gains.json 保存控制参数，evaluation.json 汇总结果，fixed.json 和 feedback.json 为逐回合记录。原始抓取参数仍来自上级 complex 目录的 pinch.json。

## 抓取参数与奖励优化实验

在 OmniHand 目录中运行以下命令对照优化前后的抓取动作、接触点和负载估计。

```bash
.venv/bin/python watch_optimized.py
.venv/bin/python watch_optimized.py --video
.venv/bin/python verify_optimized.py
```

REFERENCE 使用之前的负载反馈策略，SELECTED 使用新参数。窗口和录像选取茶杯和笔各一个改善案例、一个笔的失败案例，再显示一组 90 mL 杯和一组阶梯块。它们用来观察动作差异。成功率以完整的配对测试为准。数据位于 `training/strict_rgb/dual_rgb/side/multi/vision_angle/complex/payload/refined/optimized/`。最终汇总为 `final.json`，原始记录为 `reference.json` 和 `selected.json`。

优化沿用此前的 RGB-D 模板匹配和接触力反馈。新目标函数在 optimize_grasp.py 的 utility 中。完整成功加 6 分，穿透超限直接记负分。持续对向支撑和小落点误差可获部分奖励，滑移、重叠和杯体峰值倾角扣分。验证时先比较严格成功次数，再用平均目标函数值打破平局。原来的物理判定不变，接近满杯仍用静态杯口余量估计溢出风险。

按以下顺序可重新搜索和评测。默认使用 12 个仿真进程并覆盖同名结果。
1. `optimize_grasp.py` 对杯子和笔做分布采样搜索。杯子调整相机位置到手腕位置的映射、滚转和手指闭合参数。笔尝试拟合圆柱截面。
2. `release_search.py` 比较分阶段松手和同步松手。中间实验结果保存为 `paired.json`。
3. `entry_search.py` 保留杯子的新参数，笔从原有 RGB-D 捏取策略出发重新优化接近与闭合时长、指尖位置和放置偏移。最终策略使用 `offsets.npy` 的杯子参数和 `timing.json` 的笔参数，阶梯块保留原有控制。测试包含 140 组均衡场景和 40 组额外的近满杯与笔场景，合计每种策略 180 次。两种策略使用完全相同的场景和相机输入。未知真实质量只用于物理模拟和评价。
