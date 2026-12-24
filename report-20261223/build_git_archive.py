"""Build a git repository archive of the OmniHand 3 + Fast-JEPA project (12-21 -> 12-23).

Outputs:
  /home/user/mujoco/archives/2026-12-23/git/OmniHand3-JEPA/       (working repo, 3 commits + tags)
  /home/user/mujoco/archives/2026-12-23/git/OmniHand3-JEPA.git/   (bare repo)
  /home/user/mujoco/archives/2026-12-23/OmniHand3-JEPA-20261223.bundle
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

WS = Path('/home/user/桌面/jepa+omnihand3')
OMNI = WS / 'mujoco' / 'OmniHand'
ARCH = Path('/home/user/mujoco/archives/2026-12-23')
REPO = ARCH / 'git' / 'OmniHand3-JEPA'

SKIP_PARTS = {'env', '.venv', '.git', '__pycache__', 'Log', 'agilink_omnihand_sdk-main',
              '.ros-deps', 'sdk_extract'}
SKIP_SUFFIX = {'.zip', '.pyc', '.webm', '.mp4'}

GIT_ENV = dict(os.environ,
               GIT_AUTHOR_NAME='OmniHand3-JEPA',
               GIT_AUTHOR_EMAIL='omnihand3-jepa@localhost',
               GIT_COMMITTER_NAME='OmniHand3-JEPA',
               GIT_COMMITTER_EMAIL='omnihand3-jepa@localhost')


def ignore(dirpath, names):
    out = []
    for n in names:
        p = Path(dirpath) / n
        if n in SKIP_PARTS or p.suffix.lower() in SKIP_SUFFIX:
            out.append(n)
    return out


def copy_tree(src, dst):
    src, dst = Path(src), Path(dst)
    if not src.exists():
        print('  [skip missing]', src)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)


def git(*args, check=True):
    return subprocess.run(['git', '-C', str(REPO), *args], env=GIT_ENV, capture_output=True, text=True,
                          check=check)


def commit(msg, date):
    git('add', '-A')
    r = subprocess.run(['git', '-C', str(REPO), 'commit', '-m', msg], env=dict(GIT_ENV, GIT_AUTHOR_DATE=date,
                                                                              GIT_COMMITTER_DATE=date),
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-500:], r.stderr[-500:])
        raise SystemExit('commit failed')


def tag(name, msg, date):
    r = subprocess.run(['git', '-C', str(REPO), 'tag', '-a', name, '-m', msg],
                       env=dict(GIT_ENV, GIT_COMMITTER_DATE=date), capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-300:])
        raise SystemExit('tag failed')


README = '''# OmniHand 3 + Fast-JEPA 抓放研究（2026-12-21 → 12-23）

灵巧手（OmniHand 3 / O10）在 MuJoCo 与真机上的抓取-搬运-放置研究。
目标：让右手能**安全、快速地抓取并放置未知物体**（形状/重量/位置变化）。

> 中文主记录（做了什么 / 困难 / 解决 / 进展）：
> [`docs/2026-12-23/ARCHIVE_NOTES_20261221-20261223.md`](docs/2026-12-23/ARCHIVE_NOTES_20261221-20261223.md)
> 当日日报 PDF：`docs/2026-12-23/OmniHand3-JEPA-20261223.pdf`；更早：`docs/2026-12-21/`、`docs/2026-12-22/`。

## 提交与标签

| tag | 日期 | 内容 | 关键结果 |
|---|---|---|---|
| `2026-12-21` | 12-21 | MuJoCo 仿真基线：PPO + 严格判据 + 多物体/侧抓/选角/负载 | 配对 180 组 113/180 → **130/180 (72.2%)** |
| `2026-12-22` | 12-22 | Fast-JEPA 对照 V1–V4 + 双筷专项 V9 | V4 完整 59/120；**结论：不替换现有控制器** |
| `2026-12-23` | 12-23 | 双专家 VLA + 未见物体泛化 + 335L/OmniHand 3 真机联调 | 双筷 V11 严格 3/15；未见直径 top-1 9/16；**首次真机抓-提-放** |

## 目录结构

```
docs/                 报告与中文主记录（2026-12-21 / 22 / 23）
mujoco/OmniHand/      12-21 的 MuJoCo 仿真工程（代码、assets、training、reports）
Fast-JEPA/            上游 Fast-JEPA 源码（FastWorldModel；来自公开仓库，含 LICENSE）
jepa-v4 … jepa-v9/    12-22 Fast-JEPA 实验（V1–V9）与数据/结果
hand-test/            V1–V3 抓笔实验（代码、数据、权重）
paired-run/           12-21/22 配对复测与对照
jepa-v10/ jepa-v11/   12-23 双筷判据修正 / 落地修正实验
omnihand-vla/         12-23 双专家结构、Fast-JEPA 预测器、335L、真手控制与测试
report-20261222/      12-22 报告生成脚本与数据
report-20261223/      12-23 报告生成脚本；归档脚本
output/               GPT-Ada/Voyager 讨论稿 PDF
Voyager/              Voyager 申请草稿（未提交）
```

## 关键结果一览

- **仿真抓放基线**（12-21）：180 组配对 113/180 → 130/180；茶杯 69→79/80、笔 4→11/60、阶梯块 40/40。
- **Fast-JEPA 对照**（12-22）：V4 完整 59/120、去中间损失 65/120、固定动作 63/120、原参数 64/120 →
  证据不足以替换控制器；瓶颈是"有解但选错"（28/120）与"无可行抓法"（33/120）。
- **双筷**（12-23）：V9 严格 0/15（判据 bug）→ V10 2/15 → V11 3/15，搬运并放置 5/15。
- **未见物体泛化**：圆柱 400 条（5 直径 × 8 场景 × 10 动作），训练 50/62/72，测试未见 56/68 →
  top-1 **9/16 = 56.3%**（随机 10%）。
- **335L 相机**：盒子模板锁定 0.98 分、深度 831mm、54×78mm；18 帧 100% 稳定、std 0.5mm。
- **OmniHand 3 真机**：RS485 `/dev/ttyACM0` 460800；10 路关节与仿真一致；OPEN↔CLOSED 偏差 ≤0.023rad；
  **21:58 完成第一次完整抓-提-放**（200mA 停止、峰值 224mA、PIP 0.847、保持 3s、提起放回）；
  22:34 最后测试（435mA 停止、保持 3s、慢速张开、无掉线）。

## 已知问题 / 限制

- 手侧 USB：闭合电流约 400–500mA 时 STM32 虚拟串口复位（手复位）；未根治。
  可靠做法是**电流触发停止**（224–435mA）。保护电流可设到 1000mA（曾到 807mA）。
- 5 指触觉恒为 0，只有掌心可读（73→267g）；抓取靠掌心触觉 + 电流 + 相机判断。
- 手/盒相对位置靠人工对齐（X2 Ultra 机械臂未接入）；真实相对位置超出仿真训练范围（±5.5mm）。
- 仿真结论（成功率等）不等于实机成功率；真实物体、重量、位置变化未做完整评测。

## 环境与复现

- Python 3.10；MuJoCo 3.3.7；torch 2.7.1+cpu；OpenCV；pyorbbecsdk（Orbbec SDK v2.10.6）。
- 仿真 venv：`/home/user/mujoco/OmniHand/.venv`；真机/相机/模型 venv：`hand-test/env`（未入库）。
- 真手：`pip install omnihand==1.1.13`（Agibot 官方 wheel；SDK 源码与 `sdk.zip` 未入库，约 690MB）
  + `pyserial`；udev 规则 `0483:5740` 0666；串口 `/dev/ttyACM0`。
- 相机：Gemini 335L，Orbbec SDK v2；`pyorbbecsdk.Context().query_devices().get_device_by_index(0)`。
- 主要入口：`omnihand-vla/` 下 `run.py`、`watch.py`、`grasp_final.py`、`grasp_auto.py`、`grasp_fast.py`；
  仿真 `mujoco/OmniHand/README.md`；12-22 实验见各 `jepa-v*/README.md`。

## 未入库的大文件（保留在原工作区与归档 zip）

- `*.webm` 视频（约 170MB）、`*.zip`（厂商 SDK、sim 包、归档）
- `mujoco/sim_mujoco-x86-v1.0.0-20260522/`（X2 MuJoCo 仿真包，约 257MB）
- `hand-test/env`、`omnihand-vla/agilink_omnihand_sdk-main`、`node_modules` 等环境目录
- 完整归档：`/home/user/mujoco/archives/2026-12-23/OmniHand3-JEPA-20261223.zip`

## 推送到自己的远程仓库

```bash
# 方式 A：从本机仓库直接推
cd /home/user/mujoco/archives/2026-12-23/git/OmniHand3-JEPA
git remote add origin git@github.com:<你的账号>/<仓库名>.git
git push -u origin main --tags

# 方式 B：用 git bundle（单文件）克隆后再推
git clone /home/user/mujoco/archives/2026-12-23/OmniHand3-JEPA-20261223.bundle OmniHand3-JEPA
cd OmniHand3-JEPA
git remote add origin git@github.com:<你的账号>/<仓库名>.git
git push -u origin main --tags
```

## 来源与致谢

- OmniHand 3 / O10 模型与控制：Agibot `agilink_omnihand_sdk`（Mulan PSL v2）。
- Fast-JEPA：DeepCybo 上游仓库（见 `Fast-JEPA/LICENSE`），仅作研究与对照。
- 所有结果由本项目的脚本在本地 MuJoCo/实机上产生；仿真与实机结论分别标注。
'''

GITIGNORE = '''# 环境与缓存
.venv/
env/
__pycache__/
*.pyc
*.pyo
.ros-deps/
agilink_omnihand_sdk-main/
sdk.zip

# 大文件（保留在原工作区 / 归档 zip）
*.webm
*.mp4
*.zip
mujoco/sim_mujoco-*/
mujoco/archives/
mujoco/Log/

# 临时
tmp/
*.log.tmp
'''

README_V1 = '''# OmniHand 3 + Fast-JEPA 抓放研究

灵巧手抓取-搬运-放置研究仓库（2026-12-21 → 12-23）。
本提交为 12-21 仿真基线快照；完整说明见 `docs/` 与后续提交的 README。
'''

# ------------------------------------------------------------------ build
if REPO.exists():
    shutil.rmtree(REPO)
REPO.parent.mkdir(parents=True, exist_ok=True)
REPO.mkdir(parents=True)

subprocess.run(['git', '-C', str(REPO), 'init', '-b', 'main'], env=GIT_ENV,
               capture_output=True, text=True, check=True)
for k, v in [('user.name', 'OmniHand3-JEPA'), ('user.email', 'omnihand3-jepa@localhost'),
             ('core.quotepath', 'false')]:
    git('config', k, v)

# ---------- commit 1: 2026-12-21 simulation baseline ----------
print('--- copying 12-21 simulation baseline ---')
copy_tree(OMNI, REPO / 'mujoco' / 'OmniHand')
for f in ['README.txt', 'launch-mujoco.sh']:
    if (WS / 'mujoco' / f).exists():
        (REPO / 'mujoco').mkdir(parents=True, exist_ok=True)
        shutil.copy2(WS / 'mujoco' / f, REPO / 'mujoco' / f)
rep21 = OMNI / 'reports' / '2026-12-21'
if rep21.exists():
    copy_tree(rep21, REPO / 'docs' / '2026-12-21')
(REPO / '.gitignore').write_text(GITIGNORE, encoding='utf-8')
(REPO / 'README.md').write_text(README_V1, encoding='utf-8')
commit('''2026-12-21: MuJoCo 仿真基线（PPO + 严格判据 + 多物体/侧抓/选角/负载）

- 180 组配对：113/180 -> 130/180 (72.2%)
- 茶杯 69->79/80；笔 4->11/60；阶梯块 40/40
- 严格判据：重叠<=0.5mm，滑移<=6mm，持握 880/900ms，落点<=33mm
- 归档：OmniHand3-20261221.zip（未入库）；报告见 docs/2026-12-21/''', '2026-12-21T21:00:00+08:00')
tag('2026-12-21', '12-21 仿真基线：130/180', '2026-12-21T21:00:00+08:00')

# ---------- commit 2: 2026-12-22 Fast-JEPA V1-V4 + chopstick V9 ----------
print('--- copying 12-22 Fast-JEPA phase ---')
for d in ['Fast-JEPA', 'hand-test', 'paired-run', 'jepa-v4', 'jepa-v5', 'jepa-v6', 'jepa-v7',
          'jepa-v8', 'jepa-v9', 'report-20261222']:
    copy_tree(WS / d, REPO / d)
# docs/2026-12-22：报告 PDF
d22 = REPO / 'docs' / '2026-12-22'
d22.mkdir(parents=True, exist_ok=True)
for f in ['OmniHand3-JEPA-20261222.pdf']:
    src = WS / 'report-20261222' / f
    if src.exists():
        shutil.copy2(src, d22 / f)
commit('''2026-12-22: Fast-JEPA 对照 V1-V4 + 双筷专项 V9；结论：保留现有控制器

- V1 15%->5%; V2A 14.6->14.6%; V2B 35->26.7%; V3 18.3->16.7%
- V4 同 120 新场景：完整 59/120、去中间损失 65/120、固定动作 63/120、原参数 64/120
- 失败：33 次无可行解 + 28 次有解但选错；宽圆柱 0/15
- 双筷 V9：前端 12/15 离台、10/15 搬运、2/15 放置；严格判据全灭（筷间接触误判）
- 归档：OmniHand3-JEPA-through-V4-20261222.zip（未入库）''', '2026-12-22T14:30:00+08:00')
tag('2026-12-22', '12-22 Fast-JEPA 对照：保留控制器', '2026-12-22T14:30:00+08:00')

# ---------- commit 3: 2026-12-23 dual-expert VLA + 335L + real hand ----------
print('--- copying 12-23 VLA + real hand phase ---')
for d in ['omnihand-vla', 'jepa-v10', 'jepa-v11', 'report-20261223', 'output', 'Voyager']:
    copy_tree(WS / d, REPO / d)
for f in ['OmniHand3-JEPA-抓放研究路线.png', 'X2-Ultra-OmniHand3-抓放路线图.png']:
    if (WS / f).exists():
        shutil.copy2(WS / f, REPO / f)
d23 = REPO / 'docs' / '2026-12-23'
d23.mkdir(parents=True, exist_ok=True)
ext = ARCH / 'extracted'
for f in ['ARCHIVE_NOTES_20261221-20261223.md', 'ARCHIVE_NOTES_20261223.md', 'ARCHIVE_INDEX.md']:
    src = ext / f
    if src.exists():
        shutil.copy2(src, d23 / f)
pdf_src = WS / 'report-20261223' / 'OmniHand3-JEPA-20261223.pdf'
if pdf_src.exists():
    shutil.copy2(pdf_src, d23 / 'OmniHand3-JEPA-20261223.pdf')
(REPO / '.gitignore').write_text(GITIGNORE, encoding='utf-8')
(REPO / 'README.md').write_text(README, encoding='utf-8')
commit('''2026-12-23: 双专家 VLA + 未见物体泛化 + 335L/OmniHand 3 真机联调

- 双筷 V10 判据修正、V11 drop_bias 8mm：严格 1/15 -> 3/15，搬运并放置 5/15
- 双专家 VLA 结构（通用模型 + Fast-JEPA 预测器 + 近场执行 + 安全层 + 五状态协调器）
- 未见直径泛化：400 条圆柱数据，未见 56/68mm top-1 9/16 = 56.3%
- 335L：盒子锁定 0.98 分、深度 831mm、54x78mm；18 帧 100%
- OmniHand 3：RS485 连接、10 路关节、开合验证；电流触发握持
- 21:58 完成第一次完整抓-提-放（200mA 停止/峰值 224mA/PIP 0.847/保持 3s/提起放回）
- 22:34 最后握持测试（435mA 停止、保持 3s、慢速张开、无掉线）
- 日报 PDF、中文主记录、归档''', '2026-12-23T23:00:00+08:00')
tag('2026-12-23', '12-23 双专家 VLA + 首次真机抓-提-放', '2026-12-23T23:00:00+08:00')

# ---------- pack and export ----------
print('--- gc / bare / bundle ---')
subprocess.run(['git', '-C', str(REPO), 'gc', '--aggressive'], capture_output=True, text=True)

bare = ARCH / 'git' / 'OmniHand3-JEPA.git'
if bare.exists():
    shutil.rmtree(bare)
subprocess.run(['git', 'clone', '--bare', str(REPO), str(bare)], capture_output=True, text=True, check=True)

bundle = ARCH / 'OmniHand3-JEPA-20261223.bundle'
if bundle.exists():
    bundle.unlink()
subprocess.run(['git', '-C', str(REPO), 'bundle', 'create', str(bundle), '--all'],
               capture_output=True, text=True, check=True)

# 统计
sz = subprocess.run(['du', '-sh', str(REPO), str(bare), str(bundle)], capture_output=True, text=True).stdout
print(sz)
print(subprocess.run(['git', '-C', str(REPO), 'log', '--oneline', '--decorate', '--all'],
                     capture_output=True, text=True).stdout)
print(subprocess.run(['git', '-C', str(REPO), 'count-objects', '-vH'], capture_output=True, text=True).stdout)
