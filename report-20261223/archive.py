"""今天（2026-12-23）实验归档：打包代码、日志、报告、数据与结果。

排除：SDK 源码/压缩包（agilink_omnihand_sdk-main、sdk.zip）、venv、__pycache__、
      webm/mp4 视频、zip。
"""
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from zipfile import ZIP_DEFLATED, ZipFile

d = Path(__file__).resolve().parent          # report-20261223
root = Path('/home/user/桌面/jepa+omnihand3')
out = Path('/home/user/mujoco/archives/2026-12-23')
out.mkdir(parents=True, exist_ok=True)
name = out / 'OmniHand3-JEPA-20261223.zip'

SKIP_PARTS = {'.git', 'env', '__pycache__', 'Log', 'agilink_omnihand_sdk-main', '.venv'}
SKIP_SUFFIX = {'.zip', '.pyc', '.webm', '.mp4'}
# 12-24 才加入的文件：12-23 归档不含它们（保持 12-23 快照的原始内容）
SKIP_NAMES = {
    'collect_multi.log', 'collect_multi.py', 'collect_multi2.log', 'collect_multi2.py',
    'geo_gen.pt', 'geo_gen.py', 'geom.py', 'multi.jsonl', 'multi.py', 'multi2.jsonl',
    'multi2_jepa.pt', 'multi_jepa.pt', 'multi_library.npy', 'search_multi.log',
    'search_multi.py', 'test_geo_gen.log', 'test_geo_gen.py', 'train_geo_gen.py',
    'train_multi.py', 'train_multi2.py', 'watch_gen2.log', 'watch_multi.log',
    'watch_multi.py', 'watch_multi2.log', 'watch_multi2.py',
}

README = '''OmniHand 3 + Fast-JEPA 抓放实验归档   2026-12-23
====================================================
先读 ARCHIVE_NOTES_20261221-20261223.md（12-21 → 12-23 全周期中文主记录：
做了什么 / 困难 / 怎么解决 / 进展），再看 ARCHIVE_NOTES_20261223.md（12-23 当日版），
再读 report-20261223/OmniHand3-JEPA-20261223.pdf（5 页日报）。
可读版：ARCHIVE_INDEX.md（文件索引）、ARCHIVE_TEXT.md（纯文本合集）。

今日要点
- 双筷 V10（抓持判据修正：筷间接触按内部接触）、V11（drop_bias=8mm）：
  同 15 场测试严格成功 1/15 → 3/15，搬运并放置 3/15 → 5/15，穿透超限 5→7。
- Fast-JEPA 未见直径泛化：训练 {50,62,72}mm、测试 {56,68}mm；
  top-1 命中 9/16 = 56.3%（随机 10%）；400 条数据 = 5×8×10。
- 双专家 VLA 结构（omnihand-vla/）：通用模型 + FastWorldModel JEPA 预测器 +
  近场动作库 + 五状态协调器 + MuJoCo 真环境；双筷 5/12 vs top-1 3/12。
- Gemini 335L：RGB-D 接通，盒子模板锁定 0.98 分、深度 831mm、54×78mm；
  立/平双模板，18 帧 100% 稳定。
- OmniHand 3：RS485 /dev/ttyACM0 460800、device_id=1、右手 O10；10 路关节与仿真顺序一致；
  OPEN↔CLOSED 往返通过；电流触发停止的真机握持：21:58 完成一次完整抓-提-放
  （200mA 停止，峰值 224mA，PIP 0.847，保持 3s，提起并放回），22:34 最后一次测试
  （435mA 停止，保持 3s，慢速张开）无掉线。
  335L 盒子位置记录：21:37 锁定 XYZ=(-81.5, -166.9, 831.0) mm 为负值
  （18 帧均值 (-81.6, -167.2, 832.4) mm）；21:51 之后为 (+331.3, +1.7, 690.0) mm。
- 已知问题：闭合电流 >~480mA 时手侧 USB 复位（dmesg 只有 disconnect，无 xHCI 报错）；
  手指触觉传感器恒为 0（掌心可读 190-300g）；手/盒相对位置靠人工对齐（无 X2 臂）；
  模型相对位置输入被裁到仿真训练范围 ±5.5mm。

目录
- report-20261223/   本报告 PDF、make_pdf.py、archive.py
- omnihand-vla/      双专家结构、Fast-JEPA、335L 与真手控制脚本、测试日志、模板、数据(gen.jsonl, vla_train.jsonl)
- Fast-JEPA/         FastWorldModel 训练/推理代码（assets 一并打包）
- jepa-v10/ jepa-v11/ 双筷判据修正与落地修正实验（不含 webm 视频）

排除项
- agilink_omnihand_sdk-main/ 与 sdk.zip（厂商 SDK，约 690MB，未改）
- *.webm 视频（在工作区 jepa-v10/jepa-v11 中）
'''

manifest = {}
with ZipFile(name, 'w', compression=ZIP_DEFLATED, compresslevel=5) as z:
    def add(arc, data):
        assert arc not in manifest, arc
        z.writestr(arc, data)
        manifest[arc] = sha256(data).hexdigest()

    add('README.txt', README.encode('utf-8'))

    # 可读版主记录与索引（从 extracted 目录一并收进 zip）
    for extra in ['ARCHIVE_NOTES_20261221-20261223.md', 'ARCHIVE_NOTES_20261223.md', 'ARCHIVE_INDEX.md', 'ARCHIVE_TEXT.md']:
        fp = out / 'extracted' / extra
        if fp.exists():
            add(extra, fp.read_bytes())

    # 报告目录
    for p in sorted(d.iterdir()):
        if p.is_file() and p.suffix in ('.pdf', '.py'):
            add(f'report-20261223/{p.name}', p.read_bytes())

    def walk(base, prefix):
        for p in sorted(base.rglob('*')):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(base)
            if set(rel.parts) & SKIP_PARTS:
                continue
            if p.suffix.lower() in SKIP_SUFFIX or p.name in SKIP_NAMES:
                continue
            add(f'{prefix}/{rel.as_posix()}', p.read_bytes())

    walk(root / 'omnihand-vla', 'omnihand-vla')
    walk(root / 'Fast-JEPA', 'Fast-JEPA')
    walk(root / 'jepa-v10', 'jepa-v10')
    walk(root / 'jepa-v11', 'jepa-v11')

    (out / 'MANIFEST.sha256').write_text(
        '\n'.join(f'{h}  {n}' for n, h in sorted(manifest.items())) + '\n')

zip_sha = sha256(name.read_bytes()).hexdigest()
Path(str(name) + '.sha256').write_text(f'{zip_sha}  {name.name}\n')
copy2(d / 'OmniHand3-JEPA-20261223.pdf', out / 'OmniHand3-JEPA-20261223.pdf')
copy2(d / 'make_pdf.py', out / 'make_pdf.py')
copy2(Path(__file__), out / 'archive.py')

print('zip:', name, f'{name.stat().st_size/1e6:.1f} MB')
print('files:', len(manifest), 'sha256:', zip_sha)
