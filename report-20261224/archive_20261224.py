"""2026-12-24 实验归档：多物体泛化 + per-object 候选 + 几何生成器。"""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path('/home/user/桌面/jepa+omnihand3')
out = Path('/home/user/mujoco/archives/2026-12-24')
out.mkdir(parents=True, exist_ok=True)
name = out / 'OmniHand3-JEPA-20261224.zip'

SKIP_PARTS = {'env', '.venv', '.git', '__pycache__', 'Log', 'agilink_omnihand_sdk-main'}
SKIP_SUFFIX = {'.zip', '.pyc', '.webm', '.mp4'}

README = '''OmniHand 3 多物体泛化与候选生成 归档   2026-12-24
================================================
先读 report-20261224/OmniHand3-JEPA-20261224.pdf（3 页日报）与 ARCHIVE_NOTES_20261224.md。

今日结论
- 多物体 Fast-JEPA 排序（13 物体）：全局 10 库动作 top-1 33%（训练 35.7%/未见 33.3%，穿透率 52%）
  -> 给每种物体搜一套 per-object 候选（K=4）后 top-1 升到 84-92%（训练 83.3%/未见 91.7%，穿透率 12%）。
- 瓶颈是「候选动作覆盖」，不是算力/模型大小（模型没变大、没加数据、纯 CPU）。
- 几何条件化候选生成器（留一法）：13 物体训的小 MLP 完全泛化不动（0/3）；最近邻复用是强基线（87%）。
- 正确架构：视觉/点云 -> 抓取提议器(分析式/大VLA) -> Fast-JEPA 打分 -> 近场执行 + 安全。

目录
- omnihand-vla/  今日全部脚本/数据/权重/日志（multi*.py、search_multi.py、geom.py、geo_gen.py 等）
- jepa-v11/wrist.py  放宽摩擦断言（非圆柱物体 contact friction = hand 的 max，原断言过严）
- report-20261224/  日报 PDF、ARCHIVE_NOTES_20261224.md、生成脚本
'''

manifest = {}
with ZipFile(name, 'w', compression=ZIP_DEFLATED, compresslevel=5) as z:
    def add(arc, data):
        assert arc not in manifest, arc
        z.writestr(arc, data)
        manifest[arc] = sha256(data).hexdigest()

    add('README.txt', README.encode('utf-8'))

    def walk(base, prefix):
        for p in sorted(base.rglob('*')):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(base)
            if set(rel.parts) & SKIP_PARTS:
                continue
            if p.suffix.lower() in SKIP_SUFFIX:
                continue
            add(f'{prefix}/{rel.as_posix()}', p.read_bytes())

    walk(root / 'omnihand-vla', 'omnihand-vla')
    add('jepa-v11/wrist.py', (root / 'jepa-v11' / 'wrist.py').read_bytes())
    walk(root / 'report-20261224', 'report-20261224')

    (out / 'MANIFEST.sha256').write_text(
        '\n'.join(f'{h}  {n}' for n, h in sorted(manifest.items())) + '\n')

zip_sha = sha256(name.read_bytes()).hexdigest()
Path(str(name) + '.sha256').write_text(f'{zip_sha}  {name.name}\n')
print('zip:', name, f'{name.stat().st_size/1e6:.1f} MB', 'files:', len(manifest), 'sha256:', zip_sha)
