"""2026-12-25 实验归档：多物体库 + 最近邻抓法模块 + NN→Fast-JEPA。"""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path('/home/user/桌面/jepa+omnihand3')
out = Path('/home/user/mujoco/archives/2026-12-25')
out.mkdir(parents=True, exist_ok=True)
name = out / 'OmniHand3-JEPA-20261225.zip'

SKIP_PARTS = {'env', '.venv', '.git', '__pycache__', 'Log', 'agilink_omnihand_sdk-main'}
SKIP_SUFFIX = {'.zip', '.pyc', '.webm', '.mp4'}

README = '''OmniHand 3 多物体库·最近邻抓法·NN→Fast-JEPA 归档   2026-12-25
============================================================
先读 report-20261225/OmniHand3-JEPA-20261225.pdf（3 页日报）与 ARCHIVE_NOTES_20261225.md。

今日结论
- 扩物体库：原 13 种 + 新 19 种 = 32 种（新圆柱 36-70mm、方块/薄板/高块、球、椭球、胶囊）。
- 最近邻抓法模块（nn_grasp.py，9 维几何特征）：留一法覆盖 81/96 = 84.4%，
  与 oracle（该物体自己搜的 4 个候选）完全持平；纯 CPU、无需训练。
  单取 1 个候选 = 65/96 = 67.7%。
- NN -> Fast-JEPA 打分（几何条件化 Fast-JEPA，768 条数据）：JEPA 单次选 1 个 = 64/96 = 66.7%，
  没有超过 NN 覆盖数排序；但「JEPA 排序 + 试前 2 个」= 81/96 = 84.4%（达到上限）。
- 难点：椭球（ellipsoid/oval_a/oval_b = 0/3）、胶囊（1-2/3）、rect_tall（0/3）。
- 库外新物体验证（8 种插值尺寸：cyl43/55/67、cube18/24、sphere24、oval_c、cap_m）：
  NN = 19/24 = 79.2%，oracle（自搜）= 20/24 = 83.3%，只差 1 个场景（oval_c→oval_a）。

目录
- omnihand-vla/  lib_objects.py、search_lib.py、lib_library.npy、lib_cov.npy、lib_meta.json、
                 nn_grasp.py、test_nn.py、watch_nn.py、
                 collect_nnjepa.py、nnjepa_train.jsonl、train_nnjepa.py、nnjepa.pt、
                 test_nnjepa_order.py、watch_nnjepa.py 及日志
- jepa-v11/wrist.py  摩擦断言放宽
- report-20261225/  日报 PDF、ARCHIVE_NOTES_20261225.md、生成脚本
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
    walk(root / 'report-20261225', 'report-20261225')

    (out / 'MANIFEST.sha256').write_text(
        '\n'.join(f'{h}  {n}' for n, h in sorted(manifest.items())) + '\n')

zip_sha = sha256(name.read_bytes()).hexdigest()
Path(str(name) + '.sha256').write_text(f'{zip_sha}  {name.name}\n')
print('zip:', name, f'{name.stat().st_size/1e6:.1f} MB', 'files:', len(manifest), 'sha256:', zip_sha)
