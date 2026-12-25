import cairo, gi
gi.require_version('Pango', '1.0'); gi.require_version('PangoCairo', '1.0')
from gi.repository import Pango as P, PangoCairo as PC
from pathlib import Path

d = Path(__file__).resolve().parent
s = cairo.PDFSurface(str(d / 'OmniHand3-JEPA-20261225.pdf'), 595, 842)
c = cairo.Context(s)
s.set_metadata(cairo.PDF_METADATA_TITLE, 'OmniHand 3 多物体库·最近邻抓法·NN→JEPA 2026-12-25')

navy='112E46'; ink='1A354A'; teal='00766E'; muted='4B6477'; red='B34A2A'
pale='E8F6F3'; line='DBE6EB'; white='FFFFFF'


def color(h):
    c.set_source_rgb(*[int(h[i:i+2], 16) / 255 for i in (0, 2, 4)])


def rect(x, y, w, h, col):
    color(col); c.rectangle(x, y, w, h); c.fill()


def t(x, y, v, sz=10.5, col=ink, b=False, w=510, center=False):
    l = PC.create_layout(c)
    desc = P.FontDescription('Noto Sans CJK SC')
    desc.set_absolute_size(sz * 1024)
    if b:
        desc.set_weight(P.Weight.BOLD)
    l.set_font_description(desc)
    l.set_width(int(w * 1024))
    l.set_wrap(P.WrapMode.WORD_CHAR)
    l.set_spacing(3 * 1024)
    if center:
        l.set_alignment(P.Alignment.CENTER)
    l.set_text(str(v), -1)
    color(col); c.move_to(x, y); PC.show_layout(c, l)
    return l.get_pixel_size()[1]


def page(i, name, title, subtitle):
    if i > 1:
        c.show_page()
    rect(0, 0, 595, 6, teal)
    t(40, 26, 'OMNIHAND 3   /   FAST-JEPA   /   MUJOCO', 9, teal, True)
    t(420, 26, '2026.12.25', 9, muted, True, 130, True)
    rect(40, 49, 515, 1, line)
    t(40, 63, name, 10, teal, True)
    t(40, 85, title, 20, navy, True)
    t(40, 124, subtitle, 10.2, muted)
    rect(40, 792, 515, 1, line)
    t(40, 802, '多物体库 · 最近邻抓法 · NN→Fast-JEPA   /   2026-12-25', 8.4, muted)
    t(507, 802, f'{i:02} / 04', 9, teal, True)


def h(y, v):
    t(40, y, v, 13, navy, True)


def measure(v, sz, w):
    l = PC.create_layout(c)
    desc = P.FontDescription('Noto Sans CJK SC')
    desc.set_absolute_size(sz * 1024)
    l.set_font_description(desc)
    l.set_width(int(w * 1024))
    l.set_wrap(P.WrapMode.WORD_CHAR)
    l.set_spacing(3 * 1024)
    l.set_text(str(v), -1)
    return l.get_pixel_size()[1]


def table(y, widths, rows, ht=34, sz=9.3):
    for j, row in enumerate(rows):
        x = 40
        rect(x, y, sum(widths), ht, navy if not j else ('F1F5F7' if j % 2 else white))
        for i, (v, w) in enumerate(zip(row, widths)):
            hh = measure(v, sz, w - 6)
            ty = y + max((ht - hh) / 2, 2)
            t(x + 3, ty, v, sz,
              white if not j else (teal if i == 0 else ink), not i or not j, w - 6, True)
            x += w
        y += ht
    rect(40, y, sum(widths), .7, line)
    return y


def note(y, text):
    t(40, y, text, 8.8, muted)


# ---------- Page 1 ----------
page(1, '01    今日结论', 'OmniHand 3 · 多物体库 + 最近邻抓法',
     '2026-12-25 · 纯 MuJoCo 仿真（CPU）· 32 种物体 + 8 种库外验证')
rect(40, 148, 515, 112, navy)
t(56, 158, '几何最近邻复用候选 = 自己搜的候选（84.4%），纯 CPU、无需训练。', 13.5, white, True, 482)
t(56, 186, '32 种物体库（原 13 + 新 19）。留一法：几何最近邻的 4 个候选覆盖 81/96 = 84.4%，'
           '与「该物体自己搜的 4 个候选」完全持平；单取 1 个候选只有 67%。', 10.0, 'E0F1F2', False, 482)
t(56, 222, 'NN→Fast-JEPA：JEPA 单次选 1 个只有 66.7%（≈NN 排序）；但「JEPA 排序 + 试前 2 个」= 84.4% 上限。', 9.6, 'CFE7E4', False, 482)
h(282, '关键数字（96 个全新场景）')
table(312, [230, 150, 135], [
    ['策略', '成功', '说明'],
    ['NN 最近邻 4 候选', '81/96 = 84.4%', '= oracle，持平'],
    ['NN 单个最佳候选', '65/96 = 67.7%', '只取 1 个'],
    ['JEPA 单次选 1 个', '64/96 = 66.7%', '未超过 NN 排序'],
    ['JEPA 排序试前 2 个', '81/96 = 84.4%', '达到上限'],
], ht=34)
note(500, 'oracle（该物体自己搜的 4 个）= 81/96 = 84.4%；试全部 4 个 = 84.4%。最近邻库 = 无需训练、纯 CPU 的可落地版本。')

# ---------- Page 2 ----------
page(2, '02    多物体库 + 最近邻抓法模块', '32 种物体 · 9 维几何特征 · 按几何相似度选抓法',
     '原 13 种 + 新 19 种（圆柱 36–70mm、方块/薄板/高块、球、椭球、胶囊）')
h(150, '扩展物体库（lib_objects.py）')
t(40, 176, '· 原 13 种：box/sphere/tall_cyl/rect_block/ellipsoid/wide_cyl/short_block/capsule/\n'
      '  small_cube/flat_oval/medium_cyl/new_cube/new_cyl\n'
      '· 新 19 种：cyl36…cyl70（7）、cube16/cube26/rect_thin/rect_tall/box_flat（5）、\n'
      '  sphere18/22/30（3）、oval_a/oval_b（2）、cap_s/cap_l（2）', 9.8, ink, False, 505)
h(292, '最近邻抓法模块（nn_grasp.py，正式模块）')
t(40, 318, '几何特征 9 维 = 种类 one-hot(5) + 尺寸(3) + 高度(1)\n'
      'GraspLibrary.nearest(feat, k, exclude) → 几何最近邻；\n'
      'GraspLibrary.propose(feat, k, exclude) → 候选动作（按邻居候选的覆盖数排序）', 9.8, ink, False, 505)
h(422, '留一法评估（test_nn.py，全新 seed 82000+obj，3 场景/物体）')
table(450, [200, 150, 165], [
    ['方法', '覆盖', '说明'],
    ['最近邻 4 个候选（nn4）', '81/96 = 84.4%', '与 oracle 持平'],
    ['前 2 个最近邻（k2）', '81/96 = 84.4%', '无额外提升'],
    ['oracle（自搜）', '81/96 = 84.4%', '上限'],
], ht=32)
note(610, '例：cyl70→cyl64、sphere22→sphere、cap_s→capsule、box→new_cube、rect_tall→box。')

# ---------- Page 3 ----------
page(3, '03    NN → Fast-JEPA 打分', 'NN 出候选 → JEPA 打分 → 选 1 个 / 排序后依次尝试',
     '768 条训练数据（32 物体 × 6 场景 × 4 候选）· 几何条件化 Fast-JEPA')
h(150, '训练与评估')
t(40, 176, '· collect_nnjepa.py → nnjepa_train.jsonl（768 条，seed 84000+obj）\n'
      '· train_nnjepa.py → nnjepa.pt：输入 = 几何特征(9) + 场景(6)，动作 one-hot(4)+步序(3)\n'
      '· 评估（96 个全新场景，留一法）：', 9.8, ink, False, 505)
h(276, '结果')
table(304, [230, 150, 135], [
    ['策略', '成功', '说明'],
    ['JEPA 单次选 1 个', '64/96 = 66.7%', '≈NN top1（65/96）'],
    ['NN 按覆盖数取第 1 个', '65/96 = 67.7%', '—'],
    ['JEPA 排序试前 2 个', '81/96 = 84.4%', '达到上限'],
    ['试全部 4 个', '81/96 = 84.4%', '上限'],
], ht=34)
h(470, '结论')
t(40, 496, '1. 最近邻模块可用：几何相似度选抓法，覆盖与 oracle 持平（84.4%），无需训练、纯 CPU。\n'
      '2. JEPA 单次打分没有超过 NN 覆盖数排序；768 条数据下它学的是"哪个候选通常好"的先验\n'
      '   （几乎总选 #0），没学会按场景挑。\n'
      '3. 但「JEPA 排序 + 试前 2 个」即可达到 84.4% 上限（与试全部 4 个相同）。', 10.0, ink, False, 505)
h(640, '难点与下一步')
t(40, 666, '· 椭球（ellipsoid/oval_a/oval_b = 0/3）、胶囊（1–2/3）、rect_tall（0/3）仍难；\n'
      '  库本身没覆盖好的抓法，NN 也无能为力 → 补搜候选 / 加入抓取点变化。\n'
      '· JEPA 要真的按场景挑，需要更多数据/更丰富的观测；或只把 JEPA 用于排序 + 保留 top-2 尝试。', 9.8, muted, False, 505)
note(760, '产出：lib_objects.py、search_lib.py、lib_library.npy、lib_cov.npy、lib_meta.json、nn_grasp.py、'
         'test_nn.py、watch_nn.py、collect_nnjepa.py、train_nnjepa.py、nnjepa.pt、test_nnjepa_order.py、watch_nnjepa.py。')

# ---------- Page 4 ----------
page(4, '04    库外新物体验证', '真正没见过的几何：插值尺寸 × 8 种',
     'cyl43/55/67、cube18/24、sphere24、oval_c、cap_m · 不在 32 物体库内 · 全新 seed × 3 场景')
h(150, '结果')
table(178, [85, 85, 60, 60, 120, 105], [
    ['对象', 'NN 最近邻', 'nn_top1', 'nn4', 'JEPA(1/2/all)', 'oracle'],
    ['cyl43', 'cyl46', '3', '3', '3/3/3', '3/3'],
    ['cyl55', 'cyl58', '3', '3', '3/3/3', '3/3'],
    ['cyl67', 'cyl64', '3', '3', '3/3/3', '3/3'],
    ['cube18', 'cube16', '3', '3', '3/3/3', '3/3'],
    ['cube24', 'box', '3', '3', '3/3/3', '3/3'],
    ['sphere24', 'sphere', '3', '3', '3/3/3', '3/3'],
    ['oval_c', 'oval_a', '0', '0', '0/0/0', '1/1'],
    ['cap_m', 'capsule', '1', '1', '1/1/1', '1/1'],
    ['合计', '—', '19/24', '19/24', '19/24', '20/24'],
], ht=28, sz=8.8)
h(480, '结论')
t(40, 506, '1. 对库外插值尺寸：NN 几何最近邻复用候选 = 19/24 = 79.2%，只比 oracle（自搜）20/24 = 83.3% 少 1 个场景。\n'
      '2. 唯一差距：oval_c 的最近邻是 oval_a（库内坏邻居，覆盖 0）→ NN 0/3 vs oracle 1/3。\n'
      '3. 圆柱/立方体/球类插值尺寸全部 3/3；胶囊 cap_m 1/1。\n'
      '4. JEPA 排序对库外物体没有额外提升（top1 = top2 = all = 19/24，候选 1 次即过）。', 10.0, ink, False, 505)
note(640, '说明：这 8 种插值尺寸不在 32 物体库内，NN 通过几何相似度从库里选邻居——测试的是「真正没见过的新几何」。')
note(700, '产出：novel_objects.py、eval_novel.py、eval_novel.log。')

s.finish()
print('wrote', d / 'OmniHand3-JEPA-20261225.pdf')
