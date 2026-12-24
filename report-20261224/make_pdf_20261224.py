import cairo, gi
gi.require_version('Pango', '1.0'); gi.require_version('PangoCairo', '1.0')
from gi.repository import Pango as P, PangoCairo as PC
from pathlib import Path

d = Path(__file__).resolve().parent
s = cairo.PDFSurface(str(d / 'OmniHand3-JEPA-20261224.pdf'), 595, 842)
c = cairo.Context(s)
s.set_metadata(cairo.PDF_METADATA_TITLE, 'OmniHand 3 多物体泛化与候选生成 2026-12-24')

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
    t(420, 26, '2026.12.24', 9, muted, True, 130, True)
    rect(40, 49, 515, 1, line)
    t(40, 63, name, 10, teal, True)
    t(40, 85, title, 20, navy, True)
    t(40, 124, subtitle, 10.2, muted)
    rect(40, 792, 515, 1, line)
    t(40, 802, '多物体泛化与候选生成   /   2026-12-24', 8.4, muted)
    t(507, 802, f'{i:02} / 03', 9, teal, True)


def h(y, v):
    t(40, y, v, 13, navy, True)


def box(y, head, body, H=84):
    rect(40, y, 515, H, pale); rect(40, y, 3, H, teal)
    t(54, y + 8, head, 11.2, teal, True)
    t(54, y + 30, body, 10.1, ink, False, 485)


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
page(1, '01    今日结论', 'OmniHand 3 · 多物体泛化与候选生成',
     '2026-12-24 · 纯 MuJoCo 仿真（CPU）· 13 种物体')
rect(40, 148, 515, 110, navy)
t(56, 158, '瓶颈是「候选动作覆盖」，不是算力/模型大小。', 14, white, True)
t(56, 186, '上一轮用 10 个全局库动作：top-1 33%、穿透率 52%。给每种物体各搜一套候选后：'
           'top-1 升到 84–92%，穿透率降到 12%。模型没变大、没加数据、纯 CPU。', 10.2, 'E0F1F2', False, 482)
t(56, 220, '小 MLP「几何→动作」生成器在 13 个物体上泛化不动（0/3）；最近邻复用是强基线（87%）。', 9.6, 'CFE7E4', False, 482)
h(282, '关键数字')
table(312, [220, 155, 140], [
    ['指标', '全局 10 动作', 'per-object 4 候选'],
    ['训练物体 top-1', '15/42 = 35.7%', '35/42 = 83.3%'],
    ['未见物体 top-1', '12/36 = 33.3%', '33/36 = 91.7%'],
    ['单次动作穿透率', '52%', '12%'],
    ['单次动作通过率', '27%', '42%'],
], ht=34)
note(500, '未见物体：capsule 5/6、small_cube 6/6、flat_oval 6/6、medium_cylinder 6/6、new_cube 4/6、new_cylinder 6/6。per-object 随机基线 25%。')

# ---------- Page 2 ----------
page(2, '02    多物体泛化', '13 种物体的 Fast-JEPA 排序 + per-object 候选搜索',
     '训练 7 类（box/sphere/tall/rect/ellipsoid/wide_cyl/short_block），未见 6 类')
h(150, 'per-object 候选搜索（每种物体 K=4，纯 CPU 随机搜索 + 贪心覆盖）')
table(178, [170, 120, 110, 115], [
    ['物体', '候选覆盖(V=3)', '物体', '候选覆盖(V=3)'],
    ['box', '3/3', 'capsule', '3/3'],
    ['sphere', '3/3', 'small_cube', '3/3'],
    ['tall_cylinder', '3/3', 'flat_oval', '3/3'],
    ['rectangular_block', '3/3', 'medium_cylinder', '3/3'],
    ['ellipsoid', '2/3', 'new_cube', '3/3'],
    ['wide_cylinder', '3/3', 'new_cylinder', '3/3'],
    ['short_block', '3/3', '—', '—'],
], ht=30)
note(380, '搜索只在 ellipsoid 上有 1 个验证场景没找到通过动作；其余 12 种物体全覆盖。')
h(420, '这一步证明了什么')
t(40, 446, 'Fast-JEPA 作为「打分器」是可靠的：只要候选动作本身合理（覆盖了能通过的方案），'
      '它能把 top-1 从 33% 提到 84–92%。之前低是因为「很多场景根本不存在可用的候选动作」'
      '——即「巧妇难为无米之炊」。', 10.0, ink, False, 505)
h(520, '方法')
t(40, 546, '· collect_multi.py → multi.jsonl（780 条）· train_multi.py：全局 10 动作基线\n'
      '· search_multi.py → multi_library.npy（每物体 4 候选）\n'
      '· collect_multi2.py → multi2.jsonl（312 条）· train_multi2.py：per-object 重训', 9.6, ink, False, 505)

# ---------- Page 3 ----------
page(3, '03    几何生成器与结论', '「对没见过的新物体提候选」的第一次尝试（留一法）',
     '生成器 vs 最近邻 vs oracle，全新 seed × 3 场景')
h(150, '留一法结果（每次留一个物体当「新物体」）')
table(178, [170, 120, 115, 110], [
    ['方法', '场景覆盖', '说明'],
    ['几何→动作 MLP', '0/3 × 13', '完全失败（回归平均掉动作精度）'],
    ['最近邻复用', '≈87%', '11/13 物体 3/3；capsule 2/3；ellipsoid 0/3'],
    ['oracle（本物体候选）', '≈87%', '同上；ellipsoid/capsule 依然难'],
], ht=36)
h(340, '结论')
t(40, 366, '1. 极少数据（13 物体）训「几何→动作」小 MLP 泛化不动；需要点云级提议或大模型。\n'
      '2. 「最近邻复用」是零训练、纯 CPU 的强基线：和已知物体像的新物体，抄最像物体的抓法即可。\n'
      '3. ellipsoid/capsule 等滑、圆物体才是真难点（换 seed 就连 oracle 也掉到 0/3、2/3）。', 10.0, ink, False, 505)
h(470, '应对真实世界复杂物体')
t(40, 496, '视觉/点云 → ① 抓取提议器（分析式 AnyGrasp/GraspNet，或大 VLA π0/π1/GPT-Ada）'
      '→ ② Fast-JEPA 打分筛候选 → ③ 近场执行 + 安全层。', 10.0, ink, False, 505)
t(40, 536, '简单刚体用「最近邻库」即可落地；真正复杂/未知物体需要点云抓取提议或大 VLA —— '
      '这一步才真正需要 GPU 与真实数据。', 10.0, muted, False, 505)
note(620, '产出：omnihand-vla/ 下 multi*.py、search_multi.py、geom.py、geo_gen.py、test_geo_gen.py、'
         'multi_library.npy、multi*.jsonl、multi*_jepa.pt、geo_gen.pt 及日志。详见 ARCHIVE_NOTES_20261224.md。')

s.finish()
print('wrote', d / 'OmniHand3-JEPA-20261224.pdf')
