import cairo, gi
gi.require_version('Pango', '1.0'); gi.require_version('PangoCairo', '1.0')
from gi.repository import Pango as P, PangoCairo as PC
from pathlib import Path

d = Path(__file__).resolve().parent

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
pages=[
('历史数据勘误','12 月 23–25 日｜本页优先于旧报告原文',[
('双筷完整复测   /   210 次','V10 与 V11 各按原动作和原场景重跑 7 组 × 15 次。允许筷间传力，同时检查筷间重叠。第 7 场 V11 前端抓取的最大重叠从 0.343 变为 8.951 mm，超过 0.5 mm 限值。该数值是仿真接触深度。'),
[['前端方案','严格通过','搬运并放置','重叠超限'],['V10 复测','2 / 15','3 / 15','6 / 15'],['V11 原记录','3 / 15','5 / 15','7 / 15'],['V11 复测','2 / 15','4 / 15','8 / 15']],
('候选动作与摩擦','12 月 24–25 日旧搜索把 3 mm 扰动写成 3 m。128 个候选中 39 个至少一轴超过 0.1 m。已将搜索标准差改为 0.003 m。V12 对旧库做近似修复，旧成绩仅供追溯。'),
('接触参数核验','12 月 25 日共 768 条训练记录。有接触读数的 505 条中，329 条摩擦系数与设定不同，另有 263 条无读数。已调整目标几何体的接触优先级。'),
('覆盖率与测试独立性','81/96 指每次重置后前两候选至少一个成功。没有验证连续重抓。库外 19/24 来自 8 种插值尺寸，胶囊 cap_m 为 1/3。自搜 20/24 复用了测试场景，不能作为独立对照。后续自搜已分离种子。')]),
('V12   多物体抓放','独立测试 72 场｜几何最近邻的首选成功次数高于 JEPA',[
('实验设计','32 个库内物体按 25 个拟合、7 个验证划分。每物体交叉测试 3 档质量和 3 档摩擦，每场 4 个动作。用 900 条轨迹训练三个小型 FastWorldModel，以 252 条验证轨迹选中第 6 轮。'),
[['排序方式','首选成功','重叠超限','前两项覆盖'],['几何最近邻','49 / 72','14','50 / 72'],['V12 JEPA','44 / 72','16','52 / 72'],['库内重新排序','50 / 72','10','55 / 72']],
('为什么首选下降','在 8 种库外尺寸的 288 条测试轨迹中，改变排序挽回 1 场，新增失败 6 场。直径 67 mm 圆柱由 9/9 降至 4/9。四候选合计只能覆盖 55 场，其中椭球 0/9。'),
('另取 72 个位置确认','重新排序并跳过零成功近邻后，首选通过从 45 增至 48，重叠超限从 14 增至 17。收益与风险同时增加，暂时保留最近邻作为基线。'),
('适用范围','输入包含已知尺寸和类别、模拟 RGB 定位、动作参数。低层控制仍使用仿真反馈。本次使用简化的 FastWorldModel，未复现完整视觉 Fast-JEPA。详见 jepa-v12/README.md 和 paired.csv。')]),
('V13   椭球与胶囊','36 场配对测试｜固定首选 25 次成功，微调模型 24 次',[
('搜索与微调','改变腕部偏航、侧倾、滚转、接近偏移和各指屈曲。搜索 288 次，筛选 144 次，拟合 144 次，验证 72 次，测试 288 次，共 936 次。由 V12 微调 40 轮，验证选中第 10 轮。'),
[['首选策略','椭球 / 18','胶囊 / 18','合计 / 36','超限'],['V12 旧动作','0','1','1','19'],['V12 新动作','2','16','18','16'],['固定第一名','10','15','25','5'],['V13 新动作','9','15','24','9']],
('主要收益来自动作库','同一 V12 排序器换用新动作，成功数从 1 增至 18。V13 在新动作上提高到 24，但相比固定第一名少成功 1 场，多 4 场重叠超限。四候选重置后的覆盖为 32/36。'),
('测试边界','每种形状覆盖 55、95、125 g 与摩擦系数 0.5、0.85、1.1 的九种组合，每组两个新位置。两种几何均参与专项训练。结果限于 MuJoCo 新位置测试，不能推断未知物体或真机表现。'),
('下一步','保留固定首选作对照，优先减少椭球穿透。用未参与训练的长宽比和新位置复测，再判断是否采用模型排序。逐场记录见 jepa-v13/paired.csv。')])]
md=[]
for i,(title,sub,items) in enumerate(pages):
    if i==0:
        s=cairo.PDFSurface(str(d/'OmniHand3-JEPA-20261226.pdf'),595,842)
        c=cairo.Context(s)
    rect(0,0,595,133,navy)
    t(38,19,'OMNIHAND 3     /     MUJOCO                                      2026.12.26',11,white,True)
    t(38,43,title,25,white,True);t(38,91,sub,12,white)
    md += ['# '+title,sub]
    y=155
    for item in items:
        if isinstance(item,tuple):
            h,v=item
            t(38,y,h,14,teal,True);t(38,y+29,v,11.5,ink,False,519)
            md += ['## '+h,v];y+=121
        else:
            rows=[]
            for j,row in enumerate(item):
                rect(38,y,519,30,navy if not j else pale if j%2 else 'F3F6F8')
                for k,x in enumerate(row):
                    width=382/(len(row)-1)
                    t(46+(137+(k-1)*width if k else 0),y+5,x,10.5,white if not j else ink,not k or not j,130 if not k else width-6)
                rows.append('| '+' | '.join(row)+' |')
                if not j:rows.append('|'+'---|'*len(row))
                y+=30
            md.append('\n'.join(rows));y+=18
    rect(38,797,519,1,line);t(38,806,'SIT    /    OmniHand 3     •     Simulation research                                      %02d    /    03'%(i+1),10,muted)
    c.show_page()
s.finish()
(d/'ARCHIVE_NOTES_20261226.md').write_text('\n\n'.join(md)+'\n')
