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
    return l.get_pixel_size()[1]

s=cairo.PDFSurface(str(d/'OmniHand3-Precontact.pdf'),595,842)
s.set_metadata(cairo.PDF_METADATA_TITLE,'OmniHand 3｜接触前运动预测实验')
c=cairo.Context(s)
n=0
def page(title,tag,question):
    global n,y
    if n:c.show_page()
    n+=1
    rect(0,0,595,8,teal);t(38,23,'SIT     /     OMNIHAND 3      +      MUJOCO',10,teal,True)
    t(369,23,'2026.12.27     /     '+tag,10,muted,True,202)
    t(38,49,title,23,navy,True,525)
    t(38,95,question,11.6,muted,False,520)
    y=140
def section(h,v):
    global y
    y+=t(38,y,h,14.3,teal,True,519)+7
    y+=t(38,y,v,11.6,ink,False,519)+20
def note(v):
    global y
    y+=t(38,y,v,10.2,muted,False,519)+17
def table(rows,widths,high=()):
    global y
    assert sum(widths)==519
    for j,row in enumerate(rows):
        rect(38,y,519,29,navy if not j else pale if j in high else 'F1F5F7' if j%2 else 'FAFBFC')
        x=38
        for k,(v,w) in enumerate(zip(row,widths)):
            h=t(x+6,y+5,v,10.2,white if not j else teal if j in high else ink,not j or j in high,w-10)
            assert h<=24,(v,h)
            x+=w
        y+=29
    y+=16
def bars(rows,maxval=72):
    global y
    for name,v,col,show in rows:
        t(38,y,name,11,ink,True,140)
        rect(186,y+5,266,9,'E4ECF0');rect(186,y+5,266*v/maxval,9,col)
        t(463,y,show,11,col,True,102)
        y+=28
    y+=10
def foot(ref):
    print(n,y)
    assert y<=775,(n,y)
    rect(38,781,519,1,line)
    t(38,791,ref,8.6,muted,False,480)
    t(519,790,'%02d / 02'%n,9,teal,True,55)
import csv
def load(name):
    with open(d/name) as f:return list(csv.DictReader(f))
def overall(name):
    return {(r['split'],r['mode']):r for r in load(name) if r['shape']==r['seed']=='all'}
res=overall('results.csv');late=overall('../motion_jepa/results.csv')
page('接触前预测与腕指调整','01    对照结果','研究问题    提前预测物体位移并调整手腕和手指，能否让灵巧手更可靠地抓稳和放下物体？')
section('新尺寸组的预测更准，抓放没有同步改善','JEPA 在固定轨迹上的 80 毫秒水平位移误差比 MLP 低约 5%。加入闭合调速后，JEPA 成功 101 次，MLP 成功 107 次。两者在同一场景与种子下有 6 次仅 JEPA 成功，12 次仅 MLP 成功。')
rows=[['控制方式','原尺寸成功','新尺寸成功','新尺寸超限','新尺寸撞地超限']]
for name,m,r in [('固定节奏','fixed',res),('MLP 仅闭合调速','mlp',late),('JEPA 仅闭合调速','jepa',late),('MLP 提前调姿','mlp',res),('JEPA 提前调姿','jepa',res),('MLP 调姿＋调速','mlp_full',res),('JEPA 调姿＋调速','jepa_full',res)]:
    a,b=r['old',m],r['new',m]
    rows.append([name,a['wins'],b['wins'],b['over'],b['floor_hits']])
table(rows,[145,85,85,90,114],[6,7])
note('两套合计调姿＋调速均为 231/432。原尺寸胶囊 JEPA 为 5/27，MLP 为 2/27。每格分母为 216。两套尺寸均为已使用的开发场景，每套 72 个场景跨三个种子重复。仅闭合调速两行为上一轮配对数据。超限包含物体与地面或台面的几何重叠。')
section('三个训练种子的结果并不一致','新尺寸调姿＋调速组每个种子各 72 次。按 2701、2702、2703 顺序，MLP 成功 36、35、36 次，JEPA 成功 33、36、32 次。按 8 种几何规格重采样，JEPA 相对 MLP 的差值为 −2.78 个百分点，探索性 95% 区间为 −8.33 至 +1.39。')
section('实验范围','本轮 2160 次闭环执行。统一抓姿、腕部基础计划和物理成功判据。使用状态空间 JEPA，几何间隙与物体位姿来自仿真。没有在真实 X2 Ultra 上执行。')
foot('数据    results.csv   /   paired.csv   /   motion_jepa/results.csv')
page('椭球和胶囊在哪里失稳','02    失败分析','接近阶段开始预测，随后每 80 毫秒评估 15 组腕指修正。完整控制组还在闭合期间每 40 毫秒调速。')
section('预测检验只使用首次有效接触前起算的窗口','在固定节奏的相同轨迹上计算未来 80 毫秒水平位移的平均欧氏误差。窗口内可能发生首次接触。新尺寸共 1973 个有效窗口，实际移动超过 0.5 毫米的有 277 个。')
table([['预测方法','全部窗口 / mm','移动窗口 / mm','曲面移动窗口 / mm'],['静止假设','0.856','5.968','6.153'],['恒速度外推','0.635','4.419','4.509'],['MLP','0.454','2.166','2.143'],['JEPA','0.432','1.990','1.971']],[125,112,121,161],[4])
section('接触前确实执行了调整','新尺寸 JEPA 完整组 216 次中，185 次在首次接触前给出非零腕部修正，142 次给出非零指姿修正。两组可重叠。到达闭合的 213 次中，35 次在闭合开始时水平偏移至少 5 毫米，固定组为 31 次。')
table([['新尺寸规格 / mm','MLP 成功','JEPA 成功','MLP 撞地超限','JEPA 撞地超限'],['椭球 56×36×50','0','0','22','24'],['椭球 38×62×40','0','0','17','21'],['胶囊 38×72','0','0','21','27'],['胶囊 44×60','16','15','6','7']],[143,77,83,105,111],[4])
note('每格分母为 27。曲面物体采用调姿＋调速。最严重的长胶囊问题仍是物体撞地。')
section('建议先验证动作评价能否选对方向','位移预测误差较低，并不能保证模型能正确比较多个干预动作。下一步在相同的接触前状态分支执行不同腕部和指姿动作，核对预测排序与实际掉落、对握及抓放结果是否一致。')
foot('数据    prediction.csv   /   results.csv   /   closed_new.jsonl')
s.finish()
