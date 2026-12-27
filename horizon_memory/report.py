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

s=cairo.PDFSurface(str(d/'OmniHand3-Horizon-Memory.pdf'),595,842)
s.set_metadata(cairo.PDF_METADATA_TITLE,'OmniHand 3｜多时间尺度与历史记忆实验')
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
    t(519,790,'%02d / 03'%n,9,teal,True,55)
import csv
def rows(name):
    with open(d/(name+'.csv')) as f:return list(csv.DictReader(f))
data={(r['split'],r['shape'],r['mode']):r for r in rows('results') if r['seed']=='all'}
def count(sp,m,shape='all'):return data[sp,shape,m]['wins']
page('多时间尺度与记忆能改善抓放吗？','01    主实验','OmniHand 3 在 MuJoCo 中采用相同的基础抓姿和腕部计划，对照两类模型、四种预测配置及固定控制。')
section('单步 JEPA 仍是新尺寸组中表现最好的配置之一','新尺寸组中，单步 JEPA 及加记忆版本均成功 107/216 次。加入多时间尺度和记忆后，JEPA 降至 85 次，MLP 降至 89 次。两者的差距小于改变评分方法带来的差异。')
grid=[['预测设置','原尺寸 MLP','原尺寸 JEPA','新尺寸 MLP','新尺寸 JEPA']]
for k,label in [('single','80 ms'),('memory','80 ms ＋记忆'),('multi','四个时间尺度'),('both','四个尺度＋记忆')]:
    grid.append([label]+[count(sp,m+'_'+k) for sp in ['old','new'] for m in ['mlp','jepa']])
table(grid,[127,98,98,98,98],[1,4])
note('每格分母均为 216。固定组原尺寸 125 次、新尺寸 103 次。原尺寸与新尺寸各有 72 个场景，每个场景跨 3 个种子重复。主对照共 3888 次执行，沿用既有开发集。')
section('同一模型只用近期预测评分，结果有所回升','冻结四尺度模型，选动作时只使用 80 毫秒预测，其他条件不变。下表是新尺寸组的配对复测。')
grid=[['模型','四尺度评分','仅 80 ms','挽回 / 新增失败','净增百分点']]
for r in rows('near_scores'):
    if r['group']=='all':
        grid.append([r['mode'],r['full_wins'],r['near_wins'],r['gained']+' / '+r['lost'],r['delta_pp']])
table(grid,[121,95,84,119,100],[1,3])
note('both 表示四尺度加记忆，multi 表示四尺度。JEPA 加记忆组回升 8.33 个百分点，但按 8 种规格重采样的探索性 95% 区间为 −4.63 至 20.83。仍需在独立规格上验证。')
foot('主结果见 results.csv、paired.csv、effects.csv 和 near_scores.csv。')
page('椭球未接触就移动，原因是什么？','02    物理核查','每 1 毫秒记录手与物体的接触力，并在相同初始条件下将手停在远处。接近阶段持续 740 毫秒。')
section('第 14 场椭球在手首次施力前已偏移 9.2 mm','种子 2701，MLP 四尺度加记忆。387 ms 时水平偏移达到 1 mm，575 ms 时才记录到手的首次作用力。图中两条曲线在首次接触之前几乎完全重合。')
a=rows('touch/13_2701_mlp_both')
W=482;X=65;Y=y+16;H=128
last=700
mx=max(float(r[k]) for r in a[:last] for k in ['xy_mm','parked_xy_mm'])*1.08
for f in (0,.5,1):
    rect(X,Y+H*f,W,.65,line);t(32,Y+H*f-6,'%.1f'%((1-f)*mx),8,muted,False,34)
for k,col in [('parked_xy_mm',red),('xy_mm',teal)]:
    color(col);c.set_line_width(1.8);c.set_dash([4,2] if k=='xy_mm' else [])
    for i,r in enumerate(a[:last]):
        x=X+W*(i+1)/last;v=Y+H*(1-float(r[k])/mx)
        if i:c.line_to(x,v)
        else:c.move_to(x,v)
    c.stroke();c.set_dash([])
for ms in [0,200,400,575,700]:
    x=X+W*ms/last;t(x-12,Y+H+3,str(ms),9,muted,False,35)
    if ms==575:rect(x,Y,1,H,navy);t(x-83,Y,'首次手部接触',9,navy,True,83)
t(66,Y-19,'水平偏移（mm）',9,muted)
t(185,Y-19,'实线    移开手',9,red,True);t(296,Y-19,'虚线    正常抓取',9,teal,True);t(470,Y-19,'时间（ms）',9,muted)
y=Y+H+32
section('改变朝向后，无手漂移显著减少','下面统计移开手后，前 740 毫秒水平位移达到 5 mm 的场景。每个规格使用 9 种质量和摩擦组合。')
table([['物体规格（mm）','原朝向','最短轴竖直','原朝向最大位移'],['椭球 56×36×50','8 / 9','0 / 9','55.19 mm'],['椭球 38×62×40','4 / 9','0 / 9','14.69 mm'],['两种新尺寸胶囊','0 / 18','未改变','0.00 mm']],[176,96,112,135],[1,2])
section('胶囊的画面可能漏掉了短暂接触','第 27 场 JEPA 四尺度加记忆的首次接触发生在 1233 ms，首次连续达标仅 3 ms。相邻画面之间可能已完成碰撞。诊断视频在首次接触附近逐毫秒显示力和物体位移。')
foot('逐毫秒记录见 touch/、contact_check.csv、contact_audit.webm。无手试验见 stability.csv。')
page('如何区分预测、评分与物理限制','03    分支复测','种子为 2701、2702、2703。状态空间 JEPA 在位移回归之外预测未来隐表征。使用仿真位姿和几何间隙。')
section('不同物体的效果差异很大','原尺寸胶囊上，多尺度 JEPA 成功 15/27，MLP 为 8/27，固定控制为 2/27。新尺寸两种椭球均无成功。长胶囊仅多尺度 MLP 成功 1 次，其余曲面成功来自短胶囊。')
grid=[['方法','曲面主对照 /108','位置复测 /108','稳定朝向椭球 /54']]
for mode in ['fixed','mlp_single','jepa_single','mlp_multi','jepa_multi','mlp_both','jepa_both']:
    grid.append([mode,count('new',mode,'curved'),count('repeat',mode),count('stable',mode)])
table(grid,[131,128,120,140],[1,5,7])
note('位置复测使用另抽取的起点、目标位置及预定抓姿。稳定朝向组只旋转椭球并校正初始高度，保留原始抓法与几何先验。新姿态的控制参数未重新优化。')
section('动作分支能解决多少失败？','在位置复测的 36 个状态，分别执行 15 种单次修正，共 540 条轨迹。29 个状态全部失败，2 个全部成功，只有 5 个状态同时存在成功和失败。保持原动作已覆盖 7 个可成功状态。单次修正覆盖不足，排序评价也受混合样本过少的限制。')
section('建议下一轮优先做两件事','先在独立场景验证初始姿态稳定性，按新姿态调整接近方向和支撑面。再固定模型，比较近期预测选动作与远期预测只用于风险提示的效果。保留原始失败结果和严格物理判据。')
note('本轮没有复现 SwiftWAM-Hist 的全回合记忆。显式记忆最多读取前 9 帧，即 720 ms。结果限于仿真，不能推断实机性能。')
foot('位置与朝向复测见 closed_repeat.jsonl、closed_stable.jsonl。分支见 sites.csv、branch_scores.csv。')
s.finish()
