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

s=cairo.PDFSurface(str(d/'OmniHand3-Stable-Grasp.pdf'),595,842)
s.set_metadata(cairo.PDF_METADATA_TITLE,'OmniHand 3｜曲面抓取与单步预测')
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
rows=list(csv.DictReader(open('results.csv')))
def get(m,shape='all',seed=0,pose=1):
 return next(r for r in rows if r['mode']==m and r['shape']==shape and r['pose']==str(pose) and r['seed']==str(seed))
names=['fixed','mlp_memory','jepa_memory']
labels=['固定控制','MLP','JEPA']
shapes=['capsule38x72','capsule44x60','ellipsoid38x62x40','ellipsoid56x36x50']
cn=['胶囊 38×72','胶囊 44×60','椭球 38×62×40','椭球 56×36×50']
def rate(x):return f"{x['wins']}/{x['N']}   {int(x['wins'])/int(x['N']):.1%}"
page('稳定椭球后，抓姿改变了多少结果？','01   /   实验设计','先排除无接触滚动，再对比统一侧抓与按形状校准的侧抓。两套抓姿使用相同的稳定初态。')
section('无手对照  /  每个初态配对运行 1.25 秒','让两种椭球的最短轴竖直，并同步修改相机定位和模型使用的几何高度。物体保留自由关节。手停在远处，逐毫秒检查无接触。水平偏移达到 5 mm 的场景在前 740 ms 从 21/36 降至 0/36，至 1.25 秒从 32/36 降至 0/36。新姿态仍有至多 1.84 mm 漂移。')
section('校准  /  684 次独立于正式评测的仿真','每种形状先试 32 个候选，再围绕前六名扰动出 36 个姿态。按成功、腾空时间、接触及重叠筛出七个候选，在五个新场景中复选。调整腕部、接近方向和手指，冻结每种形状的一个姿态。')
table([['物体规格（mm）','姿态','偏航角','倾角','滚转角','局部偏移（mm）']]+[[u,*v] for u,v in zip(cn,[['P52','263.3°','77.6°','42.0°','−3.8 / −0.3 / 30.1'],['P46','205.7°','77.6°','16.8°','−4.1 / 0.8 / 14.0'],['P62','293.5°','91.4°','51.9°','−5.1 / −0.1 / 20.5'],['P41','196.6°','87.0°','33.6°','−4.9 / −4.3 / 24.3']])],[120,48,60,58,60,173])
table([['控制方式','统一侧抓 P0','按形状校准后']]+[[l,rate(get(m,pose=0)),rate(get(m))] for l,m in zip(labels,names)],[139,190,190])
note('两套位置 × 4 种规格 × 3 档质量（55、95、125 g）× 3 档摩擦系数（0.5、0.85、1.1）。固定组每场景一次，模型组各跑三个训练种子。形状已参与校准，结果只衡量这些规格上的跨场景表现。')
note('复核 480 个成功回合，腾空时均无外部支撑。校准后 404 次成功的拇指接触均覆盖至少 80% 腾空时间。统一侧抓组有 3 次依靠掌指对握完成。')
foot('原始形状名保留标称轴序。数据见 original.csv、parked.csv、calibration.jsonl、poses.json。')
page('单步预测与历史记忆的配对结果','02   /   正式评测','两种模型均预测未来 80 ms，最多读取前 9 帧。使用上轮冻结权重，三种子共用每个场景及抓姿。')
table([['校准后','固定控制','MLP + 记忆','JEPA + 记忆']]+[[name]+[rate(get(m,z)) for m in names] for name,z in zip(cn+['合计'],shapes+['all'])],[124,123,136,136],(5,))
section('MLP 在三个种子上都略高，优势仍有不确定性','种子 2701、2702、2703 各有 72 场，MLP 分别成功 60、60、58 场，JEPA 为 55、57、56 场。配对中 MLP 独赢 17 次，JEPA 独赢 7 次。按场景整组重采样一万次，JEPA 减 MLP 为 −4.63 个百分点，95% 区间为 −9.26 至 +0.46，覆盖零。')
table([['模型','重叠超限','持握失败','放置失败','滑移 mm','落点误差 mm','用时 s']]+[[l]+[r[k] for k in ('over','hold_fail','place_fail','slip_ok_mm','place_ok_mm','sim_ok_s')] for l,r in zip(labels,[get(m) for m in names])],[78,73,73,73,75,88,59])
note('前三项为失败次数，超限包括撞地。后三项为成功回合均值，用时按仿真时钟。MLP 与 JEPA 的决策耗时中位数分别为 0.481 和 0.485 ms，受并行负载影响。固定组无预测决策。')
section('优先改进细长胶囊与放置精度','38×72 mm 胶囊的 JEPA 仅成功 30/54。建议先检查接近和释放时的碰撞，再测试仅在滑移风险升高时启用模型修正。固定控制已经达到 80.6%，尚无证据证明加入 JEPA 能稳定提高成功率。')
note('本地状态空间 JEPA 读取仿真位姿、几何和关节等信息。没有验证官方视觉 Fast-JEPA、未见物体或真机性能。历史记忆两组都有，本轮无法单独估计记忆增益。')
foot('数据见 results.csv、paired.csv、closed_new.jsonl 和 audit.csv。接触点回放见 new.webm。')
s.finish()
