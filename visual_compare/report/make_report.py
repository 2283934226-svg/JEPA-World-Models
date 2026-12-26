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
('视觉 Fast-JEPA 抓放对照','研究发现   /   72 个配对场景，8 种方法，576 次 MuJoCo 测试',[
('主要结论','本轮未观察到视觉 Fast-JEPA 的泛化优势。近邻、PPO 与 MLP 均成功 48 次，近邻重叠超限最少。视觉 Fast-JEPA 成功 17 次，均在近邻也成功的场景中。建议保留近邻作为基线。'),
[['方法','成功次数','超限次数','决策中位数'],['几何最近邻','48 / 72','14','0.405 ms'],['PPO','48 / 72','16','0.278 ms'],['MLP 搜索','48 / 72','18','1.089 ms'],['视觉 Fast-JEPA','17 / 72','39','18.847 ms']],
('选择集中，初始抓法影响后续表现','视觉 Fast-JEPA 有 67 场选择固定的第 0 号动作，31 场在首次重规划前已穿透超限。PPO 和 MLP 每场都选第 1 号动作，该编号的实际手型随近邻变化。候选顺序可能影响表现。'),
('搜索和重规划的净收益','关闭 CEM 后成功 25 次。开启后新增成功 1 次，损失 9 次。与仅作一次规划相比，闭环重规划挽回 1 次，新增失败 3 次。当前模型与预算下，两项改变均未提高成功率。'),
('结论边界','仅一个训练种子，测试对象为已知类别中的库外尺寸，形状已在旧实验中出现。共用历史动作库、接触反馈和已知几何信息。各方法监督、分辨率与计算开销不同，不能据此判断完整原版或实机效果。')]),
('哪些失败可以靠排序解决？','独立复核   /   72 场 × 4 种动作，关闭腕部附加调节',[
('先看候选库，再看模型选择','四个动作分别重置运行，共 288 次。54 场至少有一个成功动作，18 场全部失败。仅选四个动作时，JEPA 通过 17 场，有 37 场存在可行解却选错。MLP 通过 47 场，错过 7 场。'),
[['测试尺寸','有成功候选','MLP 选中','JEPA 选中'],['球体 sphere24','9 / 9','9 / 9','0 / 9'],['椭球 oval_c','0 / 9','0 / 9','0 / 9'],['胶囊 cap_m','3 / 9','0 / 9','0 / 9'],['圆柱 cyl67','9 / 9','8 / 9','8 / 9'],['全部八种尺寸','54 / 72','47 / 72','17 / 72']],
('两个不同的瓶颈','椭球需要增加或改变候选抓法。球体已有可行解，优先检查视觉目标距离是否能区分抓稳与失败。67 mm 圆柱上两种方法各通过 8 次。四项覆盖只描述此动作集，不能作为连续操作通过率。'),
('可检验的下一步','按场景随机置换候选编号，同时提供实际动作参数。固定轨迹与计算预算，比较视觉终点距离、接触约束及直接成功打分。再用独立种子和留出形状家族检验结论。'),
('复核依据','audit4.csv 含各动作成败、MLP 与 JEPA 的选择。contrasts.csv 为主测试逐场胜负。matched.webm 展示五组结局不同的场景，不能据视频估算总体成功率。')]),
('方法、代价与复现','实现范围   /   官方预测器与动作提案，适配小型相机编码器及混合动作搜索',[
('训练与评测','32 个库内物体各 9 个场景。视觉模型与 MLP 共用 288 条离线轨迹，PPO 用相同初态另采 288 次。每个测试尺寸交叉 55、95、125 g 和 0.5、0.85、1.1 三档摩擦。各方法初态与 RGB 定位一致。'),
[['方法','成功 / 72','超限 / 72','成功仿真时间'],['固定策略','18','39','5.790 s'],['JEPA 四选一','17','40','5.790 s'],['关闭 CEM','25','33','4.893 s'],['关闭重规划','19','39','5.790 s'],['视觉 Fast-JEPA','17','39','5.790 s'],['几何最近邻','48','14','5.083 s'],['PPO','48','16','4.984 s'],['MLP 搜索','48','18','4.963 s']],
('判据和统计','严格通过要求接触支撑、稳定搬运、放置与释放达标。重叠超过 0.5 mm 即中止。表中时间为成功任务仿真时间中位数。首页决策时间累计每场模型与搜索耗时，不含相机和共享预处理。'),
('误差的有效样本','视觉 Fast-JEPA 离地 28 场，滑移中位数 1.91 mm，33 场有落点读数，中位误差 10.8 mm。近邻分别为 58 场、1.155 mm 和 58 场、10.875 mm。有效样本不同，提前失败不能记为零误差。')])]
md=[]
for i,(title,sub,items) in enumerate(pages):
    if i==0:
        s=cairo.PDFSurface(str(d/'OmniHand3-Visual-Fast-JEPA-20261226.pdf'),595,842)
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
            md += ['## '+h,v];y+=116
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
(d/'FINDINGS.md').write_text('\n\n'.join(md)+'\n')
