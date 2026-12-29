import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt,numpy as np,csv,base64,os
from pathlib import Path
from reportlab.pdfgen import canvas
from matplotlib.patches import Rectangle
out=Path('output/pdf/OmniHand3-figures')
pdf=canvas.Canvas(str(out.parent/'OmniHand3-JEPA.pdf'),pagesize=(1152,648))
pdf.setTitle('OmniHand 3 | JEPA 物理表征与抓放决策')
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cedae2','xtick.color':'#41546b','ytick.color':'#41546b','xtick.major.size':0,'ytick.major.size':0})
N='#112e48';J='#007f76';M='#465bc1';G='#8899a9';R='#cd542e';S='#4f6479';B='#edf5f7';C=[J,M,G,'#ae6c17']
D=lambda p:list(csv.DictReader(open(p+'.csv')))
html="""<!doctype html><meta charset=utf-8><title>OmniHand 3 · 研究图表</title><style>body{font:16px sans-serif;background:#eef4f6;color:#112e48;margin:auto;max-width:1120px}img{width:100%}section{background:white;padding:18px;margin:24px 0}table{width:100%;border-collapse:collapse;text-align:right}td,th{padding:9px;border-bottom:1px solid #dae3ee}td:first-child,th:first-child{text-align:left}button{padding:8px 18px;color:white;background:#007f76;border:none;cursor:pointer}summary{cursor:pointer;padding:14px}nav{padding:18px}@media print{nav,details{display:none}section{break-after:page}}</style><nav>OmniHand 3　/　展开表格可编辑、复制。编辑仅影响本页表格，原图保持不变。 <button onclick="save()">保存编辑副本</button></nav><script>function save(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['<!doctype html>'+document.documentElement.outerHTML],{type:'text/html;charset=utf-8'}));a.download='OmniHand3-edited.html';a.click()}</script>"""
def txt(x,y,t,s=14,c=N,b=False,h='left'):
 f.text(x,y,t,fontsize=s,color=c,weight='bold' if b else 'normal',ha=h,va='center')
def rect(x,y,w,h,c):f.add_artist(Rectangle((x,y),w,h,transform=f.transFigure,fc=c,zorder=-1))
def start(i,tag,title,sub):
 global f,num,tables
 num=i;tables=[];f=plt.figure(figsize=(16,9));rect(0,.985,1,.015,J)
 txt(.05,.927,'OMNIHAND  3     /     MuJoCo      •      '+tag,14,J,True);txt(.95,.927,f'JEPA    /    {i:02}     07',13,S,True,'right')
 txt(.05,.846,title,28,N,True);txt(.05,.773,sub,15,S)
def end(note,src):
 global html
 rect(.05,.082,.90,.074,B);rect(.05,.082,.004,.074,J)
 txt(.065,.12,note,14,N,True);txt(.05,.039,'数据源   '+src,10,S);txt(.95,.039,'上海应用技术大学    /    柔性机械与智能设备研究所     •     开发集',10,S,False,'right')
 p=out/f'{num:02}.png';f.savefig(p,dpi=160);plt.close(f);pdf.drawImage(str(p),0,0,1152,648);pdf.showPage()
 html+='<section><img src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'
 for name,rows in tables:
    html+='<details><summary>'+name+'　·　查看及编辑数据</summary><table contenteditable=true>'+''.join('<tr>'+''.join(f'<{tag}>{t}</{tag}>' for t in row)+'</tr>' for tag,row in [('th',rows[0])]+[('td',r) for r in rows[1:]])+'</table></details>'
 html+='</section>'
def tab(name,x,y,w,dy,cols,rows,sz=13):
 tables.append((name,rows))
 for i,row in enumerate(rows):
    yy=y-i*dy
    rect(x,yy-dy*.48,w,dy*.98,N if i==0 else '#f1f6f8' if i%2 else 'white')
    for k,(u,t) in enumerate(zip(cols,row)):txt(x+u*w,yy,str(t),sz,'white' if not i else N,k==0 or not i,'left' if k==0 else 'center')
def ax(x,y,w,h):
 a=f.add_axes([x,y,w,h]);a.grid(axis='y',color='#dce5eb');a.set_axisbelow(True);return a
sel={r['model']:int(float(r['success'])) for r in D('counter3/selection')}
Y=np.load('counter3/results.npz');y=Y['actual'];assert y.shape==(144,6,8)
pred=[np.mean([Y[k+str(s)] for s in (2701,2702,2703)],0) for k in ['JEPA','MLP']]
for k,p in zip(['JEPA','MLP'],pred):assert y[np.arange(144),p[:,:,1].argmax(1),1].sum()==sel[k]
start(1,'研究概览','JEPA 和 MLP 平均都完成了 70 次抓放','每个种子在相同的 144 个场景中选择动作。固定腕转完成 71 次，两个模型都没有稳定超过它。')
txt(.05,.68,'不同策略的完整抓放成功率',17,N,True)
a=ax(.17,.264,.332,.36);a.grid(False);a.set_xlim(0,66)
vals=[57,70,70,71,82];assert y[:,:,1].max(1).sum()==82
a.barh(range(5),np.array(vals)/1.44,color=[G,J,M,N,'#b6c7cf'],height=.55)
a.set_yticks(range(5),['立即起抬','JEPA 均值','MLP 均值','固定腕转 5°','事后最优']);a.invert_yaxis()
for i,v in enumerate(vals):a.text(v/1.44+1,i,f'{v/1.44:.1f}%',va='center',color=N,weight='bold')
a.set_xticks([0,20,40,60],['0','20%','40%','60%'])
txt(.55,.68,'每组成功次数  /  144',17,N,True)
rows=[['训练种子','JEPA','MLP','固定腕转']]+[[str(s),sel['JEPA'+s],sel['MLP'+s],71] for s in ('2701','2702','2703')]+[['种子均值',70,70,71],['概率集成',71,70,'—']]
tab('动作选择',.55,.59,.4,.059,[.035,.4,.65,.865],rows)
tables.append(('各策略表现',[['策略','成功次数','成功率']]+[[k,v,f'{v/1.44:.2f}%'] for k,v in zip(['立即起抬','JEPA均值','MLP均值','固定腕转','事后最优'],vals)]))
txt(.55,.208,'事后最优指已知六个动作结果时能达到的上限。',12,S)
end('研究范围为本地接触状态模型。所有结果来自 MuJoCo 开发场景，未评测官方完整版 Fast-JEPA 或实机。','counter3 / selection.csv · results.npz')
start(2,'实验一    /    线性探测','起抬前的接触信号已包含抓放成败信息','固定起抬门控编码器，用 576 条反馈控制轨迹训练线性读出。每次留出一个物体验证，共 8 折，结果取三个种子的均值。')
r=D('linear_probe/metrics');keys=['JEPA','MLP','random','raw'];labels=['JEPA','MLP','随机初始化','原始输入']
def val(k,t):return np.mean([float(z['fold_macro']) for z in r if z['module']=='gate' and z['kind']==k and z['target']==t and z['lam']=='0.1'])
rows=[['探测目标']+labels]
for t,l in zip(['stable','risk','ok','mass','mu','omega'],['稳持','重叠超限','完整抓放','质量（g）','摩擦系数','角速率（rad/s）']):rows.append([l]+[f'{val(k,t):.3f}' for k in keys])
txt(.05,.68,'完整抓放的区分能力  /  AUROC',16,N,True)
a=ax(.092,.26,.33,.34);v=[val(k,'ok') for k in keys];a.scatter(range(4),v,s=180,c=C,zorder=4);a.set(ylim=(.5,.85),xlim=(-.5,3.5));a.set_xticks(range(4),labels)
for i,z in enumerate(v):a.text(i,z+.03,f'{z:.3f}',ha='center',color=C[i],weight='bold')
txt(.47,.68,'前三项为 AUROC ↑，后三项为平均绝对误差 ↓',15,N,True)
tab('起抬门控读出',.47,.6,.48,.058,[.02,.362,.526,.717,.91],rows,12)
end('AUROC 衡量对成功与失败的区分能力，0.5 表示随机排序。JEPA 的 0.768 不能解读为 76.8% 的抓放成功率。','linear_probe / metrics.csv    ·    岭回归 λ = 0.1')
start(3,'实验一    /    时间探测','起抬后质量更容易估计，滑速预测优势随阶段改变','复用同一批轨迹，逐时刻探测多时间尺度编码器。左图限定持续搬运的 321 条轨迹，右图使用各时刻全部有效样本。')
r=D('temporal_probe/summary')
for i,(t,co,title) in enumerate([('mass','common','质量估计误差（g）'),('next','available','未来 80 ms 切向滑速误差（mm/s）')]):
 x=.05+.47*i;txt(x,.682,title,16,N,True)
 z=[b for b in r if b['cohort']==co and b['module']=='multi' and b['target']==t]
 a=ax(x+.042,.284,.368,.305);times=[int(b['ms']) for b in z]
 a.axvspan(640,1440,color='#eff4f8');a.axvline(640,color=G,ls='--')
 for j,k in enumerate(keys[:3]):a.plot(times,[float(b[k+'_mae']) for b in z],label=labels[j],color=C[j],lw=2.6,ls='--' if j==2 else '-')
 a.legend(loc='lower center',bbox_to_anchor=(.49,1),ncol=3,frameon=False,fontsize=11)
 a.set_xticks([0,320,640,960,1280,1440]);a.set_xlim(0,1440);a.set_xlabel('起抬后时间（ms）   /   阴影为搬运阶段',fontsize=12,color=S)
 tables.append((title,[['时间 ms','有效数']+labels]+[[b['ms'],b['n']]+[round(float(b[k+'_mae']),4) for k in keys] for b in z]))
end('误差越小越好。按物体等权计算，480 ms 时 JEPA 的滑速误差比 MLP 低 0.101 mm/s，960 ms 时高 0.022 mm/s。','temporal_probe / summary.csv · paired.csv    ·    多时刻探索性比较')
start(4,'实验二    /    表征坍塌消融','表征的有效秩提高，抓放成功率几乎没有变化','六组模型在 144 个共享场景中各用三个种子选择动作。每组 432 次选择复用仿真结果，成功数最多相差 1 次。')
r=D('collapse2/summary');labs=['当前 JEPA','Smooth L1','目标归一化','方差正则','协方差正则','MLP']
txt(.05,.674,'有效秩 RankMe  /  32 维表征',16,N,True)
a=ax(.096,.25,.32,.362);v=[float(z['rank']) for z in r];a.bar(range(6),v,color=[J,G,G,'#249b93',G,M],width=.63);a.set_xticks(range(6),list('ABCDEF'));a.set_ylim(0,17)
for i,z in enumerate(v):a.text(i,z+.5,f'{z:.2f}',ha='center',fontsize=12,color=N,weight='bold')
rows=[['组别','成功数','成功率','超限数','滑移 mm']]+[[z['group']+'  '+l,z['wins'],f"{int(z['wins'])/4.32:.2f}%",z['risk'],f"{float(z['slip_median']):.3f}"] for z,l in zip(r,labs)]
tab('消融实验',.46,.605,.49,.06,[.025,.36,.537,.72,.897],rows,12)
txt(.46,.68,'抓放表现  /  滑移取腾空样本的中位数',16,N,True)
tables.append(('表征分散度',[['组别','有效秩','标准差比','相对 A 成功率差（百分点）']]+[[z['group'],round(v[i],3),round(float(z['std_ratio']),3),round(float(z['delta_pp']),3)] for i,z in enumerate(r)]))
end('与原始 JEPA 相比，方差正则的成功率高 0.23 个百分点，配对区间为 −0.69 至 +1.39 个百分点，仍包含零。','collapse2 / summary.csv    ·    该实验使用 5 个起抬候选动作，与实验三的动作集合不同')
start(5,'实验三    /    反事实动作预测','手腕旋转和延迟起抬带来的平均收益最大','每个场景从相同的闭合状态执行六个动作，共 144 组、864 回合。两种扩展模型按物体分四折评估，取三种子概率均值。')
acts=['拇指闭合','中指放松','腕转 5°','延迟 80 ms','无名指闭合']
delta=lambda p:(p[:,1:,1]-p[:,[0],1])*100
ds=[delta(p).mean(0) for p in [y]+pred]
txt(.05,.68,'相对立即起抬的成功率变化（百分点）',16,N,True)
a=ax(.093,.27,.532,.332);a.axhline(0,color=N,lw=1)
for i,(k,c) in enumerate(zip(['实际','JEPA','MLP'],[N,J,M])):
 xx=np.arange(5)+(i-1)*.255;a.bar(xx,ds[i],width=.23,color=c,label=k)
 for x,v in zip(xx,ds[i]):a.text(x,v+(.42 if v>=0 else -.4),f'{v:+.1f}',color=c,weight='bold',fontsize=10,ha='center',va='center')
a.set_ylim(-2.6,11);a.set_xticks(range(5),acts);a.legend(ncol=3,loc='upper right',frameon=False,fontsize=11)
rows=[['动作','成功','超限']]+[[l,int(y[:,i,1].sum()),int(y[:,i,2].sum())] for i,l in enumerate(['立即起抬']+acts)]
txt(.66,.68,'每组 144 次仿真',16,N,True);tab('实际结果',.66,.605,.29,.058,[.04,.605,.86],rows)
tables.append(('平均变化（百分点）',[['动作','实际','JEPA','MLP']]+[[l]+[round(z[i],3) for z in ds] for i,l in enumerate(acts)]))
end('手指动作只改变关节指令。中指在测量窗口内没有有效受力，因此这组结果无法回答减少中指压力是否有益。','counter3 / results.npz    ·    额外 48 组姿态诊断单独统计，未并入主实验')
start(6,'实验三    /    腕转对照','腕转挽救了 19 次抓放，也让 5 次原本的成功变成失败','每个方格代表同一场景下的一对仿真。按物体和抓姿排列，从左至右为 9 种质量与摩擦组合，颜色表示腕转后的结果。')
v=delta(y)[:,2];u=delta(pred[0])[:,2]
assert (u[v<0]<0).sum()==0 and (u[v>0]>0).sum()==19
cats=np.where(v>0,0,np.where(v<0,1,np.where(y[:,0,1]>0,2,3)))
colors=[J,R,'#6588b4','#dbe4eb'];ll=['失败转成功','成功转失败','两次均成功','两次均失败']
objs=['椭球 42×56×36','椭球 60×46×38','椭球 44×64×42','椭球 54×52×34','胶囊 36×68','胶囊 40×64','胶囊 42×76','胶囊 46×62']
for i in range(144):
 j=i%18;row=i//18
 rect(.192+.021*j+.015*(j//9),.605-.049*row,.018,.038,colors[cats[i]])
 if j==0:txt(.18,.624-.049*row,objs[row],12,S,False,'right')
for j in range(2):txt(.285+j*.205,.687,'抓姿 '+['03','19'][j],13,N,True,'center')
for j in range(4):
 yy=.645-j*.076;rect(.645,yy-.014,.016,.028,colors[j]);txt(.674,yy,ll[j],15,N,True);txt(.91,yy,str((cats==j).sum()),19,N,True,'right')
txt(.645,.32,'JEPA 对翻转方向的判断',15,S,True)
txt(.645,.25,'19 / 19  获益',17,J,True);txt(.815,.25,'0 / 5  受损',17,R,True)
txt(.05,.204,'每组三格质量依次为 55、95、125 g。三组摩擦系数依次为 0.50、0.85、1.10。',11,S)
tables.append(('各场景腕转效果',[['场景','物体','姿态','质量 g','摩擦系数','结果','JEPA 预测变化（百分点）']]+[[i,objs[i//18],[3,19][i%18//9],[55,95,125][i%3],[.5,.85,1.1][i%9//3],ll[cats[i]],round(u[i],3)] for i in range(144)]))
end('JEPA 预测腕转平均提高 8.39 个百分点，实测提高 9.72 个百分点。下一步应重点验证模型能否识别不宜腕转的场景。','counter3 / results.npz · raw    ·    按成功概率变化的正负判断方向')
import json
start(7,'实验三    /    逐时刻仿真记录','同一尺寸的胶囊，腕转产生了相反的结果','两个案例均来自 42 × 76 mm 胶囊。每个案例内只改变腕转指令，案例间的初始条件不同。曲线按 10 ms 采样，未做平滑。')
for i,n in enumerate([112,125]):
 d=json.load(open(f'counter3/raw/{n:03}.json'));x=.051+.462*i
 txt(x,.693,('获益    /    失败转成功' if not i else '受损    /    成功转失败')+f"     #{n}   ·   {d['scene'][4]} g   ·   μ = {d['scene'][5]}",15,J if not i else R,True)
 times=np.arange(10,1541,10);records=[np.array(d['rows'][j]['frames']) for j in (0,3)]
 rows=[['起抬后 ms','基线腕角 °','腕转角 °','基线力 N','腕转力 N','基线最大位移 mm','腕转最大位移 mm']]
 for j in range(3):
    a=ax(x+.096,.535-.157*j,.329,.119);a.axvspan(640,1540,color=B);a.set_xlim(0,1540)
    txt(x,.598-.157*j,['腕角 (°)','法向力和 (N)','累计最大\n位移 (mm)'][j],12,S,True)
    for k,b in enumerate(records):
        z=[b[:,6],b[:,:6].sum(1),b[:,9]][j];a.plot(times,z,color=[N,J if i==0 else R][k],lw=2,ls=['--','-'][k])
    a.set_xticks([0,320,640,960,1280,1540]);a.tick_params(labelsize=11,labelbottom=j==2)
    if j==2:a.axhline(6,color=G,lw=1,ls=':');a.set_ylim(0,16)
 for t,b,c in zip(times,*records):rows.append([t,*np.round([b[6],c[6],sum(b[:6]),sum(c[:6]),b[9],c[9]],4)])
 tables.append((f'案例 {n} 时间序列',rows))
end('深色虚线为立即起抬，彩色实线为腕转。横轴为毫秒，阴影为搬运阶段。底图虚点线为手腕系内相对位移上限 6 mm。','counter3 / raw / 112.json · 125.json    ·    按结果选取的案例，仅用于说明个体差异')
pdf.save();(out.parent/'OmniHand3-charts.html').write_text(html)
