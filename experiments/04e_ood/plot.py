import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
a=list(csv.DictReader(open('summary.csv')))
b=list(csv.DictReader(open('replication.csv')))
models=['5N','1NN','10NN','MLP','MLP-JEPA','GRU','GRU-JEPA','MLP-Diff','GRU-Diff','MLP-Traj','GRU-Traj']
domains=['mass','low_mu','high_mu','spring','joint']
def get(rows,domain,method):
    return next(float(r['regret_mm']) for r in rows if r['method']==method and r['domain']==domain)
fig,(ax,bx)=plt.subplots(1,2,figsize=(13,6.8),gridspec_kw={'width_ratios':[1.05,1]})
fig.subplots_adjust(left=.1,right=.973,wspace=.24,top=.76,bottom=.17)
fig.text(.02,.927,'04E    |    选力损失随物理环境变化',fontsize=19,color='#163a52',weight='bold')
fig.text(.02,.866,'最优分离距离减去实际分离距离（mm），越低越好。每批包含 5 组新环境，每组 120 对滑块。',color='#46586d',fontsize=12)
z=np.array([[get(a,d,n) for d in domains] for n in models])
ax.imshow(z,aspect='auto',cmap=LinearSegmentedColormap.from_list('pressure',['#eaf6fa','#75b8be','#17465d']),vmin=0,vmax=1.85)
for i,row in enumerate(z):
    for j,v in enumerate(row):
        ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>1.18 else '#142f43')
ax.set(xticks=range(5),xticklabels=['重质量','低摩擦','高摩擦','高刚度','联合'],yticks=range(len(models)),yticklabels=models)
ax.tick_params(length=0,pad=8)
ax.spines['left'].set_visible(False)
ax.set_title('首批分组结果',loc='left',pad=15)
bx.set_title('五组等权平均',loc='left',pad=15)
y=np.arange(len(models))
for off,data,col,label in [(-.16,a,'#007e79','首批'),(.16,b,'#cf672c','独立复测')]:
    vals=[get(data,'OOD',n) for n in models]
    bx.barh(y+off,vals,height=.30,color=col,label=label)
    for i,v in enumerate(vals):
        bx.text(v+.012,i+off,f'{v:.3f}',va='center',color=col,fontsize=9)
bx.set(ylim=(len(y)-.5,-.5),xlim=(0,1),yticks=[])
bx.legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1,1))
fig.text(.02,.047,'网络取 2701、2702、2703 三个种子的平均值。复测使用相同权重。Diff 预测表征半差，Traj 直接监督中间轨迹。',fontsize=10,color='#46586d')
fig.savefig('results.png',dpi=160)
