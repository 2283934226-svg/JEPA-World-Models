"""Rebuild the overview from aggregate tables only."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties as Font
from matplotlib.colors import LinearSegmentedColormap
def read(name):
    with open(name+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
font=Font(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=Font(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
ink='#10334a';gray='#476579';blue='#426ba3';orange='#bd4d27';green='#007c72';grid='#dce6eb'
plt.rcParams.update({'font.size':11,'text.color':ink,'xtick.color':gray,'ytick.color':ink})
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
E={(r['model'],r['zone'],r['metric']):r for r in read('effects')}
fig,axes=plt.subplots(2,2,figsize=(14,9.3))
fig.subplots_adjust(left=.104,right=.961,top=.813,bottom=.143,wspace=.37,hspace=.55)
def txt(x,y,s,size=12,color=ink,f=font):fig.text(x,y,s,fontproperties=f,fontsize=size,color=color)
txt(.04,.929,'4F-7    /    触限后再加力，滑块间距还会增大吗？',22,ink,bold)
txt(.04,.881,'3,200 组独立开发场景    ·    19,200 个世界与限位组合    ·    其中 3,822 个在 5 N 时触限    ·    冻结权重，沿用三个种子',13,gray)
for i,(a,title) in enumerate(zip(axes.flat,['01   5 N 触限组的平均终点间距（mm）','02   从 4.5 N 到 5 N 的增量偏差（mm）','03   触限后，哪种变化最难识别？（召回率）','04   加入 JEPA 后，增量偏差改变多少？（mm）'])):
    a.set_title(title,loc='left',fontproperties=bold,fontsize=13,pad=14)
    a.spines[:].set_visible(False);a.tick_params(length=0,pad=6)
    a.set_axisbelow(True)
    if i!=2:a.grid(axis='y' if i==0 else 'x',color=grid)
a=axes[0,0];a.set_ylim(2,6.8);a.set_xlim(.9,5.88)
a.axvspan(4.5,5.06,color='#fdf1e9')
rr=[r for r in read('forces') if r['model']=='GRU-JEPA' and r['zone']=='5Ncontact']
x=[float(r['force']) for r in rr]
for k,c,marker,label in [('actual',ink,'o','MuJoCo'),('predicted',orange,'s','GRU-JEPA')]:
    v=[float(r[k]) for r in rr];a.plot(x,v,color=c,marker=marker,lw=2.5,ms=6,label=label)
    a.text(5.11,v[-1],f'{v[-1]-v[-2]:+.3f}',va='center',color=c,weight='bold')
a.legend(frameon=False,loc='upper left',ncol=2);a.set_xticks(x);a.set_xlabel('外力（N）',fontproperties=font)
a=axes[0,1];a.set_yticks(range(5),models);a.set_ylim(4.55,-1.11);a.set_xlim(-1.28,1.84)
a.axvline(0,color=gray,lw=1)
def interval(a,r,y,c):
    v,l,h=(float(r[k]) for k in ['mean','lo','hi'])
    a.errorbar(v,y,xerr=[[v-l],[h-v]],fmt='o',color=c,capsize=4,lw=2,ms=7)
    return v
for i,m in enumerate(models):
    for z,c,sign in [('contact',orange,1),('free',blue,-1)]:
        v=interval(a,E[m,z,'B'],i,c)
        a.text(v+sign*.13,i,f'{v:+.2f}',ha='left' if sign>0 else 'right',va='center',color=c)
a.text(-1.1,-.72,'● 未触限',color=blue,fontproperties=font);a.text(.55,-.72,'● 5 N 触限',color=orange,fontproperties=font)
a.set_xlabel('负值为低估，正值为高估',fontproperties=font)
a=axes[1,0];rs=[r for r in read('recognition') if float(r['threshold'])==.1]
assert [r['model'] for r in rs]==models
mat=np.array([[float(r[k]) for k in ['reversal','plateau','growth','balanced_accuracy']] for r in rs])
a.imshow(mat,cmap=LinearSegmentedColormap.from_list('rec',['#f0f6f9','#6bb9b3','#005857']),aspect='auto',vmin=0,vmax=1)
a.set_yticks(range(5),models);a.set_xticks(range(4),['反转','平台','增长','三类平均'],fontproperties=font)
a.axvline(2.5,color='white',lw=5)
for (i,j),v in np.ndenumerate(mat):a.text(j,i,f'{v:.1%}',ha='center',va='center',color=ink if v<.68 else 'white')
a=axes[1,1];a.set_xlim(-.24,.49);a.set_ylim(1.58,-.72)
a.axvline(0,color=gray);a.set_yticks([0,1],['MLP','GRU'])
for i,m in enumerate(['MLP','GRU']):
    r=E[m+'-JEPA minus '+m,'contact','B'];v=interval(a,r,i,green)
    a.text(v+.031,i,f'{v:+.3f}',va='center',color=green,weight='bold')
    for s,mk in zip(['2701','2702','2703'],['s','^','D']):
        a.scatter(float(r[s]),i+.28,marker=mk,s=39,color=gray,label=s if i==0 else None)
a.legend(ncol=3,frameon=False,loc='upper right',handletextpad=.1,columnspacing=.9,fontsize=10)
a.set_xlabel('同骨干配对差值，正值表示高估加重',fontproperties=font)
txt(.042,.061,'横线为按孪生组配对重采样的 95% 区间。图 01、03、04 均取 5 N 触限组。平台指间距变化在 ±0.10 mm 内。',11.5,gray)
txt(.042,.024,'4.5 N 与 5 N 分支从相同初态各运行 160 ms。图 01 的末端数字为间距变化。图 04 的绿色圆点为三种子均值，灰色符号为单种子结果。',11.5,gray)
fig.savefig('results.png',dpi=165)
fig,ax=plt.subplots(1,2,figsize=(14,5.8))
fig.subplots_adjust(left=.085,right=.966,top=.72,bottom=.24,wspace=.4)
txt(.035,.892,'4F-7    /    只有轻滑块触限时，重滑块如何缩小间距？',21,ink,bold)
txt(.035,.807,'探索性分层    ·    4.5 N 和 5 N 下都只有轻滑块触限的 650 个组合    ·    来自 517 个孪生组',13,gray)
for a,title in zip(ax,['01   末端相对起点的平均位移（mm）','02   预测与实际的平均间距变化（mm）']):
    a.spines[:].set_visible(False);a.tick_params(length=0,pad=6)
    a.set_axisbelow(True);a.grid(axis='x',color=grid);a.set_title(title,loc='left',fontproperties=bold,fontsize=14,pad=14)
a=ax[0]
rr=read('single_contact')
def mean(key):return np.mean([float(r[key]) for r in rr])
a.set_yticks([0,1],['4.5 N','5 N']);a.set_ylim(1.58,-.63);a.set_xlim(44,64)
for j,force in enumerate(['45','5']):
    h,l=mean('heavy'+force),mean('light'+force)
    a.plot([h,l],[j,j],lw=3,color='#bbd2df')
    for v,c,label,mark in [(h,blue,'重','s'),(l,orange,'轻','o')]:
        a.scatter(v,j,color=c,s=80,marker=mark,zorder=3)
        a.text(v,j-.18,f'{label} {v:.2f}',ha='center',color=c,fontproperties=font)
    a.text((h+l)/2,j+.32,f"平均间距 {mean('gap'+force):.2f}",ha='center',fontproperties=font)
a=ax[1];a.set_yticks(range(6),['MuJoCo']+models);a.set_ylim(5.5,-.55);a.set_xlim(-5.5,1.4);a.axvline(0,color=ink,lw=.9)
for j,key in enumerate(['delta']+models):
    v=mean(key);c=ink if j==0 else green if j==5 else orange
    a.barh(j,v,color=c,height=.5)
    a.text(v+(.10 if v>=0 else -.10),j,f'{v:+.3f}',va='center',ha='left' if v>=0 else 'right',color=c)
txt(.035,.107,'这 650 个组合全部发生反转，约占触限样本的 17%，贡献了 GRU-JEPA 触限组有符号增量偏差总和的 60%。',12,ink)
txt(.035,.046,'左图连接两块滑块的平均位移。间距按每次位移差的绝对值计算后再取平均。分组使用仿真真值，仅作事后诊断。',11,gray)
fig.savefig('mechanism.png',dpi=150)
