import numpy as np,csv,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
ink='#10344c';gray='#486479';green='#00796c';orange='#ba4b27';blue='#39699c';grid='#dbe6ed'
plt.rcParams.update({'text.color':ink,'xtick.color':gray,'ytick.color':ink,'font.size':11})
fig,axes=plt.subplots(1,3,figsize=(15,5.15),gridspec_kw={'width_ratios':[1.3,1,1]})
fig.subplots_adjust(left=.055,bottom=.26,right=.975,top=.74,wspace=.4)
def label(x,y,s,f=font,size=12,c=ink):
    fig.text(x,y,s,fontproperties=f,fontsize=size,color=c)
label(.024,.91,'4F-12    /    触限后，哪档外力更好？',bold,19)
label(.024,.83,'GRU-JEPA 可读出首次触限时间，但线性探针常漏掉之后的动作排序翻转。',font,13,gray)
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='y' if ax==axes[0] else 'x',color=grid)
a,b,c=axes
for ax,s in zip(axes,['平均间距增量 Δ（mm）','GRU-JEPA 错选 5 N 的比例','两个世界均选对的比例']):
    ax.set_title(s,fontproperties=bold,fontsize=13,pad=12)
a.axhline(0,lw=1,color=gray);a.axvline(0,lw=1,ls='--',color=gray)
rows=read('curves')
for k,co,txt in [('truth',green,'仿真真值'),('GRU-JEPA',orange,'轨迹探针')]:
    a.plot([int(r['ms']) for r in rows],[float(r[k]) for r in rows],color=co,lw=2.7,label=txt)
a.set_ylim(-4.3,4);a.set_xlim(-15,15);a.set_xticks([-15,-10,-5,0,5,10,15]);a.legend(loc='lower left',frameon=False,prop=font)
a.set_xlabel('相对首次触限时间（ms）',fontproperties=font,fontsize=11)
data={(r['model'],r['metric']):r for r in read('effects') if r['zone']=='main'}
def dot(ax,m,k,y,col):
    x,l,h=[float(data[m,k][i])*100 for i in ('mean','lo','hi')]
    ax.errorbar(x,y,xerr=[[x-l],[h-x]],fmt='o',color=col,capsize=4,lw=1.7)
    ax.text(x,y+.18,f'{x:.2f}%',ha='center',color=col,weight='bold')
for i,key in enumerate(['wrong_slow','wrong_fast']):dot(b,'GRU-JEPA',key,i,[orange,green][i])
b.set_yticks([0,1],['> 10 ms\n94 对','0–10 ms\n789 对'],fontproperties=font,fontsize=11)
b.set_xlim(0,100);b.set_ylim(-.58,1.6);b.set_xticks([0,25,50,75,100])
names=['10NN','GRU-JEPA','GRU','MLP-JEPA','MLP']
for i,m in enumerate(names):dot(c,m,'U',i,[green,orange,ink,ink,ink][i])
c.set_yticks(range(5),names);c.set_xlim(0,14);c.set_xticks([0,3,6,9,12]);c.set_ylim(-.5,4.75)
for ax in (b,c):ax.set_xlabel('比例（%）',fontproperties=font,fontsize=11)
label(.024,.079,'左图固定 598 对，Δ 为 5 N 间距减去 4.5 N 间距，负值表示 4.5 N 更好。中图按真实翻转延迟分组，右图使用全部 883 对。',font,11,gray)
label(.024,.023,'中、右图使用原模型的终点预测。横线为按孪生组配对重抽的 95% 区间。三个种子，每个种子 8 次测量。',font,11,gray)
fig.savefig('results.png',dpi=160)
