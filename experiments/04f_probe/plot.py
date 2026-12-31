import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
def read(p):
    with open(p) as f: return list(csv.DictReader(f))
data={r['model']:r for r in read('summary.csv')}
diag={r['model']:r for r in read('exploratory.csv') if r['subset']=='all'}
names=['GRU-JEPA','GRU','MLP-JEPA','MLP','10NN']
fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.25),gridspec_kw={'width_ratios':[1.35,1]})
fig.subplots_adjust(left=.11,right=.968,wspace=.22,top=.705,bottom=.23)
fig.text(.033,.899,'04F   /   固定试探与等时等待的配对比较',fontsize=19,color='#12354d')
fig.text(.033,.82,'600 组孪生场景    ·    每个世界 8 次噪声重复    ·    神经网络按 3 个训练种子平均',color='#445b70')
a.axvline(0,color='#92a6af',lw=1)
a.axvline(.05,color='#b05c32',linestyle='--',lw=1.25)
for i,k in enumerate(names):
    color=['#007874','#456e8b','#456e8b','#456e8b','#ac561f'][i]
    v,l,h=[float(data[k][j]) for j in ('gain','low','high')]
    a.errorbar(v,i,xerr=[[v-l],[h-v]],fmt='o',color=color,capsize=4,lw=2,ms=7)
    a.text(h+.004,i,f'{v:+.4f}',va='center',fontsize=10,color=color)
    s=float(diag[k]['switch'])*100
    b.barh(i,s,color=color,height=.48)
    b.text(s+.15,i,f'{s:.2f}%',va='center',color=color)
for ax in (a,b):
    ax.set_ylim(4.5,-.5)
    ax.tick_params(axis='y',length=0)
    ax.spines['bottom'].set_color('#bac7cf')
a.set_yticks(range(5),['GRU-JEPA','GRU','MLP-JEPA','MLP','10 近邻'])
a.set_xlim(-.045,.166)
a.set_xticks([-.04,0,.05,.10,.15])
a.set_title('等待损失减试探损失（mm），正值表示改善',loc='left',fontsize=12,pad=13)
b.set(xlim=(0,10),yticks=[],xticks=[0,2,4,6,8,10])
b.set_title('试探后改变选力的比例（%，事后分析）',loc='left',fontsize=12,pad=13)
fig.text(.033,.065,'线段为按孪生组重采样的 95% 区间。虚线为主比较预设阈值 0.05 mm。10 近邻是探索性对照。',fontsize=10,color='#445b70')
fig.savefig('comparison.png',dpi=160)
