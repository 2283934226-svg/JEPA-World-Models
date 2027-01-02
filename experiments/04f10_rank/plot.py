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
E={(r['zone'],r['method'],r['metric']):r for r in read('effects')}
fig,axes=plt.subplots(2,2,figsize=(14,9.6))
fig.subplots_adjust(left=.131,right=.949,top=.79,bottom=.15,wspace=.47,hspace=.63)
def text(x,y,s,size=12,c=gray,f=font):fig.text(x,y,s,fontsize=size,color=c,fontproperties=f)
text(.04,.928,'4F-10    /    触限排序改善，剩余行程也能估得更准吗？',22,ink,bold)
text(.04,.876,'独立开发场景   ·   6,400 组中有 1,664 组出现触限分歧，共 2,254 对   ·   模型与探针全部冻结',13)
names=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
for j,(a,title) in enumerate(zip(axes.flat,['01    哪个世界触限？分类分数排序（%）↑','02    剩余行程误差（mm）↓','03    触限排序的变化（百分点）','04    剩余行程误差的变化（mm）'])):
    a.set_title(title,fontproperties=bold,loc='left',fontsize=14,pad=19,color=ink)
    a.spines[:].set_visible(False);a.grid(axis='x',color=grid);a.set_axisbelow(True)
    a.tick_params(length=0,pad=8)
    if j<2:
        a.set_yticks(range(5),names);a.set_ylim(4.6,-.6)
        a.set_xlim(*[(57,103),(2,10.6)][j])
        for i,name in enumerate(names):
            for metric,c,dy in ([('event_rank',green,0)] if j==0 else [('probe_mae',orange,-.14),('native_mae',blue,.14)]):
                r=E['discordant',name,metric];x,lo,hi=np.array([float(r[k]) for k in ('mean','lo','hi')])*(1 if j else 100)
                a.errorbar(x,i+dy,xerr=[[x-lo],[hi-x]],fmt='o',c=c,capsize=4,ms=6)
                a.text(hi+(.14 if j else 1),i+dy,f'{x:.2f}',va='center',color=c,fontsize=10)
        if j:
            for x,t,c in [(.38,'●  线性探针',orange),(.7,'●  原模型',blue)]:
                a.text(x,1.02,t,color=c,transform=a.transAxes,fontproperties=font,fontsize=11)
    else:
        a.set_yticks(range(4),['2701','2702','2703','三种子均值'],fontproperties=font)
        a.set_ylim(3.55,-.62);a.axvline(0,c=gray,lw=1);a.set_xlim(*[(-1.2,8.2),(-.52,.81)][j-2])
        a.axhspan(2.5,3.5,color='#eff5f9',zorder=-1)
        for m,c,dy in [('MLP',blue,-.16),('GRU',green,.16)]:
            r=E['discordant',m+'_delta',['event_rank','probe_mae'][j-2]]
            for i,key in enumerate(['2701','2702','2703','mean']):
                x=float(r[key])*(100 if j==2 else 1)
                y=i+dy
                a.plot([0,x],[y,y],color=c,lw=1.5);a.scatter([x],[y],color=c,s=30)
                a.text(x+(.15 if j==2 else (.02 if x>=0 else -.02)),y,f'{x:+.2f}' if j==2 else f'{x:+.3f}',ha='right' if x<0 else 'left',va='center',color=c,fontsize=10)
        for x,t,c in [(.48,'●  MLP',blue),(.73,'●  GRU',green)]:
            a.text(x,1.02,t,color=c,transform=a.transAxes,fontsize=11)
text(.04,.069,'上排横线为按孪生组配对重采样的 95% 区间。下排为线性探针的变化，均按加 JEPA 后减去基础模型计算。',11)
text(.04,.032,'种子 2702 的 MLP 回归误差下降，预设联合判据未通过。10NN 的探针读取预测余量，其他方法读取冻结隐层。',11)
fig.savefig('results.png',dpi=150)

# Same physical prediction scored in two ways, by contact regime.
fig,axes=plt.subplots(1,2,figsize=(14,7.4))
fig.subplots_adjust(left=.215,right=.972,top=.757,bottom=.154,wspace=.14)
text(.04,.923,'4F-10    /    用同一组余量预测，同时检查排序和毫米误差',21,ink,bold)
text(.04,.861,'加入 JEPA 后的变化    ·    真实余量差大于 0.10 mm    ·    两端共用同一读出方式',12)
text(.71,.861,'●  线性探针',12,orange,bold)
text(.855,.861,'●  原模型',12,blue,bold)
labels=['全部可排序对','均未触限','仅一方触限','均触限']
sizes={r['zone']:r['pairs'] for r in read('counts')}
for col,ax in enumerate(axes):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.set_xlim(*[(-3.45,5.45),(-.47,1.07)][col])
    ax.set_ylim(7.66,-.74)
    ax.set_yticks(range(8),['MLP','GRU']*4 if not col else ['']*8)
    ax.axvline(0,color=gray,lw=1.2)
    ax.grid(axis='x',color=grid);ax.set_axisbelow(True)
    ax.set_title(['余量排序正确率变化（百分点）  右侧更好','余量 MAE 变化（mm）  左侧更好'][col],fontproperties=bold,loc='left',fontsize=13,pad=17,color=ink)
    for j,zone in enumerate(['all_order','free_order','dis_order','both_order']):
        if j%2==0:ax.axhspan(2*j-.5,2*j+1.5,color='#eff5f9',zorder=-3)
        if col==0:
            ax.text(-.46,2*j+.32,labels[j],transform=ax.get_yaxis_transform(),fontproperties=bold,fontsize=12,va='center')
            ax.text(-.46,2*j+.87,f"{int(sizes[zone]):,} 对",transform=ax.get_yaxis_transform(),fontproperties=font,fontsize=10,color=gray,va='center')
        for i,m in enumerate(['MLP','GRU']):
            for k,c,dy in [('probe',orange,-.18),('native',blue,.18)]:
                r=E[zone,m+'_delta',k+('_mae' if col else '_order')]
                x,l,h=np.array([float(r[t]) for t in ['mean','lo','hi']])*(1 if col else 100)
                y=j*2+i+dy
                ax.errorbar(x,y,xerr=[[x-l],[h-x]],fmt='o',c=c,capsize=3,ms=5)
                xp=(l if x<0 else h)+(-1 if x<0 else 1)*(.023 if col else .13)
                ax.text(xp,y,f'{x:+.3f}' if col else f'{x:+.2f}',ha='right' if x<0 else 'left',va='center',color=c,fontsize=10)
text(.04,.055,'横线表示按孪生组配对重采样的 95% 区间。全部可排序对中，90.7% 两侧均未触限。各子组结果用于诊断。',11)
fig.savefig('quantity.png',dpi=150)
