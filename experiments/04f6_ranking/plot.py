import numpy as np,csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
ink='#15324a';gray='#48667a';green='#047c70';blue='#416ba3';orange='#bc502f';light='#c1d7e4';grid='#dce6eb'
plt.rcParams.update({'font.size':11,'text.color':ink,'xtick.color':gray,'ytick.color':ink})
D={(r['model'],r['zone']):r for r in csv.DictReader(open('scores.csv')) if r['seed']=='avg' and r['method']=='CR'}
E={(r['family'],r['zone']):r for r in csv.DictReader(open('effects.csv')) if r['metric']=='pair'}
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
def values(k):return np.array([float(D[m,'all'][k]) for m in models])
fig,axes=plt.subplots(2,2,figsize=(14,9.3))
fig.subplots_adjust(left=.107,right=.961,top=.815,bottom=.131,wspace=.32,hspace=.55)
def txt(x,y,s,size=12,color=ink):fig.text(x,y,s,fontproperties=font,fontsize=size,color=color)
txt(.04,.936,'4F-6    /    能排对前两名，为什么还会选错外力？',23)
txt(.04,.886,'3,200 个孪生组     ·     4F-5 触限与反转匹配     ·     冻结预测     ·     每组对照共享 3 个种子和 8 次测量',13,gray)
for i,(a,title) in enumerate(zip(axes.flat,['01    真实前二排序与十选一命中（%）','02    真实前二分差越小，排序越难','03    选力损失的来源（mm）','04    边界附近加入 JEPA 后的前二准确率变化（百分点）'])):
    a.set_title(title,loc='left',fontproperties=font,fontsize=14,pad=13)
    a.spines[:].set_visible(False);a.tick_params(length=0,pad=6)
    a.set_axisbelow(True);a.grid(axis='y' if i==1 else 'x',color=grid)
a=axes[0,0];y=np.arange(5)
a.set_yticks(y,models);a.set_ylim(4.5,-.95);a.set_xlim(51,76)
for j,(l,r) in enumerate(zip(100*values('top1'),100*values('pair'))):
    a.plot([l,r],[j,j],color=light,lw=4)
    for x,col,offset,align in [(l,blue,-.5,'right'),(r,green,.5,'left')]:
        a.scatter(x,j,color=col,s=55,zorder=3)
        a.text(x+offset,j,f'{x:.1f}',ha=align,va='center',color=col)
a.text(54,-.6,'● 十选一',color=blue,fontproperties=font);a.text(66,-.6,'● 前二排序',color=green,fontproperties=font)
a=axes[0,1]
for m,c,mark in [('GRU',blue,'o'),('GRU-JEPA',orange,'s')]:
    vals=[100*float(D[m,f'margin{i}']['pair']) for i in range(5)]
    a.plot(y,vals,label=m,lw=2.4,marker=mark,color=c)
a.axhline(50,ls='--',color=gray,lw=1)
a.set_xticks(y,['< 0.1','0.1–0.5','0.5–1','1–2','≥ 2 mm']);a.set_ylim(35,90)
a.set_yticks([40,50,60,70,80,90],[str(i)+'%' for i in range(40,91,10)])
a.legend(frameon=False,loc='upper left');a.text(3.1,51.5,'随机 50%',color=gray,fontproperties=font)
a=axes[1,0];a.set_yticks(y,models);a.set_ylim(4.55,-1.12);a.set_xlim(0,1.26)
left=np.zeros(5)
for k,c,x,label in [('LA',blue,.0,'A 选第二名'),('LB',orange,.36,'B 前二错，选更低'),('LC',green,.845,'C 前二对，选更低')]:
    v=values(k);a.barh(y,v,left=left,color=c,height=.62)
    a.text(x,-.72,label,color=c,fontproperties=font,fontsize=10.5)
    for j,t in enumerate(v):a.text(left[j]+t/2,j,f'{t:.2f}',ha='center',va='center',color='white',fontsize=10)
    left+=v
for j,t in enumerate(left):a.text(t+.017,j,f'{t:.3f}',va='center')
a=axes[1,1];a.set_xlim(-8.6,8.6);a.axvline(0,lw=1,color=ink)
a.set_yticks(np.arange(4),['实际触限','近限未触限','远离限位','触限或近限'],fontproperties=font);a.set_ylim(3.65,-1.05)
for m,c,off in [('MLP',green,-.145),('GRU',blue,.145)]:
    for i,z in enumerate(['active','near','far','boundary']):
        row=E[m,z];v,lo,hi=[float(row[k])*100 for k in ['gain','lo','hi']]
        a.plot([lo,hi],[i+off]*2,color=c,lw=2);a.scatter(v,i+off,color=c,s=35)
        a.text(hi+.3,i+off,f'{v:+.2f}',color=c,va='center',fontsize=10)
    a.text(-7 if m=='MLP' else 2,-.7,'● '+m+' 系列',fontproperties=font,color=c)
txt(.04,.053,'右下图按真实前两名的运行轨迹分组，近限阈值为 2 mm。正值表示加入 JEPA 后准确率上升，线段表示固定模型下的场景配对 95% 区间。',11,gray)
plt.savefig('results.png',dpi=155);plt.savefig('preview.png',dpi=80)
