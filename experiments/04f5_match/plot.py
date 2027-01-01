import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy='#16364e';teal='#007c75';rust='#ba4d2b';blue='#44739a';gray='#526d80';pale='#dfe8ec'
plt.rcParams.update({'text.color':navy,'xtick.color':gray,'ytick.color':navy,'font.size':11})
D={(r['method'],r['limit'],r['model']):r for r in csv.DictReader(open('summary.csv'))}
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
E={(r['method'],r['limit']):r for r in csv.DictReader(open('effects.csv')) if r['contrast']=='GRU minus GRU-JEPA'}
B={(r['method'],r['limit']):r for r in csv.DictReader(open('balance.csv'))}
fig,axes=plt.subplots(2,2,figsize=(13.5,8.6))
fig.subplots_adjust(left=.101,right=.961,top=.805,bottom=.14,hspace=.6,wspace=.32)
def text(x,y,s,size,c=navy):fig.text(x,y,s,fontproperties=font,fontsize=size,color=c)
text(.038,.934,'4F-5    /    匹配触限率和最优动作反转率后，JEPA 能改善选力吗？',21)
text(.04,.882,'MuJoCo     ·     3,200 个新孪生组     /     6,400 个世界     /     每个世界 10 种外力     /     3 个种子     /     4F-4 冻结权重',13,gray)
for ax,title in zip(axes.flat,['01    原始样本分布与匹配目标（%）','02    选力损失（mm）   越小越好','03    主匹配后的各档损失（mm）','04    GRU 损失减 GRU-JEPA 损失（mm）']):
    ax.set_title(title,loc='left',fontproperties=font,fontsize=15,pad=12)
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True);ax.grid(axis='x',color=pale)
lims=['128','152','180']
ax=axes[0,0];y=np.arange(3)
for typ,c,off,label in [('contact',teal,-.17,'触限'),('reversal',blue,.17,'反转')]:
    v=[float(B['raw',l][typ])*100 for l in lims];ax.barh(y+off,v,height=.28,color=c)
    for j,n in enumerate(v):ax.text(n+1,j+off,f'{n:.1f}',va='center',color=c,fontsize=10)
    x=float(B['CR','128'][typ])*100;ax.axvline(x,ls='--',color=c)
    ax.text(x,-.65,label+f'目标 {x:.1f}',ha='center',color=c,fontproperties=font,fontsize=11)
ax.set_yticks(y,[l+' mm' for l in lims]);ax.set_xlim(0,80);ax.set_ylim(2.55,-1)
ax=axes[0,1];y=np.arange(5)
for method,c,off in [('raw',blue,-.16),('CR',teal,.16)]:
    v=[float(D[method,'avg',m]['L']) for m in models]
    ax.barh(y+off,v,color=c,height=.28)
    for j,n in enumerate(v):ax.text(n+.02,j+off,f'{n:.3f}',va='center',color=c,fontsize=9)
ax.set_yticks(y,models);ax.set_xlim(0,1.32);ax.invert_yaxis()
for x,s,c in [(.83,'■  未匹配',blue),(.83,'■  主匹配',teal)]:ax.text(x,.96 if c==blue else .85,s,color=c,transform=ax.transAxes,fontproperties=font,va='top')
ax=axes[1,0]
ax.grid(False)
A=np.array([[float(D['CR',l,m]['L']) for l in lims] for m in models])
ax.imshow(A,cmap='Blues',aspect='auto',vmin=.55,vmax=1.8)
for (r,c),v in np.ndenumerate(A):ax.text(c,r,f'{v:.3f}',ha='center',va='center',color='white' if v>1.25 else navy)
ax.set_yticks(y,models);ax.set_xticks(range(3),[l+' mm' for l in lims])
ax=axes[1,1];ax.axvline(0,color=navy,lw=1.2)
for i,k in enumerate(['2701','2702','2703','mean','KR']):
    r=E['KR' if k=='KR' else 'CR','avg'];v=float(r['mean' if i>=3 else k]);c=teal if v>0 else rust
    if i>=3:ax.plot([float(r['lo']),float(r['hi'])],[i,i],color=c,lw=2)
    ax.scatter(v,i,color=c,s=50,zorder=4);ax.text(v+(.045 if i>=3 else .012),i,f'{v:+.3f}',va='center',color=c)
ax.set_yticks(y,['种子 2701','种子 2702','种子 2703','主匹配','细匹配'],fontproperties=font);ax.set_xlim(-.26,.23);ax.set_ylim(4.5,-.5)
text(.04,.054,'主匹配按触限和反转分组，细匹配进一步区分触限动作数。右下图正值表示 JEPA 占优，线段为固定权重下的场景 95% 配对区间。',11,gray)
plt.savefig('results.png',dpi=138);plt.savefig('preview.png',dpi=77)
