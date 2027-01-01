import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy='#153653';teal='#007b76';rust='#bd5332';blue='#51779c';gray='#496880';pale='#e0e8ed'
plt.rcParams.update({'text.color':navy,'axes.labelcolor':navy,'xtick.color':gray,'ytick.color':navy,'font.size':11})
D={(r['domain'],r['model'],r['condition']):r for r in csv.DictReader(open('summary.csv'))}
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
def val(d,m,k='real',a='L'):return float(D[str(d),m,k][a])
def arr(k,a):return [val('unseen',m,k,a) for m in models]
def label(a,txt,x,y,col=navy,size=12,**kw):a.text(x,y,txt,color=col,fontproperties=font,fontsize=size,**kw)
fig,axes=plt.subplots(2,2,figsize=(14,8.9),gridspec_kw={'width_ratios':[1.12,1]})
fig.subplots_adjust(left=.108,right=.971,bottom=.116,top=.82,hspace=.56,wspace=.27)
fig.text(.033,.935,'4F-4    /    限位信息能改善未见边界下的选力吗？',fontproperties=font,fontsize=22)
fig.text(.034,.884,'MuJoCo   ·   200 组开发场景   ·   3 个种子   ·   10 个候选力   ·   插值 128、152 mm，外推 180 mm',fontproperties=font,color=gray,fontsize=13)
for a in axes.flat:
    for s in a.spines.values():s.set_visible(False)
    a.tick_params(length=0,pad=7);a.set_axisbelow(True)
for a,txt in zip(axes.flat,['A   未见三档平均选力损失（mm）　越低越好','B   提供真实限位时的损失（mm）','C   真实限位下动作效应的方向余弦均值','D   GRU-JEPA 的幅度比与方向余弦中位数']):
    a.set_title(txt,loc='left',pad=14,fontproperties=font,fontsize=14)
a=axes[0,0]
for j,(k,col,l) in enumerate(zip(['real','hidden','shuffled'],[teal,blue,rust],['真实','隐藏','打乱'])):
    vals=arr(k,'L')
    for i,v in enumerate(vals):
        y=i+(j-1)*.23
        a.barh(y,v,height=.186,color=col)
        a.text(v+.022,y,f'{v:.3f}',fontsize=9.4,va='center',color=col)
    label(a,'● '+l,.68+j*.36,-.63,col,11)
a.set_xlim(0,2.04);a.set_ylim(4.5,-.78);a.set_yticks(range(5),models);a.grid(axis='x',color=pale)
a=axes[0,1];x=np.arange(3)
fixed={int(r['limit']):float(r['five_N_loss']) for r in csv.DictReader(open('physical.csv'))}
for i,(k,col) in enumerate(zip(['GRU','GRU-JEPA','10NN','5 N'],[blue,teal,rust,'#8f97a2'])):
    vals=[val(l,k) if k!='5 N' else fixed[l] for l in [128,152,180]]
    a.bar(x+(i-1.5)*.188,vals,width=.169,color=col,label=k)
a.set_xticks(x,['128 mm','152 mm','180 mm']);a.set_ylim(0,2.4);a.grid(axis='y',color=pale);a.legend(frameon=False,loc='upper right',ncol=2,fontsize=10)
a=axes[1,0]
for j,(k,col,l) in enumerate(zip(['cos_active_mean','cos_mean'],[rust,teal],['触限动作对','全部动作对'])):
    for i,v in enumerate(arr('real',k)):
        if j==0:a.plot([v,arr('real','cos_mean')[i]],[i,i],linewidth=2,color='#bdcdd7')
        a.scatter(v,i,s=47,color=col,zorder=3)
        a.text(v+(.011 if j else -.011),i,f'{v:.3f}',color=col,ha='left' if j else 'right',va='center',fontsize=10)
    label(a,'● '+l,.705+j*.125,-.6,col,11)
a.set_yticks(range(5),models);a.set_ylim(4.45,-.75);a.set_xlim(.59,1.039);a.grid(axis='x',color=pale)
a=axes[1,1];a.axis('off')
for j,v in enumerate([['限位输入','幅度比','方向余弦','命中率']]+[[l,f"{val('unseen','GRU-JEPA',k,'mag'):.4f}",f"{val('unseen','GRU-JEPA',k,'cosine'):.4f}",f"{val('unseen','GRU-JEPA',k,'hit')*100:.2f}%"] for k,l in zip(['real','hidden','shuffled'],['真实','隐藏','打乱'])]):
    y=.98-.18*j
    a.add_patch(plt.Rectangle((0,y-.17),1,.17,color=navy if not j else ('#e6f5f2' if j==1 else '#eff4f7'),transform=a.transAxes))
    for i,s in enumerate(v):label(a,s,.115+i*.255,y-.085,'white' if not j else navy,12,transform=a.transAxes,ha='center',va='center')
label(a,'两个中位数都接近 1，但错误限位下选力损失仍会上升。',0,.113,gray,11,transform=a.transAxes)
fig.text(.034,.033,'动作效应使用两块滑块的终点位移差向量。触限指一对候选动作中至少一条轨迹激活上限。10NN 的三个种子仅对应测量噪声。',fontproperties=font,color=gray,fontsize=11)
fig.savefig('results.png',dpi=120)
