import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p
from matplotlib.font_manager import FontProperties
import numpy as np,csv
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
rows=[r for r in csv.DictReader(open('summary.csv')) if r['model'] in ['GRU-JEPA','10NN']]
navy='#12354c';green='#008071';orange='#bf6236';gray='#607b8b'
p.rcParams.update({'text.color':navy,'axes.labelcolor':navy,'xtick.color':gray,'ytick.color':navy})
fig,ax=p.subplots(1,3,figsize=(14,4.6),gridspec_kw={'width_ratios':[1,1.2,1.2]})
fig.subplots_adjust(left=.1,right=.98,top=.73,bottom=.23,wspace=.38)
fig.text(.026,.9,'4F-3    /    GRU-JEPA',size=16,weight='bold')
fig.text(.236,.9,'冻结表征后的选力表现与独立限位对照',fontproperties=font,size=16)
for a in ax:
    for sp in a.spines.values():sp.set_visible(False)
    a.grid(axis='x',color='#dae6eb');a.set_axisbelow(True);a.tick_params(length=0)
for j,(key,title) in enumerate([('L','选力损失（mm） 越低越好'),('U','信息收益（mm） 正值表示有益')]):
    a=ax[j];a.set_title(title,fontproperties=font,loc='left',pad=18,size=13);a.set_ylim(4.6,-.6)
    a.set_yticks(range(5))
    a.set_yticklabels([] if j else ['原双端点','重训双端点','绝对间距','候选间距差','10NN'],fontproperties=font,size=11)
    if j:a.axvline(0,color=gray,lw=1)
    for y,r in enumerate(rows):
        v,l,h=[float(r[key+k]) for k in ('','_lo','_hi')]
        color=green if y==4 else orange if y==3 else navy
        a.errorbar(v,y,xerr=[[v-l],[h-v]],capsize=4,color=color,fmt='o',ms=6,lw=2)
        a.text(v,y-.24,f'{v:.3f}',color=color,ha='center',size=10)
    a.set_xlim((-.22,.30) if j else (0,1.65))
a=ax[2]
a.set_title('两世界无共同最优力的组数',loc='left',pad=18,fontproperties=font,size=13)
r=list(csv.DictReader(open('physics.csv')))
for i,row in enumerate(r):
    y=1-i;v=int(row['conflict']);a.barh(y,v,color=[navy,green][i],height=.34)
    a.text(0,y+.27,row['limit']+' mm',size=11);a.text(v+1.5,y,f'{v} / 200',va='center',weight='bold',size=11)
a.set_xlim(0,83);a.set_ylim(-.35,1.63);a.set_yticks([])
fig.text(.026,.064,'开发集 200 组  ·  三个种子  ·  横线为按场景配对重采样的 95% 区间  ·  左、中图使用 118 mm 限位，右图单独改变最终执行分支的限位。',size=11,fontproperties=font,color=gray)
fig.savefig('results.png',dpi=125)
