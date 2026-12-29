import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt,csv
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':11})
a=list(csv.DictReader(open('summary.csv')))
fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True)
for ax,(task,title) in zip(axs,[('mass','质量'),('mu','摩擦系数'),('next','未来 80 ms 接触切向速度')]):
 rows=[r for r in a if r['cohort']=='common' and r['module']=='multi' and r['target']==task]
 for name,label,color in zip(['JEPA','MLP','random','raw'],['JEPA','MLP','随机初始化','原始输入'],['#00796b','#d05722','#7662a8','#496277']):
    ax.plot([int(x['ms']) for x in rows],[float(x[name+'_r2']) for x in rows],label=label,lw=2,marker='o',ms=3,color=color,ls='--' if name in ('raw','random') else '-')
 ax.axvspan(640,1440,color='#edf4fa',zorder=-1);ax.set_xlim(0,1440);ax.axhline(0,color='#aaa',lw=.7);ax.spines[:].set_visible(False)
 ax.set_title(title,loc='left',fontsize=12,weight='bold');ax.grid(axis='y',alpha=.2);ax.set_ylabel('折外 R²')
axs[-1].set_xticks(range(0,1441,160));axs[-1].set_xlabel('起抬后时间 (ms)    |    浅蓝色区域为搬运阶段')
fig.suptitle('同一批 321 条持续搬运轨迹  ·  多时间尺度状态编码器',x=.09,ha='left',weight='bold',fontsize=16)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=4,loc='upper left',bbox_to_anchor=(.08,.94),frameon=False)
fig.subplots_adjust(top=.84,bottom=.1,hspace=.42,left=.10,right=.96)
fig.savefig('temporal.png',dpi=135)
