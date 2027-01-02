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
E={(r['source'],r['reference'],r['metric']):r for r in read('effects')}
D={r['method']:r for r in read('diagnostics') if r['zone']=='single' and r['seed']=='avg'}
S={(r['method'],r['zone']):r for r in read('summary')}
fig,axes=plt.subplots(2,2,figsize=(14,9.7))
fig.subplots_adjust(left=.115,right=.966,top=.81,bottom=.14,wspace=.42,hspace=.62)
def text(x,y,s,size=12,c=gray,f=font):fig.text(x,y,s,fontsize=size,color=c,fontproperties=f)
text(.04,.925,'4F-9    /    模型能读出触限信息，能预测加力的后果吗？',22,ink,bold)
text(.04,.876,'3,200 个新孪生组拟合探针    ·    另 3,200 组独立评测    ·    冻结四种网络    ·    三个种子与八次配对测量',13)
titles=['01    轻滑块触限的平衡准确率（%）','02    历史相同，哪一个世界会触限？','03    轻块终点剩余行程的平均绝对误差（mm）','04    两档均仅轻块触限时的 GRU-JEPA 表现']
for j,(a,title) in enumerate(zip(axes.flat,titles)):
    a.set_title(title,fontproperties=bold,fontsize=13,loc='left',pad=16)
    a.spines[:].set_visible(False);a.tick_params(length=0,pad=6)
    a.set_axisbelow(True);a.grid(axis='x',color=grid)
order=['raw','MLP_random','GRU_random','MLP','MLP-JEPA','GRU','GRU-JEPA']
rows=['原始输入','随机 MLP','随机 GRU',*order[3:]]
def color(m):return green if 'JEPA' in m else ink if m in ['GRU','MLP'] else gray
for a,key in zip(axes[0],['BA','twins']):
    a.set_yticks(range(7),rows,fontproperties=font);a.set_ylim(6.5,-.5)
    for j,m in enumerate(order):
        v,l,h=[100*float(E[m,'',key][k]) for k in ['mean','lo','hi']]
        c=color(m)
        a.errorbar(v,j,xerr=[[v-l],[h-v]],fmt='o',color=c,lw=2,capsize=3)
        a.text(h+(.05 if key=='BA' else .28),j,f'{v:.2f}',va='center',color=c,fontsize=10.5)
a=axes[0,0];a.set_xlim(95.85,98.15);a.set_xticks([96,96.5,97,97.5,98])
a.set_xlabel('全部 38,400 个动作条件，横轴局部放大',fontproperties=font)
a=axes[0,1];a.set_xlim(84,98.5);a.set_xlabel('1,121 对结果不同的孪生世界，排序正确率（%）',fontproperties=font)
a=axes[1,0];a.set_yticks(range(4),order[3:]);a.set_ylim(3.55,-1.05);a.set_xlim(0,4.3)
for j,m in enumerate(order[3:]):
    for c,k,o in [(blue,m+'_native',-.17),(green,m,.17)]:
        val=float(E[k,'','light_mae']['mean'])
        a.barh(j+o,val,height=.25,color=c)
        a.text(val+.08,j+o,f'{val:.2f}',color=c,va='center',fontsize=10.5)
a.text(.03,-.68,'■ 原模型终点换算',color=blue,fontproperties=font)
a.text(2.24,-.68,'■ 表征线性回归',color=green,fontproperties=font)
a.set_xlabel('同一评测集，误差越低越好',fontproperties=font)
a=axes[1,1];a.set_xlim(0,110);a.set_ylim(2.65,-.55)
a.set_yticks(range(3),['两档触限\n均判对','原模型\n识别反转','连续探针\n识别反转'],fontproperties=font)
v=[float(D['GRU-JEPA']['both_contacts']),float(D['GRU-JEPA']['native_recall']),float(S['GRU-JEPA','single']['rev_recall'])]
for j,(x,c) in enumerate(zip(v,[green,blue,orange])):
    a.barh(j,x*100,color=c,height=.49)
    a.text(x*100+1.3,j,f'{x:.2%}',va='center',color=c)
a.set_xlabel('649 个组合，全部发生真实反转（%）',fontproperties=font)
text(.04,.065,'上排用分类探针读出触限信息，横线为按孪生组重采样的 95% 区间。图 02 只比较同一对中的分数高低，不要求双方均判对。',11.5)
text(.04,.026,'下排用另一组线性探针预测剩余行程。图 04 第一行是触限识别，后两行是间距变化方向，问题和判据不同。',11.5)
fig.savefig('results.png',dpi=160)
