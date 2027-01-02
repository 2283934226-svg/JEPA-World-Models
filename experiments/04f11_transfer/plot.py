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
E={(r['zone'],r['model'],r['variant'],r['metric']):r for r in read('effects')}
def get(m,v,k,z='main'):
    r=E[z,m,v,k]
    return np.array([float(r[f]) for f in ('mean','lo','hi')])*(1 if k in ('loss','mae') else 100)
fig,axes=plt.subplots(2,2,figsize=(14.6,9.7))
fig.subplots_adjust(left=.126,right=.956,top=.798,bottom=.143,wspace=.465,hspace=.72)
def text(x,y,s,sz=12,c=gray,f=font):fig.text(x,y,s,fontsize=sz,color=c,fontproperties=f)
text(.04,.926,'4F-11    /    触限判断准确，为什么仍然选错外力？',22,ink,bold)
text(.04,.877,'6,400 组独立场景   ·   主集 842 对，来自 818 组   ·   原模型与触限探针冻结   ·   3 个种子，8 次配对测量',13)
names=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
def setup(ax,title,labels,lim):
    ax.set_title(title,fontproperties=bold,fontsize=14,loc='left',color=ink,pad=22)
    ax.spines[:].set_visible(False);ax.grid(axis='x',color=grid);ax.set_axisbelow(True)
    ax.set_yticks(range(len(labels)),labels,fontproperties=font);ax.tick_params(length=0,pad=8)
    ax.set_xlim(0,lim);ax.set_ylim(len(labels)-.5,-.5)
def mark(ax,values,y,color,fmt='.1f'):
    x,l,h=values
    ax.errorbar(x,y,xerr=[[x-l],[h-x]],fmt='o',ms=6,color=color,capsize=3)
    ax.text(h+.019*ax.get_xlim()[1],y,format(x,fmt),va='center',color=color,fontsize=10)
def legend(ax,items):
    for x,label,c in items:ax.text(x,1.04,'● '+label,transform=ax.transAxes,fontproperties=font,color=c,fontsize=11)
a,b,c,d=axes.flat
setup(a,'A    同一批难例，响应方向正确率（%）',names,116)
legend(a,[(.02,'触限排序',green),(.39,'选力响应',orange)])
for j,m in enumerate(names):
    mark(a,get(m,'raw','hit_R'),j-.155,green)
    mark(a,get(m,'raw','R'),j+.155,orange)
setup(b,'B    两边都选对的比例（%）',names,16)
legend(b,[(.02,'原模型',blue),(.33,'减去参考分差',orange)])
for j,m in enumerate(names):
    mark(b,get(m,'raw','U'),j-.155,blue,'.2f')
    mark(b,get(m,'offset','U'),j+.155,orange,'.2f')
setup(c,'C    GRU-JEPA 终点替换后的双侧选对率（%）',['原模型','替换轻块','替换重块','替换两块'],120)
for j,k in enumerate(['raw','true_light','true_heavy','true_both']):
    val=get('GRU-JEPA',k,'U')
    c.barh(j,val[0],height=.46,color=[blue,green,orange,'#aac0cc'][j])
    c.text(val[0]+2,j,f'{val[0]:.2f}',va='center',color=ink,fontsize=11)
setup(d,'D    全体场景的平均选力损失（mm）↓',names,1.07)
legend(d,[(.02,'原模型',blue),(.33,'减去参考分差',orange)])
for j,m in enumerate(names):
    mark(d,get(m,'raw','loss','all'),j-.155,blue,'.3f')
    mark(d,get(m,'offset','loss','all'),j+.155,orange,'.3f')
text(.04,.065,'前三图为最优外力相反、5 N 下仅一侧轻块触限的主集。右下覆盖全部 19,200 对。横线为按组配对重采样的 95% 区间。',11)
text(.04,.031,'真实终点替换仅用于定位错误。触限探针独立评分，不参与原模型选力。10NN 的探针输入为预测余量。',11)
fig.savefig('results.png',dpi=150)
