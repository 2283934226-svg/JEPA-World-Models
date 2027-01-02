"""Overview generated from released tables. Run with Matplotlib and Noto CJK."""
import csv,numpy as np,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
def table(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
ink='#11374f';gray='#46637a';orange='#c44c22';green='#00796d';blue='#366aa6';grid='#d9e4ec'
plt.rcParams.update({'font.size':11,'text.color':ink,'xtick.color':gray,'ytick.color':ink})
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
r={x['model']:x for x in table('summary') if x['zone']=='single'}
e={(x['model'],x['zone']):x for x in table('effects') if x['metric']=='contrast'}
p=table('physics')[0];m='GRU-JEPA'
fig,axes=plt.subplots(2,2,figsize=(14,9.4))
fig.subplots_adjust(left=.107,right=.966,top=.81,bottom=.158,wspace=.39,hspace=.62)
def text(x,y,s,size=12,c=gray,f=font):fig.text(x,y,s,fontsize=size,color=c,fontproperties=f)
text(.04,.924,'4F-8    /    两档外力下都只有轻滑块触限，模型错在了哪里？',21,ink,bold)
text(.04,.872,'3,200 组新开发场景    ·    主分析覆盖 499 个孪生组、613 个组合    ·    同一初态分别施加 4.5 N 和 5 N，各 160 ms',13)
for j,(a,t) in enumerate(zip(axes.flat,['01    加力后，终点位移改变多少？（mm）','02    哪一块对高估的贡献更大？（mm）','03    用仿真真值替换一块的预测（mm）','04    轻块贡献减重块贡献（GRU-JEPA，mm）'])):
    a.set_title(t,loc='left',fontproperties=bold,fontsize=13,pad=17)
    a.spines[:].set_visible(False);a.tick_params(length=0,pad=6);a.set_axisbelow(True)
    a.grid(axis='x',color=grid);a.axvline(0,color=gray,lw=.9)
a=axes[0,0];a.set_yticks([0,1,2],['轻块','重块','绝对间距'],fontproperties=font)
a.set_xlim(-5.65,5.65);a.set_ylim(2.52,-.99)
for row,col,label,off,p0 in [(p,ink,'MuJoCo',-.16,-4.3),(r[m],orange,'GRU-JEPA',.16,1.0)]:
    a.text(p0,-.7,'● '+label,color=col,fontproperties=font)
    for j,k in enumerate(['light_d','heavy_d','delta']):
        v=float(row[k]);pos=j+off
        a.barh(pos,v,color=col,height=.25)
        a.text(v+(.13 if v>=0 else -.13),pos,f'{v:+.2f}',ha='left' if v>=0 else 'right',va='center',color=col)
def point(a,j,row):
    v,l,h=[float(row[k]) for k in ['mean','lo','hi']]
    c=orange if l>0 else blue if h<0 else ink
    a.errorbar(v,j,xerr=[[v-l],[h-v]],fmt='o',color=c,lw=2,ms=7,capsize=4)
    a.text(h+.12,j,f'{v:+.2f}',va='center',color=c)
a=axes[0,1];a.set_xlim(-2.15,4.15);a.set_ylim(4.5,-.5);a.set_yticks(range(5),models)
for j,name in enumerate(models):point(a,j,e[name,'single'])
a.set_xlabel('← 重块更大                          轻块更大 →',fontproperties=font)
a=axes[1,0];a.set_yticks(range(5),models);a.set_ylim(4.65,-1.25);a.set_xlim(0,6.65)
for j,name in enumerate(models):
    for key,title,off,c,x in [('mae','原始',-.29,ink,.04),('fixL_mae','替换轻块',0,green,1.84),('fixH_mae','替换重块',.29,blue,4.23)]:
        if j==0:a.text(x,-.82,'■ '+title,color=c,fontproperties=font)
        v=float(r[name][key]);a.barh(j+off,v,height=.16,color=c)
        a.text(v+.07,j+off,f'{v:.2f}',color=c,va='center',fontsize=8.8)
a.set_xlabel('间距变化的平均绝对误差，越低越好',fontproperties=font)
a=axes[1,1];a.set_xlim(-1.25,4.3);a.set_ylim(3.6,-.6)
a.set_yticks(range(4),['101–130 ms  (91)','131–160 ms  (522)','两档近静止  (59)','其余组合  (554)'],fontproperties=font)
a.axhline(1.5,color=grid,ls='--')
for j,key in enumerate(['middle','late','post_still','post_moving']):point(a,j,e[m,key])
a.set_xlabel('上两行为 4.5 N 首次触限时刻，下两行为事后分层',fontproperties=font)
text(.04,.067,'图 02、04 显示轻块增量高估减去重块增量低估，横线为按孪生组配对重采样的 95% 区间。图 03 使用真值，仅用于定位误差。',11.5)
text(.04,.027,'近静止要求轻块在两档下末 20 ms 净位移绝对值均不超过 0.10 mm，且终速绝对值均不超过 0.01 m/s。',11.5)
fig.savefig('results.png',dpi=160)
