import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,numpy as np
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
d=np.load('data.npz')
p=d['position'][601:]
gap=abs(p[:,:,0,-1]-p[:,:,1,-1])
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
x=np.arange(9)
for shift,v,c,name in [(-.18,np.load('unlimited.npy'),'#9eb4cf','无限位'),(.18,gap,'#007e79','118 mm 软限位')]:
    hist=np.bincount(v.argmax(1),minlength=10)
    assert hist[9]==0
    bars=a.bar(x+shift,hist[:9],.36,color=c,label=name)
    a.bar_label(bars,labels=[str(k) if k else '' for k in hist[:9]],padding=3)
a.set(xticks=x,xticklabels=1+x*.5,ylim=(0,115),xlabel='外力（N）  ·  保持原力在两组中均未最优',ylabel='场景数（共 120 对）')
a.legend(frameon=False)
a.set_title('限位改变了 56 对滑块的最优外力',loc='left',pad=14)
rows=list(csv.DictReader(open('policies.csv')))
for i,n in enumerate(['nearest','MLP','MLP-JEPA','GRU','GRU-JEPA','fixed5','farthest']):
    v=[float(r['optimal'])*100 for r in rows if r['method'].split('_')[0]==n and float(r['cost_weight'])==0]
    b.barh(i,np.mean(v),color='#db773c' if '-' in n else '#007e79' if len(v)==3 else '#9eb4cf',height=.64)
    b.text(np.mean(v)+1,i,'%.2f%%'%np.mean(v),va='center')
b.set(yticks=range(7),yticklabels=['历史最近邻','MLP','MLP-JEPA','GRU','GRU-JEPA','固定 5 N','最大力变化'],xlim=(0,87),xlabel='最优外力命中率（%）  ·  网络取三个种子的平均值')
b.invert_yaxis()
b.set_title('有软限位时，最近邻选力最准确',loc='left',pad=14)
fig.savefig('results.png',dpi=165)
