import csv,statistics as stats
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
root=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(root/'metrics.csv')))
assert len(rows)==138
fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey='col')
cols=['mass_mae_kg','friction_mae']
steps=[1,2,4,8,16]
with open(root/'summary.csv','w') as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow(['mode','model','frames','seeds','mass_mae_kg','mass_sd','friction_mae','friction_sd'])
 for i,mode in enumerate(['known','hidden']):
    for model,color in zip(['JEPA','MLP','GRU','Random','Raw','Mean'],['#00877d','#4961ce','#c25422','#8b528f','#738797','#343e4c']):
        values=[]
        for h in steps:
            sub=[r for r in rows if r['mode'] in (mode,'both') and r['model']==model and int(r['frames'])==h]
            assert len(sub)==(1 if model in ('Raw','Mean') else 3)
            v=[]
            for col in cols:
                nums=[float(r[col]) for r in sub]
                v.extend([stats.mean(nums),stats.stdev(nums) if len(nums)>1 else ''])
            if h==1:assert abs(v[0]-.433333333)<1e-5 and abs(v[2]-.12)<1e-5
            w.writerow([mode,model,h,len(sub),*v]);values.append(v)
        print(mode,model,[round(z[0],4) for z in values],[round(z[2],4) for z in values])
        for j in range(2):
            a=axes[i,j]
            a.plot(range(5),[z[j*2] for z in values],label=model,color=color,marker='o' if model!='Mean' else '',ls='--' if model in ('Mean','Raw','Random') else '-',lw=2)
            a.set_xticks(range(5),steps)
            a.spines[['top','right']].set_visible(False);a.grid(alpha=.2)
            a.set_title(('Force observed' if not i else 'Force hidden')+'  /  '+['Mass MAE (kg)','Friction MAE'][j],loc='left')
            if i:a.set_xlabel('Position samples (20 ms apart)')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=6,frameon=False)
fig.tight_layout(rect=(0,0,1,.93))
fig.savefig(root/'history.png',dpi=165)
