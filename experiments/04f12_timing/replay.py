from pathlib import Path
from score import read,load,seeds,models
import numpy as np,json
samples=json.loads(Path('live/samples.json').read_text())
lookup={(int(r['group']),int(r['limit'])):(k,int(r['tau_ms'])) for k,r in enumerate(read('cases'))}
curves={}
for a in samples:
    a['row'],a['tau']=lookup[a['g']+1,a['level']]
for m in models[:-1]:
    curves[m]=[np.round(load('curve_'+m,s)[[a['row'] for a in samples]].transpose(0,2,1,3),5).tolist() for s in seeds]
data=dict(samples=samples,pred=json.loads(Path('live/answers.json').read_text()),curves=curves)
Path('replay.html').write_text(Path('template.html').read_text().replace('DATA_HERE',json.dumps(data,separators=(',',':'),allow_nan=False)))
