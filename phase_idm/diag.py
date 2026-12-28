import json,collections,sys,numpy as np
for arg in sys.argv[1:]:
 a=[json.loads(l) for l in open(arg+'.jsonl') if l.endswith('\n')]
 print(arg,len(a),sum(r['ok'] for r in a),sum(r['risk'] for r in a),sum(r['slip']>6 for r in a),np.mean([r['peakN'] for r in a]),np.mean([r['over_ms'] for r in a]))
 for sub in [a,[r for r in a if r['hit']=='floor/object']]:
    print(len(sub),collections.Counter(x['peak_phase'] for x in sub),sum(x['peak_phase']=='Lift' and x['peak_k']<80 for x in sub))
