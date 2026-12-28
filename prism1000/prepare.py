from pathlib import Path
import json,numpy as np,secrets
root=Path(__file__).resolve().parent
old=json.loads((root.parent/'prism100/plan.json').read_text())
seed=secrets.randbits(48);rng=np.random.default_rng(seed)
cases=[dict(id=i,start=rng.uniform(-.0055,.0055,2).tolist(),goal=rng.uniform([-.016,.095],[.056,.145]).tolist(),yaw=float(rng.uniform(-np.pi,np.pi))) for i in range(1000)]
assert len({tuple(x['start']+x['goal']+[x['yaw']]) for x in old['cases']+cases})==1100
with (root/'plan.json').open('x') as f:json.dump(dict(old,seed=seed,cases=cases),f,indent=1)
(root/'plan.json').chmod(0o444)
print(seed)
