"""Local pre-evaluation lock. Fail closed if code or weights change."""
from pathlib import Path
import hashlib, sys, platform, json, subprocess
from datetime import datetime,timezone
import numpy as np
import torch
import mujoco

def file_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def snapshot():
    files=[Path('../../research/04F-protocol.md'),Path('RUN.md')]
    files += [Path(s+'.py') for s in ['models','physics','predict','score','lock']]
    for folder in ['train','weights','dev']:
        files+=sorted(p for p in Path(folder).glob('*') if p.is_file())
    n=json.loads(Path('dev/result.json').read_text())['planned']
    assert 600<=n<=5000 and len(list(Path('weights').glob('*.pt')))==12
    return dict(groups=n,version=[platform.python_version(),np.__version__,torch.__version__,mujoco.__version__],
                sha256={str(p):file_sha(p) for p in files},
                seed=42112,noise=42122,bootstrap=42130,primary='GRU-JEPA H-P',min_gain_mm=.05,
                secondary='GRU incremental only if H1 and mask check pass')

def validate():
    data=json.loads(Path('lock.json').read_text())
    assert data['plan']==snapshot()
    return data['plan']['groups']

if __name__=='__main__':
    assert not Path('test').exists()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    with open('lock.json','x') as f:
        json.dump(dict(created=datetime.now(timezone.utc).isoformat(),commit=commit,plan=snapshot()),f,indent=2)
    print(commit,validate())
