from pathlib import Path
import zipfile,hashlib
p='../OmniHand3-Physical-IDM-20261228.zip'
files={f'idm_physics/{x.name}':x for x in Path('.').glob('*') if x.suffix in ('.md','.pt','.csv','.py','.json','.jsonl','.sh','.webm') and x.name not in ['interim.py','inspect_force.py','quick.py','picks.py']}
for x in ['pose_risk/early_choices.json','omnihand-vla/lib_cov.npy','omnihand-vla/lib_meta.json','omnihand-vla/lib_library.npy']:files[x]=Path('../'+x)
with zipfile.ZipFile(p,'w',8,compresslevel=4) as z:
 for dest,x in files.items():z.write(x,dest)
 z.writestr('SHA256SUMS',''.join(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+dest+'\n' for dest,x in files.items()))
with zipfile.ZipFile(p) as z:
 assert z.testzip()==None
 for l in z.read('SHA256SUMS').decode().splitlines():
    h,k=l.split();assert hashlib.sha256(z.read(k)).hexdigest()==h
 print('verified',len(files))
