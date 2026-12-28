from pathlib import Path
import zipfile
p='../OmniHand3-Lift-Gate-20261228.zip'
with zipfile.ZipFile(p,'w',8,compresslevel=4) as z:
 for f in Path('.').glob('*'):
    if f.is_file() and f.suffix not in ['.log','.pid'] and f.name not in ['stats.py','diag.py']:z.write(f,'lift_gate/'+f.name)
 for f in ['pose_risk/early_choices.json','omnihand-vla/lib_library.npy','omnihand-vla/lib_meta.json','omnihand-vla/lib_cov.npy']:z.write('../'+f,f)
with zipfile.ZipFile(p) as z:assert z.testzip()==None
