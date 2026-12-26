from pathlib import Path
import difflib
out=[]
for name in ('search_lib','search_multi','eval_novel','multi'):
    p=Path('../omnihand-vla')/(name+'.py')
    a=p.read_text()
    b=a.replace('a[13:16] += rng.normal(0, 3, 3)','a[13:16] += rng.normal(0, 0.003, 3)  # translation is in metres')
    if name=='eval_novel':
        b=b.replace('def scenes(obj):','def scenes(obj, seed=82000):').replace('cases(82000 + obj','cases(seed + obj').replace('sc = scenes(obj)','sc = scenes(obj, seed=187000)')
    if name=='multi':
        b=b.replace('        m.geom(f"{name}_geom").friction','        m.geom(f"{name}_geom").priority[0] = 1\n        m.geom(f"{name}_geom").friction')
    assert b!=a
    compile(b,str(p),'exec')
    out+=list(difflib.unified_diff(a.splitlines(True),b.splitlines(True),'a/omnihand-vla/'+p.name,'b/omnihand-vla/'+p.name))
Path('legacy-fixes.patch').write_text(''.join(out))
