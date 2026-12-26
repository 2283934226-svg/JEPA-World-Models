"""Check reported outcomes against per-action simulation logs using Python 3."""
import json, csv
from pathlib import Path
root = Path(__file__).resolve().parents[1]

def read(path):
    with (root / path).open() as f:
        return list(csv.DictReader(f)) if path.endswith('.csv') else list(map(json.loads, f))

for v in ['jepa-v10', 'jepa-v11']:
    raw, old = [read(v + '/' + name + '.jsonl') for name in ('test', 'test_original')]
    assert len(raw) == len(old) == 105
    assert all(a[k] == b[k] for a,b in zip(raw, old) for k in ('spawn','target','mu','v'))
    for i, r in enumerate(read(v+'/scores.csv')):
        assert sum(x['passed'] for x in raw[i::7]) == int(r['strict_success'])
        assert sum(x['reason']=='penetration limit' for x in raw[i::7]) == int(r['overlap_failures'])
    print(v, '105 paired trials OK')

for version, width, cases in [(12,4,9),(13,8,18)]:
    v = 'jepa-v%d/' % version
    raw = read(v+'test.jsonl')
    paired = read(v+'paired.csv')
    assert len(raw)==288 and len(paired)==(72 if version==12 else 144)
    assert all(x['actual_mu'] in (None,x['mu']) for x in raw)
    methods = ['NN','V12'] if version==12 else ['V12','V12_new_actions','fixed','V13']
    for method in methods:
        trials = paired if version==12 else [r for r in paired if r['method']==method]
        assert len(trials)*width==288
        wins = fails = coverage = 0
        for i,r in enumerate(trials):
            group = raw[width*i:width*(i+1)]
            assert i%cases == int(r['case'])
            x = group[int(r[method+'_plan' if version==12 else 'plan'])]
            assert str(x['passed'])==r[method+'_pass' if version==12 else 'pass']
            assert x['mass']==float(r['mass']) and x['mu']==float(r['mu'])
            if version==12:
                assert ''.join(str(int(a['passed'])) for a in group)==r['success_mask']
            else:
                assert x['reason']==r['reason']
            wins += x['passed']
            fails += x['reason']=='penetration limit'
            start = 4 if version==13 and method=='V12' else 0
            coverage += any(a['passed'] for a in group[start:start+4])
        total, = [s for s in read(v+'scores.csv') if s['method']==method and s['object'].lower()=='all']
        assert [wins,fails,coverage]==[int(total[k]) for k in (('first','overlap','all4_coverage') if version==12 else ('success','overlap','any4'))]
        print(v, method, 'success / penetration / coverage',wins,fails,coverage)
