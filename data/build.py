"""Build intervention pairs from archived development data, using only Python 3."""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'data'
ACTIONS = ['immediate', 'thumb_roll_plus_0.04rad', 'middle_pip_minus_0.04rad',
           'wrist_roll_plus_5deg', 'delay_80ms', 'ring_pip_plus_0.06rad']
SOURCES = ['linear_probe/labels.csv', 'linear_probe/metrics.csv', 'temporal_probe/summary.csv',
           'temporal_probe/paired.csv', 'collapse2/summary.csv', 'counter3/predictions.csv',
           'candidates4/validation.csv']
SOURCES += [f'counter3/raw/{i:03}.json' for i in range(144)]


def export(name, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    payload = buf.getvalue().encode()
    dest = OUTPUT / name
    if '--check' in sys.argv:
        if dest.read_bytes() != payload:
            raise ValueError(f'Changed table: {name}')
    else:
        dest.write_bytes(payload)
    print(name, len(rows))


def main():
    inventory = []
    for path in SOURCES:
        payload = (ROOT / path).read_bytes()
        inventory.append(dict(path=path, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
    with (ROOT / 'counter3/predictions.csv').open() as handle:
        predictions = {}
        for row in csv.DictReader(handle):
            key = int(row['case']), int(row['action']), row['model']
            assert key not in predictions
            predictions[key] = row
    pairs = []
    for case in range(144):
        doc = json.loads((ROOT / f'counter3/raw/{case:03}.json').read_text())
        rows = doc['rows']
        base = rows[0]
        assert doc['id'] == case and [r['a'] for r in rows] == list(range(6))
        assert base['state'] and all(r['state'] == base['state'] and r['x'] == base['x'] for r in rows)
        for j, r in enumerate(rows):
            actual = predictions[case, j, 'actual']
            assert actual['obj'] == doc['obj']
            assert all(r[k] == float(actual[k]) for k in ('ok', 'risk', 'stable'))
            if not j:
                continue
            pair = dict(case=case, object=doc['obj'], pose=doc['pose'], mass_g=doc['scene'][4],
                        friction=doc['scene'][5], state_sha256=base['state'], action_id=j,
                        intervention=ACTIONS[j], baseline_ok=base['ok'], intervention_ok=r['ok'])
            for k in ('ok', 'risk', 'stable'):
                pair['delta_'+k] = r[k] - base[k]
                for model in ('JEPA', 'MLP'):
                    def probability(a):
                        return mean(float(predictions[case, a, model+str(s)][k]) for s in (2701,2702,2703))
                    pair[model+'_delta_p_'+k] = round(probability(j) - probability(0), 8)
            pairs.append(pair)
    assert len({p['state_sha256'] for p in pairs}) == 144
    assert sum(abs(p['delta_ok']) for p in pairs) == 63
    wrist = [p for p in pairs if p['action_id'] == 3]
    assert [sum(p['delta_ok'] == sign for p in wrist) for sign in (1,-1)] == [19,5]
    assert sum(p['delta_ok'] == -1 and p['JEPA_delta_p_ok'] < 0 for p in wrist) == 0
    export('sources.csv', inventory)
    export('intervention_pairs.csv', pairs)


if __name__ == '__main__':
    main()
