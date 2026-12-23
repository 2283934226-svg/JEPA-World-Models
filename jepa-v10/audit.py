import json,csv,statistics
from collections import Counter
names=['front','middle','near','reference','v9front','v9middle','v9near']
def offset(x):
    a=[dist for phase,dist in x if phase=='Carry']
    return round(statistics.median(a),1) if a else ''
def read():
    rows=list(map(json.loads,open('test.jsonl')))
    n=len(names)
    assert len(rows)==15*n
    for k,r in enumerate(rows):
        assert all(r[key]==rows[k//n*n][key] for key in ['spawn','target','mu'])
    return rows
if __name__=='__main__':
    rows=read()
    n=len(names)
    with open('paired.csv','w') as f:
        w=csv.writer(f);keys='mu both_air both_contact both_carry both_placed passed reason max_overlap_mm max_relative_slip_mm opposed_ms opposed2 external_support_ms external2'.split()
        w.writerow(['scene','method','aim_shift_mm','contact1_mm','contact2_mm',*keys])
        for k,r in enumerate(rows):w.writerow([1+k//n,names[k%n],round(r['v'][0],1),*map(offset,r['offsets']),*[r.get(i,'') for i in keys]])
    with open('scores.csv','w') as f:
        w=csv.writer(f);w.writerow(['method','test_count','joint_air_350ms','joint_carry_880ms','joint_carry_and_placed','strict_success','overlap_failures'])
        for i,name in enumerate(names):
            g=rows[i::n]
            line=[name,len(g),sum(x['both_air']>=350 for x in g),sum(x['both_carry']>=880 for x in g),sum(x['both_carry']>=880 and x['both_placed'] for x in g),sum(x['passed'] for x in g),sum(x['reason']=='penetration limit' for x in g)]
            print(line);w.writerow(line)
