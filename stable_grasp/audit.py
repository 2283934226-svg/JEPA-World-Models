from control import *
import contact7,csv
observe=contact7.GraspEvidence.observe
def track(self,snap,rel,air):
    if air:
        for key in set(x[2] for x in snap.points):counts[key]=counts.get(key,0)+1
    observe(self,snap,rel,air)
contact7.GraspEvidence.observe=track
def verify(r):
    global counts
    counts={}
    a=control(r['ix'],r['train_seed'],r['mode'])
    assert all(a[k]==r[k] for k in ('passed','first','max_relative_slip_mm','max_overlap_mm','placement_error_mm','airborne_ms'))
    assert a['external_support_ms']==0 and a['opposed_ms']>=.8*a['airborne_ms'] and a['supporting_hand_ms']>=.88*a['airborne_ms'] and a['longest_contact_gap_ms']<=100
    return {k:a[k] for k in ['ix','mode','train_seed','airborne_ms','opposed_ms','supporting_hand_ms','longest_contact_gap_ms','external_support_ms']}|dict(contact_ms=json.dumps(counts,sort_keys=True))
if __name__=='__main__':
    rows=[r for r in map(json.loads,open('closed_new.jsonl')) if r['passed']]
    with mp.get_context('spawn').Pool(11,initializer=init_models) as pool,open('audit.csv','w') as f:
        for i,row in enumerate(pool.imap(verify,rows)):
            if not i:w=csv.DictWriter(f,row);w.writeheader()
            w.writerow(row)
            if i%20==19:status(f'Hold verification {i+1}/{len(rows)} | Cyan thumb / Yellow fingers | Q close')
