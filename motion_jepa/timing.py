from analyze import *
info=[]
for s in ['new','old','probe']:
    path=Path('probe.jsonl' if s=='probe' else 'closed_'+s+'.jsonl')
    if not path.exists():continue
    data=list(map(json.loads,path.open()))
    if len(data)!=(216 if s=='probe' else 864):continue
    if s=='probe':save('probe_summary',[dict(mode=m,**metrics([r for r in data if r['mode']==m])) for m in modes])
    for sh in sorted(set(r['shape'] for r in data if r['shape'].startswith(('ellipsoid','cap','oval')))):
        for m in modes:
            a=[r for r in data if r['mode']==m and r['shape']==sh]
            def cross(r):
                return next((t[0] for t in r['trace'] if np.linalg.norm(t[1:3])>=5),None)
            def adjusted(r):
                return next((t[0] for t in r['trace'] if max(abs(t[5]-1),abs(t[6]-1))>.001),None)
            move=[r for r in a if cross(r)!=None]
            info.append(dict(split=s,shape=sh,mode=m,N=len(a),wins=sum(r['passed'] for r in a),shift5=len(move),by_start=sum(cross(r)==0 for r in move),before_both=sum(None in r['first'] or max(r['first'])>cross(r) for r in move),before_adjust=sum(adjusted(r)==None or adjusted(r)>=cross(r) for r in move),median_shift_ms=pct([cross(r) for r in move]),median_adjust_ms=pct([adjusted(r) for r in a if adjusted(r)!=None])))
save('timing',info)
