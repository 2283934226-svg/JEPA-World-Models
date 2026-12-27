from audit import *
import statistics as st
def summ(split):
    raw,im=check(split)
    rows=list(map(json.loads,open('closed_'+split+'.jsonl')))
    modes=['normal','blank','shuffle','remap'] if split=='old' else ['normal']
    assert len(rows)==72*len(SEEDS)*len(modes)
    output=[];shape=[];paired=[]
    for s in SEEDS:
        for mode in modes:
            g=[r for r in rows if r['mode']==mode and r['train_seed']==s]
            assert [r['ix'] for r in g]==list(range(72))
            if mode=='normal':ref=g
            for i,(a,b) in enumerate(zip(g,ref)):
                p=raw[4*i+a['j']]
                assert all(a[k]==p[k] for k in ['shape','mass','mu','rgb','case','a','seed'])
                assert not a['passed'] or (a['max_overlap_mm']<=.5 and a['placement_error_mm']<33 and a['max_relative_slip_mm']<=6)
                if mode=='remap':
                    assert b['slot']==a['slot'] and a['j']==remap(i)[b['slot']]
                paired.append(dict(split=split,seed=s,mode=mode,ix=i,shape=a['shape'],action=a['j'],slot=a['slot'],passed=int(a['passed']),overlap=a['max_overlap_mm'],reason=a['reason'],plans=len(a['ms']),sim=a['sim'],wall=a['wall'],decision_ms=sum(a['ms'])))
            def median(lst):return round(st.median(lst),3) if lst else None
            slip=[r['max_relative_slip_mm'] for r in g if r['airborne_ms']]
            place=[r['placement_error_mm'] for r in g if r['placement_error_mm']!=None]
            o=dict(split=split,seed=s,mode=mode,wins=sum(a['passed'] for a in g),over=sum(a['max_overlap_mm']>.5 for a in g),changed=sum(a['j']!=b['j'] for a,b in zip(g,ref)),gain=sum(a['passed'] and not b['passed'] for a,b in zip(g,ref)),loss=sum(b['passed'] and not a['passed'] for a,b in zip(g,ref)),slip_n=len(slip),slip_mm=median(slip),placement_n=len(place),placement_mm=median(place),decision_ms=median([sum(a['ms']) for a in g]),success_sim_s=median([a['sim'] for a in g if a['passed']]),wall_s=median([a['wall'] for a in g]))
            print(*list(o.values())[:8]);output.append(o)
            for a in range(8):
                sub=g[a::8]
                shape.append(dict(split=split,seed=s,mode=mode,shape=sub[0]['shape'],wins=sum(r['passed'] for r in sub),over=sum(r['max_overlap_mm']>.5 for r in sub)))
    save('summary_'+split,output);save('paired_'+split,paired);save('byshape_'+split,shape)
if __name__=='__main__':
    for sp in sys.argv[1:] or ['old','new']:summ(sp)
