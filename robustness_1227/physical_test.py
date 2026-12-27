from physical import *
from evaluate import donor
@t.inference_mode()
def run():
    results=[]
    for split in ['old','new']:
        raw,imgs=check(split)
        u=t.tensor(np.stack([blocks(r) for r in raw])).view(72,4,3,24)
        perms=t.tensor(list(itertools.permutations(range(4))))
        for seed in SEEDS:
            state=t.load(f'physical_{seed}.pt',weights_only=True)
            m=model();m.load_state_dict(state['jepa']);m.eval()
            b=mlp();b.load_state_dict(state['mlp']);b.eval()
            for mode in ['normal','blank','shuffle']:
                inp=imgs if mode!='shuffle' else imgs[[donor(i) for i in range(72)]]
                x=pixels(inp);g=pixels(np.stack([goal(z) for z in inp]))
                f=t.tensor(np.stack([obs(z) for z in inp]))
                if mode=='blank':
                    for z in [x,g,f]:z.fill_(128/127.5-1)
                p=perms if mode=='normal' else perms[:1];length=len(p)
                # Re-score every ordered sequence, not just permuting stored winners.
                actions=u[:,p].reshape(72,length*4,3,24)
                info={k:z[:,None,None].expand(-1,length*4,-1,-1,-1,-1) for k,z in [('pixels',x),('goal',g)]}
                val=b(t.cat([f[:,None].expand(-1,length*4,-1),actions.flatten(2)],dim=-1)).sigmoid()
                for method,scores in [('JEPA',-m.get_cost(info,actions)),('MLP',val[:,:,0]-.6*val[:,:,1])]:
                    scores=scores.view(72,length,4)
                    picked=p[None].expand(72,-1,-1).gather(2,scores.argmax(-1,keepdim=True)).squeeze(-1)
                    for i,j in enumerate(picked[:,0].tolist()):
                        a=raw[4*i+j]
                        results.append(dict(split=split,seed=seed,method=method,mode=mode,ix=i,j=j,shape=a['shape'],passed=int(a['passed']),overlap=int(a['max_overlap_mm']>.5),perm_changes=int((picked[i]!=j).sum())))
                    print(split,seed,method,mode,sum(r['passed'] for r in results[-72:]),'changes',sum(r['perm_changes'] for r in results[-72:]))
    save('physical_test',results)
if __name__=='__main__':run()
