from lab import *
split=os.environ['CATALOG']
scene_seed=229100 if split=='old' else 271001
if __name__=='__main__':
    imgs=[];cases0=[]
    old=[json.loads(l) for l in open('../visual_compare/audit4.jsonl')]
    jobs=[(i,scene_seed,k,j,[[0.,0.],[0.,0.]]) for k in range(9) for i in TEST for j in range(4)]
    with mp.get_context('spawn').Pool(10,initializer=init) as pool,open(split+'.jsonl','w') as f:
        for ix,(r,x,n) in enumerate(pool.imap(episode,jobs)):
            if ix%4==0:
                imgs.append(x[0]);assert len(np.unique(menu(r['obj']),axis=0))==4
            assert np.array_equal(x[0],imgs[-1])
            if split=='old':assert all(r[k]==old[ix][k] for k in ['rgb','shape','case','j','a','passed','reason','max_overlap_mm'])
            if r['actual_mu']!=None:assert abs(r['actual_mu']-r['mu'])<1e-6
            r.update(nn=nearest_id(r['obj']))
            print(json.dumps(r),file=f,flush=True)
            if ix%32==31:
                print(split,ix+1,flush=True)
                Path('status').write_text(f'Four actions | {split} set {ix+1}/288 | PPO replay | Q close')
    np.save(split+'.npy',np.stack(imgs))
