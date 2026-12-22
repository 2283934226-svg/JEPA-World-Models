from simulate import *
from fit import model,select,t
def compare(job):
    c,j,i=job
    if j!=-1:return pure.run(job)
    p=tc.actors();tc.load(p,tc.DIRECTORY)
    r,_=pure.task.episode(p,c)
    return dict(index=i+1,plan=-1,spawn=c[1].tolist(),target=c[2].tolist(),**r)
if __name__=='__main__':
    C=scenes('fresh')
    net=model();net.load_state_dict(t.load('../paired-run/pure.pt',weights_only=True)['net'])
    cam=tc.Task()
    rgb=[]
    for i,spawn,target in C:
        tr=cam.trial; tr.model.site('goal').pos[:2]=target
        tr.setup(tc.TEST_PICK+[0,0,.156],tc.TEST_OPEN,body=tc.NAMES[i],offset=spawn)
        rgb.append((cam.camera.locate(tr.data)*1000).tolist())
    cam.camera.close()
    plans=select(net,C,rgb)
    with mp.get_context('spawn').Pool(5,initializer=pure.init) as p,open('reference.jsonl','w') as f:
        for n,r in enumerate(p.imap(compare,[(c,j,i) for i,c in enumerate(C) for j in [-1,plans[i]]]),1):
            print(json.dumps(r),file=f,flush=True)
            if n%60==0:print('reference',n,flush=True)
