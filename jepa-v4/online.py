from evaluate import *
def one(job):
    i,c,j=job
    if j<0:
        rgb=sensor(c,pure.task)
        X=[vector(c,rgb)]*6
        z,u=inputs(X,L[category(c[0])])
        u[:,:,:10]*=3
        j=int(predict(nets,z,u).argmax())
    return run4((c,j,i))
def sensor(c,task):
    i,spawn,target=c
    tr=task.trial;tr.model.site('goal').pos[:2]=target
    tr.setup(tc.TEST_PICK+[0,0,.156],tc.TEST_OPEN,body=tc.NAMES[i],offset=spawn)
    return (task.camera.locate(tr.data)*1000).tolist()
def initialize():
    global nets
    t.set_num_threads(1)
    nets=loadnets()
    pure.init()
if __name__=='__main__':
    with mp.get_context('spawn').Pool(4,initializer=initialize) as p,open('online.jsonl','w') as f:
        for i,x in enumerate(p.imap(one,[(i,c,-1) for i,c in enumerate(scenes('fresh'))]),1):
            print(json.dumps(x),file=f,flush=True)
            if i%24==0:print('online',i)
