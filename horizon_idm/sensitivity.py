from goals import *
import csv
d=np.load('sensitivity_input.npz');ids=d['ids']
x=t.tensor(d['x'],dtype=t.float32)
start=np.searchsorted(ids,ids)
# Previous IDM transfer test, exclude episodes close to end of carry.
idx=np.where((np.arange(len(ids))-start)<=11)[0]
h=x[np.maximum(start[idx,None],idx[:,None]+np.array([-2,-1,0]))]
now=h[:,-1];print('windows',len(now))
with open('sensitivity.csv','w') as f,t.inference_mode():
 w=csv.writer(f);w.writerow(['method','seed','n','goal_xyz_delta_mm','action_abs_delta','thumb_delta','finger_delta','roll_Nm_delta','pitch_Nm_delta'])
 for seed in [2701,2702,2703]:
    for kind in ['MLP','JEPA']:
        key=f'{kind}_{seed}.pt';net=Goals();net.load_state_dict(t.load('multi_'+key,weights_only=True));net.eval()
        idm=Net();idm.load_state_dict(t.load(key,weights_only=True));idm.eval()
        out=[]
        for mask in [[1.,1.,1.],[1.,0.,0.]]:
            goal=now[:,dims]+net(h,t.tensor(mask).expand(len(h),3))[0][:,0]*net.scale[0]
            out.append((goal,idm(now,goal)[0]))
        delta=(out[0][1]-out[1][1]).abs()
        w.writerow([kind,seed,len(h),float((out[0][0][:,:3]-out[1][0][:,:3]).norm(dim=1).mean()),float(delta.mean()),*(delta.mean(0)*t.tensor([.025,.035,.18,.15])).tolist()])
