from rollout import *
x=[];act=[];keys=[]
for k in ([0,2,4,6,8] if group=='train' else range(9)):
 for i in range(33,41):
    item=no.ALL_ITEMS[i];c=scenes(i,G,9)[k]
    for j in J:
        a=A[j]
        x.append(np.r_[item[2],item[3],int(item[2][-1]==0),c[1],c[2]])
        act.append(np.r_[a[:10],np.sin(np.deg2rad(a[10:13])),np.cos(np.deg2rad(a[10:13])),a[13:],np.eye(6)[j//4]])
        keys.append([i,k,j])
np.savez(group+'.npz',x=x,act=act,keys=keys)
