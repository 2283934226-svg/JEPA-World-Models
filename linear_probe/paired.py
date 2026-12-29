import csv,numpy as np,json,hashlib
from pathlib import Path
for file,h in json.load(open('weights.json')).items():assert hashlib.sha256((Path('../lift_gate')/file).read_bytes()).hexdigest()==h
def read(p):return list(csv.DictReader(open(p+'.csv')))
f=read('folds');s=read('metrics')
print({k:sum(int(x[k]) for x in read('labels')) for k in ['ok','stable','risk','height_lost']})
rng=np.random.default_rng(2701);idx=rng.integers(8,size=(10000,8))
with open('paired.csv','w') as stream:
 w=csv.writer(stream);w.writerow(['module','target','baseline','metric','gain2701','gain2702','gain2703','gain','lo','hi','objects_won','lambda0.01','lambda1'])
 for mod,task in dict.fromkeys((x['module'],x['target']) for x in f):
    reg=task not in ('ok','stable','risk','height_lost')
    def matrix(k):
        return np.array([float(x['score']) for x in f if (x['module'],x['target'],x['kind'])==(mod,task,k)]).reshape(3,8)
    def value(k,l):
        return np.mean([float(x['fold_macro']) for x in s if (x['module'],x['target'],x['kind'],x['lam'])==(mod,task,k,l)])
    for k in ('MLP','random','raw'):
        sign=-1 if reg else 1
        d=sign*(matrix('JEPA')-matrix(k));v=d.mean(0)
        bounds=np.quantile(v[idx].mean(1),[.025,.975])
        line=[mod,task,k,'MAE reduction' if reg else 'AUROC increase',*d.mean(1),v.mean(),*bounds,int(sum(v>0)),*[sign*(value('JEPA',l)-value(k,l)) for l in ('0.01','1.0')]]
        w.writerow(line)
        if mod=='gate' and task in ('stable','ok','mu','omega','risk','mass') and k!='raw':print(task,k,np.round(line[4:],4))
