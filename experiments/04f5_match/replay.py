from score import *
db=np.load('decisions.npz')
sample=json.loads(Path('live/sample.json').read_text())
idx=sample['group']
p=np.load('example.npy').reshape(4,4,10,160)
assert np.allclose(p[:,0:2],sample['pos'],atol=1e-6)
rows=list(csv.DictReader(open('seeds.csv')))+[dict(r,seed='avg') for r in csv.DictReader(open('summary.csv'))]
D=dict(rows=rows,f=d['f'][idx].tolist(),pos=p.round(6).tolist(),limits=levels,models=models[:5],
       active=d['active'][idx].astype(int).tolist(),score=gap(d['y'][idx]).tolist(),choice=db['choice'][:5,:,idx].tolist())
Path('replay.html').write_text(Path('template.html').read_text().replace('=DATA,','='+json.dumps(D)+',').replace('GROUP_ID',str(idx)))
