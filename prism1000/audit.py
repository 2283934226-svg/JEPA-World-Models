import json,pathlib,collections
p={k.stem for k in pathlib.Path('MLP').glob('*.json')}&{k.stem for k in pathlib.Path('JEPA').glob('*.json')}
bad=collections.Counter()
for i in sorted(p):
 x,y=[json.load(open(f'{m}/{i}.json')) for m in ('MLP','JEPA')]
 for key in ('pose_sha','rgb_sha','start_hash','id','steps'):
    a,b=x[key],y[key]
    if key=='steps':a,b=a[0],b[0]
    if a!=b:
        if bad[key]<2:print(i,key,str(a)[:180],str(b)[:180])
        bad[key]+=1
print('checked',len(p),bad)
