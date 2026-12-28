import json
choices=json.load(open('choices.json'))
replay=[]
for n,i in enumerate([33,35,37,39,34,36,38,40]):
    for m in ['MLP','JEPA']:
        replay.append(next(v for v in choices if v['i']==i and v['method']==m and v['seed']==2701+n%3 and v['w'] and v['k']==n%3))
json.dump(replay,open('replay.json','w'))
