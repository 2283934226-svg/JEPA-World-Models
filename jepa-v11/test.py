from search import *
import json
if __name__=='__main__':
    policy=json.load(open('policy.json'))
    v9=json.load(open('policy_v9.json'))
    plans=[policy['front'],policy['middle'],policy['near'],np.r_[np.zeros(17),.008],
           np.r_[v9['front'],.008],np.r_[v9['middle'],.008],np.r_[v9['near'],.008]]
    with mp.get_context('spawn').Pool(8,initializer=init) as pool:
        rows=batch(pool,'test',[(scene(93600,k),v) for k in range(15) for v in plans])
    print('test complete', len(rows), 'rows', flush=True)
