from task import *
if __name__=='__main__':
    acts=json.loads(Path('actions.json').read_text())
    with mp.get_context('spawn').Pool(12,initializer=init) as pool:
        for label,seed,n in [('train',641721,96),('valid',641722,24),('test',641723,48)]:
            batch(pool,label,jobs(seed,n,acts))
