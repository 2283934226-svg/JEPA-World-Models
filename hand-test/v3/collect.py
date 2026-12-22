from task import *
acts=[baseact]+[[0.,0.,0.,0.,l,0.,lag,s,t,o] for l,lag,s,t,o in [
    (-.25,.07,660,880,610),(.3,-.1,780,960,510),(-.6,-.18,650,720,790),(.12,.18,560,600,580)]]
if __name__=='__main__':
    Path('actions.json').write_text(json.dumps(acts))
    with mp.get_context('spawn').Pool(12,initializer=init) as pool:
        for label,seed,n in [('train',913273,105),('valid',913274,24),('test',913275,60)]:
            batch(pool,label,jobs(seed,n,acts))
