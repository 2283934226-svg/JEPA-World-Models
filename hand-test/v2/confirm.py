from task import *
if __name__=='__main__':
    acts=json.loads(Path('actions.json').read_text())
    with mp.get_context('spawn').Pool(12,initializer=init) as pool:
        batch(pool,'confirm',jobs(882713,60,acts))
