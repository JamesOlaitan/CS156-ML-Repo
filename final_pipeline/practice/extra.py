from prepare import *
rng=random.Random(SEED+1)
seen,games=history()
for file in ['transfer','examples']:
    for row in json.loads((HERE/(file+'.json')).read_text()):
        seen.add(key(X.Board(row['fen'])));games.add(row['source_game'])
grp=json.loads((CACHE/'pool.json').read_text())['general'];rng.shuffle(grp)
out=[]
for i in range(768):
    sel=next(p for p in grp if p['fen'].split()[1]=='wb'[i%2] and p['key'] not in seen and p['source_game'] not in games)
    seen.add(sel['key']);games.add(sel['source_game'])
    item=dict(sel,split='train');item.pop('key')
    out.append(item)
(HERE/'extra_general.json').write_text(json.dumps(out,indent=1,sort_keys=True)+'\n')
