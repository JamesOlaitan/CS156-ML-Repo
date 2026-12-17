"""Post-study robustness check. Only grouped statistics leave the private session."""
from hashlib import sha256
import json
import chess
import chess.engine
import numpy as np
import pandas as pd
from . import analyze as a

NODES=250_000
OUT=a.HERE/'results'

def revisit():
    frozen=a.gate(a.GHOST)
    study=json.loads((OUT/'study.json').read_text())
    assert sha256((a.GHOST/'ghost_rank.json').read_bytes()).hexdigest()==study['ghost_rank_sha256']
    assert sha256(a.STOCKFISH.read_bytes()).hexdigest()==study['stockfish_sha256']
    session=json.loads(a.DB.read_text())
    a.validate(session)
    scores=pd.read_csv(a.GHOST/'transfer_rows.csv.gz',dtype={'id':str},keep_default_na=False)
    g=scores[(scores.split=='human') & (scores.format=='rapid') &
             scores.model.isin(['combined','original'])]
    moves=g.pivot(index='id',columns='model',values='move')
    loss=g.pivot(index='id',columns='model',values='loss')
    assert set(moves.index)==set(frozen)
    assert np.allclose((loss.original-loss.combined).to_numpy(),[frozen[i] for i in loss.index])
    # When the two policies choose the same move, the difference is exactly
    # zero at either budget. No human moves are entered in a persistent cache.
    gains={}
    with chess.engine.SimpleEngine.popen_uci(str(a.STOCKFISH)) as engine:
        engine.configure({'Threads':1,'Hash':32,'UCI_ShowWDL':True})
        assert engine.id['name']=='Stockfish 19'
        for item in a.TRIALS:
            key=item['id']
            b=chess.Board(item['fen'])
            m,n=[b.parse_uci(moves.loc[key,k]) for k in ('original','combined')]
            gains[key]=0. if m==n else a.play_loss(engine,b,m,NODES)-a.play_loss(engine,b,n,NODES)
    frame=a.assess(session,gains,a.STOCKFISH,nodes=NODES)
    table,details=a.by_theme(frame)
    for k in ('ghost','human'):
        print(k,'top gain at 250,000 nodes',details['best_'+k])
    print('Spearman at 250,000 nodes',details['spearman'])
    primary=pd.read_csv(OUT/'paired.csv').set_index('theme')
    table=table.set_index('theme')
    changed=g.drop_duplicates('id').set_index('id').theme[moves.original.ne(moves.combined)]
    table['different_moves']=changed.value_counts().reindex(table.index,fill_value=0)
    table.loc['all_taught','different_moves']=changed.isin(a.TOPICS).sum()
    keep=['human_gain','ghost_gain','human_rank','ghost_rank']
    result=primary[keep].add_suffix('_25k').join(table[keep].add_suffix('_250k')).join(table[['different_moves']])
    result.to_csv(OUT/'deeper.csv')
    print(result.round(6).to_string())

if __name__=='__main__':revisit()
