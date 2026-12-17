"""Play the leading move against its best alternative for the music study."""
import argparse
import json
from pathlib import Path

import chess.engine
import chess.pgn

if __package__:
    from .calibration import ROOT, DEFAULT_ENGINE, top_pair
else:
    from calibration import ROOT, DEFAULT_ENGINE, top_pair

GREAT_GAP=.25
SEARCH=125000


def great_move(played,best,second,gap,cutoff=GREAT_GAP):
    """A best move needs an actual alternative and a clear expected-points gap."""
    return bool(second) and played==best and round(float(gap),5)>=cutoff


def score_review(gid,exe,budget):
    with (ROOT.parent/(gid+'.pgn')).open() as f:
        game=chess.pgn.read_game(f)
    base=json.loads((ROOT.parent/(gid+'.json')).read_text())
    assert base['nodes']==25000 and not game.errors
    board=game.board()
    rows=[]
    with chess.engine.SimpleEngine.popen_uci(str(exe)) as engine:
        engine.configure({'Threads':1,'Hash':32,'UCI_ShowWDL':True})
        assert engine.id['name']=='Stockfish 19'
        for m,e in zip(game.mainline_moves(),base['moves'],strict=True):
            assert m.uci()==e['uci'] and board.turn==e['white']
            pair=top_pair(engine,board,budget)
            error=e['loss']>=.10
            positive=great_move(e['san'],pair['best'],pair['second'],pair['gap'])
            rows.append(dict(ply=e['ply'],white=e['white'],san=e['san'],nodes=budget,
                             **pair,error=error,loss=e['loss'],great=positive and not error,
                             conflict=positive and error))
            board.push(m)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',type=Path,default=DEFAULT_ENGINE)
    p.add_argument('--game',default='149621891317')
    args=p.parse_args()
    result=score_review(args.game,args.engine,SEARCH)
    (ROOT/(args.game+'_labels.json')).write_text(json.dumps(result,indent=2)+'\n')
    print([(r['ply'],r['san'],r['gap'],r['conflict']) for r in result if r['great'] or r['conflict']])
