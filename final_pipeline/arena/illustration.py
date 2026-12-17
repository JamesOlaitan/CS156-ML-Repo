"""Replay the short qualifying example, check its alternatives and return the boards."""
from pathlib import Path
import json,gzip
import chess
HERE=Path(__file__).resolve().parent
def example():
    openings=json.loads((HERE/'openings.json').read_text())
    raw=json.load(gzip.open(HERE/'results/qualify_bullet.json.gz','rt'))
    initial=next(op['fen'] for op in openings if op['opening']=='vb01')
    match=[g for g in raw['games'] if g['opening']=='vb01' and g['white'] in ('encoder','decoder') and g['black']=='B400']
    assert len(match)==2 and {g['white'] for g in match}=={'encoder','decoder'}
    for game in match:
        board=chess.Board(initial)
        moves=[chess.Move.from_uci(r[0]) for r in game['log']]
        assert board.variation_san(moves)=='7. c4 Nb4 8. a3 Nxd3#'
        assert game['log'][2][2]=='a2a3'
        assert game['log'][0][2]==('d3c4' if game['white']=='decoder' else 'c2c4')
    board.push_san('c4')
    start=board.copy()
    board.push_san('Nb4')
    choices={}
    for m in board.legal_moves:
        san=board.san(m)
        board.push(m)
        attack=chess.Move.from_uci('b4d3')
        assert attack in board.legal_moves
        board.push(attack)
        choices[san]=[board.san(r) for r in board.legal_moves]
        assert board.is_checkmate()==(not choices[san])
        board.pop()
        board.pop()
    fork=board.copy()
    board.push_san('a3')
    board.push_san('Nxd3#')
    assert len(choices)==32 and sum(not v for v in choices.values())==20
    return [start,fork,board],choices
if __name__=='__main__':print(example()[1])
