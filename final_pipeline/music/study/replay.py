"""Build the local replay from the M10 recordings and the unrounded MIDI timeline."""
import sys,json,re,base64
from pathlib import Path
import chess,chess.svg
from scipy.io import wavfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from listening import score,RATE,NAMES
def events():
    labels=json.loads((ROOT/'detector/149621891317_labels.json').read_text())
    board=chess.Board()
    for m,l in zip(score(),labels,strict=True):
        u=m['uci']
        assert board.san(chess.Move.from_uci(u))==m['san']==l['san']
        board.push_uci(u)
        yield dict(t=round(m['start']/RATE,6),pitch=m['pitch'],san=str(board.ply()//2+(board.ply()%2))+('. ' if m['white'] else '… ')+m['san'],
          squares=board.board_fen(),last=[chess.parse_square(u[i:i+2])^56 for i in (0,2)],
          white=m['white'],w=m['w'],b=m['b'],bpm=round(30/m['length']),
          flag=('great' if l['great'] else 'error' if l['error'] else '') if m['white'] else '',gap=l['gap'],loss=l['loss'])
def build():
    data=list(events())
    assert len(data)==128 and data[26]['flag']=='great' and data[28]['flag']=='error'
    defs=''.join(re.sub('id="[^"]+"','id="p'+k+'"',v,count=1) for k,v in chess.svg.PIECES.items())
    files={}
    for name in NAMES:
        p=ROOT/'audio'/(name.lower()+'_scored.wav')
        sr,d=wavfile.read(p)
        assert sr==RATE and len(d)/sr>data[-1]['t']
        files[name]='data:audio/wav;base64,'+base64.b64encode(p.read_bytes()).decode()
    src=(HERE/'replay.html.in').read_text().replace('__DEFS__',defs).replace('__MOVES__',json.dumps(data)).replace('__AUDIO__',json.dumps(files))
    (ROOT/'Replay.html').write_text(src)
if __name__=='__main__':build()
