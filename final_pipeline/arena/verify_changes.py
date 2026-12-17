"""Regrade every clock-stable disagreement between the two original logged choices."""
from .divergence import OUT
from ..ghost.referee import Referee
import pandas as pd
import chess
def main():
    raw=pd.read_csv(OUT/'fixed_clocks.csv')
    cells=raw[raw.stable].copy()
    with Referee(nodes=250_000) as sf:
        for i,r in cells.iterrows():
            b=chess.Board(r.fen)
            for player in ['original','combined']:
                move=r[player]
                choice=sf.inspect(r.fen,move)[move]
                cells.loc[i,'long_'+player]=choice['score']
                cells.loc[i,'variation_'+player]=b.variation_san([chess.Move.from_uci(m) for m in choice['line'][:7]])
    cells['long_change']=cells.long_combined-cells.long_original
    cells.to_csv(OUT/'long_check.csv',index=False)
    for fmt,g in cells.groupby('format'):
        print(fmt,len(g),g.change.mean(),g.long_change.mean())
        print(g[['opening','opponent','color','turn','original_san','combined_san','long_original','long_combined','change','long_change','before','after','variation_original','variation_combined']].sort_values('long_change',key=abs,ascending=False).head(5).to_string(index=False))
if __name__=='__main__':main()
