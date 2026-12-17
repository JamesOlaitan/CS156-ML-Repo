"""Compare two students directly, conditioning on opponent, opening and color."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / 'results'
CONTRASTS = [('B', 'A'), ('transformer', 'combined'), ('practical', 'combined'),
             ('combined', 'original'), ('practical', 'original')]

def compare(games):
    games = games[games.player.str.startswith('g-')].copy()
    games['player'] = games.player.str.removeprefix('g-')
    rows = []
    for (fmt, opp), group in games.groupby(['format', 'opponent']):
        for metric in ('win', 'score'):
            table = group.pivot(index=['opening','color'],columns='player',values=metric)
            assert table.shape == (52,6) and not table.isna().any().any()
            assert table.groupby(level='opening').size().eq(2).all()
            assert set(table.index.get_level_values('color')) == {'white','black'}
            draws = np.random.default_rng(156).integers(26, size=(10000, 26))
            for player, reference in CONTRASTS:
                d = table[player] - table[reference]
                openings = d.groupby(level='opening').mean().to_numpy()
                lo, hi = np.quantile(openings[draws].mean(axis=1), [.025,.975])
                rows.append(dict(format=fmt, opponent=opp, metric=metric,
                    student=player, reference=reference, games=len(d),
                    better=(d>0).sum(), same=(d==0).sum(), worse=(d<0).sum(),
                    delta=d.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)

if __name__=='__main__':
    df = compare(pd.read_csv(OUT/'matches.csv.gz'))
    assert len(df)==60
    base = pd.read_csv(OUT/'changes.csv')
    check = df[df.reference=='original'].merge(base,on=['format','opponent','metric','student'],validate='one_to_one')
    assert len(check)==24 and all(np.allclose(check[k+'_x'],check[k+'_y']) for k in ['delta','lo','hi'])
    df.to_csv(OUT/'student_pairs.csv',index=False)
