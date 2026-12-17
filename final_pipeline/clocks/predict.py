"""Predict how much clock the reply uses and the chance of eventual victory on time."""
from functools import lru_cache

import chess
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .replay import BOARD, CLOCK, RUN, features

BANDS = [2, 5, 10, 20, 40]
SEED = 156
PARAMS = dict(max_iter=90, max_leaf_nodes=15, min_samples_leaf=60, learning_rate=.08,
              early_stopping=False, random_state=SEED)


def band(x):
    return np.searchsorted(BANDS, x, side="left")


class Model:
    """Quantile regression predicts the median. Logistic recalibration uses validation only."""
    def __init__(self, columns, train, valid):
        self.cols = columns
        replies = train[train.reply_s.notna()]
        self.time = HistGradientBoostingRegressor(loss="quantile", quantile=.5, **PARAMS)
        self.time.fit(replies[self.cols], replies.reply_s)
        self.flag = HistGradientBoostingClassifier(**PARAMS)
        self.flag.fit(train[self.cols], train.flag_win)
        self.calibrator = LogisticRegression()
        logits = self.flag.decision_function(valid[self.cols]).reshape(-1, 1)
        self.calibrator.fit(logits, valid.flag_win)

    def predict(self, x):
        pred = self.time.predict(x[self.cols])
        scores = self.flag.decision_function(x[self.cols]).reshape(-1, 1)
        p = self.calibrator.predict_proba(scores)[:, 1]
        return np.clip(pred, 0, x.opponent_s.to_numpy()), p


def data():
    frame = pd.read_csv(RUN/"turns.csv.gz",dtype={"game_id":str})
    # Exclude terminal positions where no legal reply is possible.
    return frame.loc[frame.reply_count>0].copy()


@lru_cache(maxsize=1)
def models():
    with threadpool_limits(limits=2):
        frame = data()
        train, valid = frame[frame.split=="train"], frame[frame.split=="validation"]
        replies = train[train.reply_s.notna()]
        baseline = replies.groupby(band(replies.opponent_s)).reply_s.median().to_dict()
        return baseline, Model(CLOCK, train, valid), Model(BOARD, train, valid)


def candidate(board, move, own_s, opponent_s):
    if not board.is_legal(move):
        raise ValueError(f"Illegal candidate: {move}")
    if not (0 <= own_s <= 60 and 0 <= opponent_s <= 60):
        raise ValueError("Only 60+0 clocks are supported")
    # In 60+0, cumulative elapsed time is exactly 60 minus the current clock.
    own_count = board.fullmove_number
    opp_count = own_count - int(board.turn == chess.WHITE)
    return features(board, move, own_s, opponent_s, (60-own_s)/own_count,
                    (60-opponent_s)/max(1,opp_count))


def score_batch(queries):
    """Queries are (pre-move board, move, own seconds after moving, opponent seconds)."""
    queries = list(queries)
    if not queries:
        return []
    with threadpool_limits(limits=2):
        _, _, full = models()
        rows = [candidate(*q) for q in queries]
        times, wins = full.predict(pd.DataFrame(rows))
    return [dict(uci=q[1].uci(), reply_s=float(t) if r["reply_count"] else None,
                 flag_win=float(p) if r["reply_count"] else 0.,
                 check=bool(r["check"]), threat=bool(r["threat"]), reply_count=r["reply_count"])
            for q, r, t, p in zip(queries, rows, times, wins)]


def score_options(board, moves, own_s, opponent_s):
    """Hold assumed clock readings fixed, varying the move on an identical board."""
    return score_batch((board,m,own_s,opponent_s) for m in moves)
