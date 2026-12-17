"""Check reloaded arbitrary-board forecasts, including both sides and underpromotions."""
import json
import time

import chess
import numpy as np
import pandas as pd
import torch

from .fit import Historic
from .player import Ghost, HERE, FORMATS


def run():
    data = Historic()
    agent = Ghost()
    summary = {}
    for fmt in FORMATS:
        data.use_norm(agent.metadata[fmt])
        ids = data.ids[fmt, "validation"][:48]
        rows = data.rows.loc[ids]
        boards = [chess.Board(fen) for fen in rows.fen]
        inputs = dict(elo=rows.player_elo.tolist(), opp_elo=rows.opponent_elo.fillna(rows.player_elo).tolist(),
                      own=rows.pre_clock_seconds, opp=rows.opponent_pre_clock_seconds, base=rows.base_seconds,
                      increment=rows.increment_seconds)
        times = []
        for _ in range(3):
            start = time.perf_counter()
            prob = agent.policies(boards, fmt, **inputs)
            times.append(1000*(time.perf_counter()-start)/len(rows))
        with torch.inference_mode():
            tokens, extra, legal, target = data.inputs(ids)
            _, logits = agent.model(fmt, extra, tokens)
            actual = logits.masked_fill(~legal,-torch.inf).softmax(-1).gather(1,target[:,None]).flatten()
            diff = abs(actual.numpy()-np.array([p[m] for m,p in zip(rows.move_uci,prob)]))
        assert diff.max() < 1e-4
        latency = []
        for b in boards:
            start = time.perf_counter()
            pick = agent.play(b,fmt)
            latency.append(1000*(time.perf_counter()-start))
            assert b.is_legal(pick)
        summary[fmt] = {"n":len(rows), "max_abs_disagreement_cached_vs_live":float(diff.max()),
                        "batch_median_ms_per_board":float(np.median(times)),
                        "single_median_ms":float(np.median(latency))}
        for fen in ["k7/7P/8/8/8/8/8/K7 w - - 0 1", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 17"]:
            for board in [chess.Board(fen), chess.Board(fen).mirror()]:
                result = agent.policy(board,fmt)
                assert set(result) == {m.uci() for m in board.legal_moves}
                assert abs(sum(result.values())-1)<1e-6
    print(summary)
    (HERE / "verification.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
