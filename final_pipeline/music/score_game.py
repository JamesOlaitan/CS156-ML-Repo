"""Reconstruct a full PGN with both clocks and independently scored moves."""
import argparse
import gzip
import io
import json
from pathlib import Path

import chess.engine
import chess.pgn

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "pipeline_2/data/raw/selected_games.jsonl.gz"
GAME = "149621891317"


def clocks(game_id):
    # The standalone notebook archive includes the single example with clocks.
    pgn = HERE / f"{game_id}.pgn"
    if pgn.exists():
        game = chess.pgn.read_game(io.StringIO(pgn.read_text(encoding="utf-8")))
        assert game is not None and not game.errors
        return game
    with gzip.open(ARCHIVE, "rt") as stream:
        for raw in stream:
            row = json.loads(raw)
            if row["url"].rstrip("/").split("/")[-1] == game_id:
                game = chess.pgn.read_game(io.StringIO(row["pgn"]))
                assert not game.errors
                return game
    raise KeyError(game_id)


def measure(game, executable, nodes):
    base, _, increment = game.headers["TimeControl"].partition("+")
    board = game.board()
    seconds = dict.fromkeys([chess.WHITE, chess.BLACK], float(base))
    rows = []
    with chess.engine.SimpleEngine.popen_uci(executable) as engine:
        engine.configure({"Threads": 1, "Hash": 32, "UCI_ShowWDL": True})
        for n in game.mainline():
            def analyse(forced=None):
                result = engine.analyse(board, chess.engine.Limit(nodes=nodes),
                                        root_moves=forced, game=object())
                wdl = result["wdl"].pov(board.turn)
                return result["pv"][0], (wdl.wins + 0.5 * wdl.draws) / wdl.total()

            best, top = analyse()
            played = top if best == n.move else analyse([n.move])[1]
            mover = board.turn
            elapsed = seconds[mover] + float(increment or 0) - n.clock()
            seconds[mover] = n.clock()
            rows.append(dict(ply=len(rows) + 1, white=mover, san=board.san(n.move),
                             uci=n.move.uci(), piece=board.piece_at(n.move.from_square).symbol().upper(),
                             check=board.gives_check(n.move), capture=board.is_capture(n.move),
                             w=seconds[chess.WHITE], b=seconds[chess.BLACK],
                             best_san=board.san(best), best_score=top, played_score=played,
                             elapsed=round(elapsed, 3), loss=round(max(top-played, 0), 5)))
            board.push(n.move)
        return dict(engine=engine.id["name"], nodes=nodes, moves=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--nodes", type=int, default=25000)
    parser.add_argument("--game", default=GAME)
    args = parser.parse_args()
    results = measure(clocks(args.game), args.engine, args.nodes)
    (HERE / f"{args.game}.json").write_text(json.dumps(results, indent=2) + "\n")
    print(len(results['moves']), [(r["ply"], r["san"], r["loss"]) for r in results["moves"] if r["loss"]>=.1])
