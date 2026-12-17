"""Re-search two held-out Maia cases and render their tactical geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import chess.engine
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import pandas as pd

ROOT = Path(__file__).resolve().parent
CASES = (
    ("187888491336:20", "anticipated", "Rapid · anticipated mistake"),
    ("187561403378:35", "missed", "Bullet · actual move missed"),
)


def engine_line(engine, board, move, nodes):
    roots = [move] if move else None
    result = engine.analyse(board, chess.engine.Limit(nodes=nodes),
                            root_moves=roots, game=object())
    wdl = result["wdl"].pov(board.turn)
    pv = result["pv"]
    return {
        "move_uci": pv[0].uci(), "move_san": board.san(pv[0]),
        "score": str(result["score"].pov(board.turn)),
        "wdl": [wdl.wins, wdl.draws, wdl.losses],
        "expected_score": (wdl.wins + .5 * wdl.draws) / wdl.total(),
        "pv_uci": [move.uci() for move in pv], "pv_san": board.variation_san(pv[:6]),
        "depth": result["depth"], "nodes": result["nodes"],
    }


def board_centers(board):
    return {
        sq: (chess.square_file(sq) + .5, chess.square_rank(sq) + .5)
        if board.turn else (7.5 - chess.square_file(sq), 7.5 - chess.square_rank(sq))
        for sq in chess.SQUARES
    }


def render_board(ax, board, title, moved_from, marked, arrows):
    piece_font = FontProperties(family="DejaVu Sans")
    centers = board_centers(board)
    for square, (x,y) in centers.items():
        fill = "#eaddbd" if (chess.square_file(square) + chess.square_rank(square)) % 2 else "#889886"
        ax.add_patch(Rectangle((x-.5,y-.5),1,1,color=fill,lw=0))
        if i := board.piece_at(square):
            char = chess.UNICODE_PIECE_SYMBOLS[i.symbol().lower()]
            color = "#fff7e5" if i.color else "#192a26"
            outline = [patheffects.withStroke(linewidth=1.7, foreground="#283832")] if i.color else []
            ax.text(x,y-.035,char,fontproperties=piece_font,size=21,ha="center",va="center",
                    color=color,path_effects=outline,zorder=3)
        if x == .5:
            ax.text(.065,y+.28,str(chess.square_rank(square)+1),size=7,ha="left",va="center",color="#29392e")
        if y == .5:
            ax.text(x+.35,.07,chess.FILE_NAMES[chess.square_file(square)],size=7,ha="center",va="baseline",color="#29392e")
    for mark in marked:
        ax.add_patch(Circle(centers[chess.parse_square(mark)],.43,fill=False,edgecolor="#a0482c",lw=1.9,zorder=4))
    start = centers[chess.parse_square(moved_from)]
    ax.add_patch(Circle(start,.43,fill=False,edgecolor="#256159",lw=1.4,ls="--",zorder=4))
    for start, stop, kind in arrows:
        a, b = centers[chess.parse_square(start)], centers[chess.parse_square(stop)]
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=13,
                     lw=2.5,color="#9a452c" if kind == "reply" else "#28675d",
                     shrinkA=8,shrinkB=9,zorder=5,alpha=.85))
    ax.set(xlim=(0,8),ylim=(0,8),aspect="equal",title=title)
    ax.axis("off")


def describe_reply(board, actual_pv):
    """Describe auditable geometry in the engine's first reply."""
    move, reply = [chess.Move.from_uci(uci) for uci in actual_pv[:2]]
    whose_turn = board.turn
    mover = board.piece_at(move.from_square)
    after = board.copy(stack=False)
    after.push(move)
    victim = after.piece_at(reply.to_square)
    square = chess.square_name(reply.to_square)
    abandoned = (victim is not None and victim.color == whose_turn
                 and set(board.attackers(whose_turn, reply.to_square)) == {move.from_square}
                 and not after.attackers(whose_turn, reply.to_square))
    pieces = []
    if abandoned:
        origin = chess.square_name(move.from_square)
        pieces.append(f"The {chess.piece_name(mover.piece_type)} on {origin} was the only "
                      f"piece guarding the {chess.piece_name(victim.piece_type)} on {square}.")
    reply_san = after.san(reply)
    if victim:
        pieces.append(f"After {board.san(move)}, {reply_san} captures that piece." if abandoned
                      else f"After {board.san(move)}, {reply_san} captures on {square}.")
    after.push(reply)
    targets = []
    if after.piece_type_at(reply.to_square) == chess.KNIGHT:
        targets = [chess.square_name(target)
                   for target in after.attacks(reply.to_square)
                   if (piece := after.piece_at(target)) is not None
                   and piece.color == whose_turn
                   and piece.piece_type in (chess.KING, chess.QUEEN, chess.ROOK)]
        if len(targets) >= 2:
            pieces.append("The knight attacks both " + " and ".join(targets) + ".")
    return {"abandoned_defender": abandoned, "square": square, "fork_targets": targets,
            "explanation": " ".join(pieces) or f"Stockfish replies to {board.san(move)} with {reply_san}."}


def training_analog(archive, parent, case_type):
    """Prior decisions where a piece moved and the reply captured what it once defended."""
    pool = archive.loc[archive.split.eq("train") & archive.substantial_mistake.eq(1)
                       & archive.format.eq(parent["format"]) & archive.played_capture.eq(parent["played_capture"])]
    matches = []
    for entry in pool.itertuples(index=False):
        if not isinstance(entry.played_pv_uci,str):
            continue
        line = entry.played_pv_uci.split()
        if len(line) < 2:
            continue
        board = chess.Board(entry.fen)
        move, reply = map(chess.Move.from_uci,line[:2])
        mover = board.turn
        starting_piece = board.piece_at(move.from_square)
        defended = reply.to_square
        if not starting_piece or set(board.attackers(mover, defended)) != {move.from_square}:
            continue
        after = board.copy(stack=False)
        after.push(move)
        target = after.piece_at(defended)
        if (target is None or target.color != mover or not after.is_capture(reply)
                or after.attackers(mover, defended)):
            continue
        reason = (starting_piece.piece_type, target.piece_type)
        desired = (chess.BISHOP,chess.PAWN) if case_type == "anticipated" else (chess.QUEEN,chess.PAWN)
        priority = sum(a == b for a,b in zip(reason, desired))
        matches.append((priority, abs(entry.ply-parent["ply"]), entry,
                        board.variation_san([move,reply]), chess.square_name(defended)))
    if not matches:
        return None
    _, _, match, line, defended = min(matches,key=lambda x:(-x[0],x[1],x[2].row_id))
    return {"row_id":match.row_id, "game_url":match.game_url, "date":match.game_end_utc,
            "pv_san":line, "defended_square":defended, "loss":match.expected_score_loss}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--nodes", default=500_000, type=int)
    args=parser.parse_args()
    archive = pd.read_csv(ROOT / "data/processed/positions.csv.gz", dtype={"game_id":str})
    source = ROOT / "results/maia_zero_shot_predictions.csv.gz"
    predictions = pd.read_csv(source).loc[lambda df: df.split.eq("test")].set_index("row_id")
    move_predictions = pd.read_csv(ROOT / "results/maia_move_predictions.csv.gz")
    selected_name = json.loads((ROOT / "results/maia_run.json").read_text())["selected_by_validation"]["move"]
    personalized = move_predictions.loc[move_predictions.split.eq("test") &
                                        move_predictions.model.eq(selected_name)].set_index("row_id")
    risk = pd.read_csv(ROOT / "results/selected_test_risk.csv").set_index("row_id")
    cases = []
    fig, axes = plt.subplots(1, 2, figsize=(8.6,4.35))
    with chess.engine.SimpleEngine.popen_uci(str(args.engine.resolve())) as engine:
        engine.configure({"Threads":1,"Hash":64,"UCI_ShowWDL":True})
        for i,(row_id,status,title) in enumerate(CASES):
            row = archive.loc[archive.row_id.eq(row_id) & archive.split.eq("test")].iloc[0]
            prediction = predictions.loc[row_id]
            board = chess.Board(row.fen)
            actual = engine_line(engine,board,chess.Move.from_uci(row.move_uci),args.nodes)
            best = engine_line(engine,board,None,args.nodes)
            top = []
            for rank in (1,2,3):
                move = chess.Move.from_uci(prediction[f"top{rank}_uci"])
                scored = actual.copy() if move.uci()==actual["move_uci"] else engine_line(engine,board,move,args.nodes)
                top.append({"rank":rank,"probability":float(prediction[f"top{rank}_probability"]),**scored})
            pivot = "c4" if status=="anticipated" else "c6"
            from_, to_ = row.move_uci[:2],row.move_uci[2:4]
            reply = actual["pv_uci"][1]
            assert from_ in ("e2","b7") and reply[2:4] == pivot
            assert chess.parse_square(from_) in board.attackers(board.turn,chess.parse_square(pivot))
            explanation = describe_reply(board, actual["pv_uci"])
            assert explanation["abandoned_defender"]
            after = board.copy()
            after.push_uci(row.move_uci)
            assert not after.attackers(board.turn,chess.parse_square(pivot))
            render_board(axes[i],board,title,from_,[pivot],
                         [(from_,to_,"actual"),(reply[:2],reply[2:4],"reply")])
            if status=="missed":
                after.push_uci(reply)
                attacked = after.attacks(chess.parse_square(pivot))
                assert set(map(chess.parse_square,["b8","d8"])).issubset(attacked)
            cases.append({
                "row_id":row_id,"case":status,"game_url":row.game_url,"part":"test",
                "fen":row.fen,"format":row["format"],"ply":int(row.ply),"player_color":row.player_color,
                "pre_clock_seconds":float(row.pre_clock_seconds),"post_clock_seconds":float(row.post_clock_seconds),
                "thinking_time_seconds":float(row.thinking_time_seconds),
                "history_best_wdl":row.best_wdl,"history_played_wdl":row.played_wdl,
                "history_best_score":float(row.best_expected_score),"history_played_score":float(row.played_expected_score),
                "history_loss":float(row.expected_score_loss),"deep_nodes":args.nodes,
                "deep_best":best,"deep_actual":actual,"deep_loss":max(0,best["expected_score"]-actual["expected_score"]),
                "zero_shot_top_three":top,"actual_rank":int(prediction["rank"]),
                "actual_move_probability":float(prediction["actual_move_probability"]),
                "defended_square":pivot,"training_analog":training_analog(archive,row,status),
                "selected_risk":float(risk.loc[row_id,"risk"]),
                "generated_explanation": explanation,
                "personalized_model":selected_name,
                "personalized_rank":int(personalized.loc[row_id,"rank"]),
                "personalized_actual_probability":float(personalized.loc[row_id,"actual_move_probability"]),
                "personalized_top_three": [
                    {"rank":rank, "san":board.san(chess.Move.from_uci(personalized.loc[row_id,f"top{rank}_uci"])),
                     "probability":float(personalized.loc[row_id,f"top{rank}_probability"])}
                    for rank in (1,2,3)
                ],
            })
    fig.subplots_adjust(left=.03,right=.97,bottom=.05,top=.91,wspace=.14)
    fig.savefig(ROOT / "figures/chess_cases.png",dpi=220)
    plt.close(fig)
    (ROOT / "results/cases.json").write_text(json.dumps(cases,indent=2)+"\n")


if __name__ == "__main__":
    main()
