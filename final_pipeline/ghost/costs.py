"""Conservative training-only screen for missed and conceded tactics in the stored PVs."""
import chess as c
import pandas as pd

from .history import HERE, read

THEMES = ("fork","defender","clearance","kingside")
CONTROL = "pin"


def tactical_line(board, codes):
    """Require a consequence in this PV, not just a tactical pattern on the board."""
    if len(codes) < 3:
        return set()
    first, reply, next_move = [c.Move.from_uci(x) for x in codes[:3]]
    us = board.turn
    them = not us
    target = next_move.to_square
    dest = first.to_square
    after = board.copy(stack=False)
    after.push(first)
    continuation = after.copy(stack=False)
    continuation.push(reply)
    takes = continuation.is_capture(next_move)
    forces = continuation.gives_check(next_move)
    motifs = set()
    # Forking piece subsequently wins one of its targets. The other target either moved
    # or was the checked king. Only non-pawns count as fork targets.
    attacks = {sq for sq in after.attacks(dest) if after.color_at(sq) == them
               and after.piece_type_at(sq) != c.PAWN}
    if (takes and len(attacks) >= 2 and next_move.from_square == dest and target in attacks and
            (reply.from_square in attacks or after.king(them) in attacks)):
        motifs.add("fork")
    # A target initially defended by the captured or deflected piece becomes undefended
    # and is captured on our next turn. Require a forcing first move for deflections.
    if takes and board.color_at(target) == them and not continuation.is_attacked_by(them,target):
        guards = board.attackers(them, target)
        removed = board.is_capture(first) and dest in guards
        deflected = (after.is_check() or reply.to_square == dest) and reply.from_square in guards
        if removed or deflected:
            motifs.add("defender")
    # Opening a line to the king, or the now-unblocked slider immediately takes a target.
    for sq in c.scan_forward(after.occupied_co[us] & (after.rooks | after.bishops | after.queens)):
        if sq == dest or board.piece_at(sq) != after.piece_at(sq):
            continue
        opened = after.attacks(sq) - board.attacks(sq)
        for hit in opened:
            if not c.between(sq,hit) & c.BB_SQUARES[first.from_square]:
                continue
            if hit == after.king(them) or (takes and next_move.from_square == sq and target == hit):
                motifs.add("clearance")
    # An attack against a king on f/g/h must include check plus a second forcing move
    # near that king. This intentionally omits slow king attacks.
    king = board.king(them)
    near = lambda s: c.square_distance(king, s) <= 2
    if c.square_file(king) >= 5 and ((after.is_check() and (forces or (takes and near(target)))) or
                                   (near(dest) and board.is_capture(first) and forces)):
        motifs.add("kingside")
    # Newly absolutely pinned enemy is taken on the next turn.
    if takes and after.color_at(target) == them and after.is_pinned(them,target) and not board.is_pinned(them,target):
        motifs.add(CONTROL)
    return motifs


def run():
    rows = read()
    train = rows[rows.use & rows.split.eq("train")]
    costs = []
    for row in train[train.substantial_mistake.eq(1)].itertuples():
        board = c.Board(row.fen)
        missed = tactical_line(board,row.best_pv_uci.split())
        adopted = tactical_line(board,row.played_pv_uci.split())
        board.push_uci(row.move_uci)
        conceded = tactical_line(board,row.played_pv_uci.split()[1:])
        good = c.Board(row.fen)
        good.push_uci(row.best_move_uci)
        avoided = tactical_line(good,row.best_pv_uci.split()[1:])
        for theme in sorted((missed - adopted) | (conceded - avoided)):
            costs.append({"row_id":row.row_id,"game_id":row.game_id,"format":row.format,
                          "theme":theme, "loss":row.expected_score_loss,
                          "missed":theme in missed-adopted,"conceded":theme in conceded-avoided,
                          "better_line":" ".join(row.best_pv_uci.split()[:4]),
                          "played_line":" ".join(row.played_pv_uci.split()[:4])})
    records = pd.DataFrame(costs)
    records.to_csv(HERE / "cost_examples.csv", index=False)
    out = []
    for fmt, grp in train.groupby("format"):
        for t in (*THEMES,CONTROL):
            selected = records[(records["format"] == fmt) & records.theme.eq(t)]
            out.append({"format":fmt, "theme":t, "turns":len(grp), "games":grp.game_id.nunique(),
                        "errors":len(selected), "missed":int(selected.missed.sum()),
                        "conceded":int(selected.conceded.sum()), "error_games":selected.game_id.nunique(),
                        "points_per_100":100*selected.loss.sum()/len(grp)})
    df = pd.DataFrame(out)
    print(df.to_string(index=False))
    df.to_csv(HERE / "recurrence.csv", index=False)


if __name__ == "__main__":
    run()
