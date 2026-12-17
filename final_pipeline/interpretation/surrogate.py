"""Check a shallow decision tree against each frozen engine's direct policy."""
import argparse
import json
from pathlib import Path

import chess
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor, export_text
import torch

from ..engine import policies, load_model
from ..engine.network import RUN
from .panel import HERE, OUT, Panel, describe
from .probes import write

PIECES = [0.,1.,3.,3.,5.,9.,0.]


def candidates(board):
    """Every feature is available from the legal root and one resulting position."""
    us, them = board.turn, not board.turn
    output = []
    for m in board.legal_moves:
        a,b = m.from_square,m.to_square
        x = describe(board,m)
        after = board.copy(stack=False)
        after.push(m)
        targets = [s for s in after.attacks(b) if after.color_at(s)==them]
        capture = board.is_capture(m)
        output.append(dict(move=m.uci(), capture=int(capture),
                           victim=1. if board.is_en_passant(m) else PIECES[board.piece_type_at(b) or 0],
                           mover=PIECES[board.piece_type_at(a)], square_distance=chess.square_distance(a,b),
                           gives_check=x["check"], captured_guard=x["breaks"],
                           castle=int(board.is_castling(m)), promotion=int(bool(m.promotion)),
                           attacked=x["attacked"], defended=int(board.is_attacked_by(us,a)),
                           danger=int(after.is_attacked_by(them,b)),
                           supported=int(after.is_attacked_by(us,b)), sole=x["sole"], opens=x["opens"],
                           fork=x["fork"], targets=len(targets), king_distance=chess.square_distance(b,board.king(them)),
                           rank=b//8 if us else 7-b//8,
                           victim_in_reach=max([0.]+[PIECES[after.piece_type_at(s)] for s in targets])))
    return output


def explain_one(tree,features,names):
    rules = []
    t = tree.tree_
    node = 0
    while t.children_left[node]!=-1:
        f = t.feature[node]
        left = features[f]<=t.threshold[node]
        child = t.children_left[node] if left else t.children_right[node]
        rules.append(dict(feature=names[f],value=float(features[f]),threshold=float(t.threshold[node]),
                          branch="<=" if left else ">",parent=float(t.value[node,0,0]),
                          child=float(t.value[child,0,0]),delta=float(t.value[child,0,0]-t.value[node,0,0])))
        node = child
    return rules


def run(stage,destination):
    torch.set_num_threads(1)
    destination.mkdir(parents=True,exist_ok=True)
    p = Panel("tactics")
    rows = [candidates(b) for b in p.boards]
    names = [n for n in rows[0][0] if n!="move"]
    matrix = np.array([[r[n] for n in names] for group in rows for r in group],dtype=np.float64)
    weights = np.array([1./len(group) for group in rows for _ in group])
    cut = sum(len(group) for group in rows[:p.n])
    summary,results,feature_scores = [],[],[]
    for model in ("A","B"):
        path = RUN/model/f"r{stage:03}.pt" if stage else ("init" if model=="A" else "supervised")
        net = load_model(path)
        probs = []
        for i in range(0,len(rows),128):
            probs.extend(policies(net,p.boards[i:i+128]))
        target = np.array([np.log(max(probs[j][r["move"]],1e-30)*len(group))
                           for j,group in enumerate(rows) for r in group])
        tree = DecisionTreeRegressor(max_depth=4,min_samples_leaf=60,random_state=156)
        tree.fit(matrix[:cut],target[:cut],sample_weight=weights[:cut])
        pred = tree.predict(matrix)
        r2 = r2_score(target[cut:],pred[cut:],sample_weight=weights[cut:])
        (destination/f"{model}_rules.txt").write_text(export_text(tree,feature_names=names))
        for name,importance in zip(names,tree.feature_importances_):
            feature_scores.append(dict(model=model,feature=name,importance=importance))
        offset = cut
        detail = None
        for i in range(p.n,len(rows)):
            n = len(rows[i])
            sl = slice(offset,offset+n)
            y, output = target[sl],pred[sl]
            teacher, student = int(y.argmax()),int(output.argmax())
            rank = rankdata(output)
            rho = float(np.corrcoef(rankdata(y), rank)[0,1]) if rank.std()>0 else None
            record = dict(model=model,row_id=p.rows[i]["row_id"],uci=rows[i][teacher]["move"],
                          surrogate=rows[i][student]["move"],legal=n,
                          tied=int((output==output.max()).sum()),matched=int(teacher==student),
                          top_tie_credit=float(output[teacher]==output.max())/(output==output.max()).sum(),
                          uniform=1/n,spearman=rho)
            results.append(record)
            if detail is None:
                chosen = rows[i][teacher]
                detail = dict(**record,fen=p.rows[i]["fen"],features=chosen,teacher_log=float(y[teacher]),
                              tree_log=float(output[teacher]),
                              teacher_move_path=explain_one(tree,matrix[offset+teacher],names),
                              surrogate_move_path=explain_one(tree,matrix[offset+student],names))
            offset+=n
        records = [r for r in results if r["model"]==model]
        (destination/f"{model}_explanation.json").write_text(json.dumps(detail,indent=2))
        summary.append(dict(model=model,round=stage,train_boards=p.n,eval_boards=len(records),
                            train_moves=cut,eval_moves=len(weights)-cut,weighted_r2=r2,
                            top1=np.mean([r["matched"] for r in records]),
                            tie_adjusted=np.mean([r["top_tie_credit"] for r in records]),
                            uniform=np.mean([r["uniform"] for r in records]),
                            spearman=np.mean([r["spearman"] for r in records if r["spearman"] is not None]),
                            rankable=sum(r["spearman"] is not None for r in records)))
    write(destination/"surrogate.csv",summary)
    write(destination/"surrogate_moves.csv",results)
    write(destination/"importances.csv",feature_scores)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--round",type=int,default=24)
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    run(args.round,args.out)
