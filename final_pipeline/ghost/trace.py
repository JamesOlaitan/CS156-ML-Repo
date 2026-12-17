"""Forward audit on a reserved diagram, plus update 1 of an independent Rapid teaching copy."""
import argparse
import json

import chess
from maia2.utils import map_to_category
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .costs import THEMES
from .fit import SEED, Historic, CLOCKS
from .player import (ELO, HERE, Ghost, backbone, context, external_inputs, MOVE_INDEX, VOCAB,
                     mirror_move)
from .study import LESSONS, WEIGHT, Panel, style_frame, student_optimizer, transfer_loss
from maia_features import finish_embedding


def write(filename,record):
    path = HERE/filename
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def summarize(logits,legal):
    z = logits.masked_fill(~legal,-torch.inf)
    return float(z.logsumexp(0)),z.softmax(-1)


def recaptures(trace):
    """Report probabilities over the full set of 30 legal moves on the reserved board."""
    board = chess.Board(trace["fen"])
    records = []
    for name,row in trace["models"].items():
        bishop,pawn = (row["moves"][m]["p"] for m in ("e2f3","g2f3"))
        records.append(dict(row_id=trace["row_id"],format=trace["format"],model=name,
                            greedy=board.san(board.parse_uci(row["top_uci"])),
                            p_Bxf3=bishop,p_gxf3=pawn,p_other=1.-bishop-pawn))
    pd.DataFrame(records).to_csv(HERE/"recapture.csv",index=False)


@torch.no_grad()
def worked_forward(data,names):
    row = data.rows[data.rows.row_id.eq("187888491336:20")].iloc[0]
    assert not row.use and row.move_uci=="e2f3"
    b = chess.Board(row.fen)
    fmt = "rapid"
    info = Ghost().metadata[fmt]
    tokens,game,legal = external_inputs([b],fmt,info,[row.pre_clock_seconds],[row.opponent_pre_clock_seconds],
        [row.player_elo],[row.player_elo],[row.base_seconds],[row.increment_seconds])
    net = backbone()
    intro = {"row_id":row.row_id,"excluded":True,"fen":row.fen,"turn":11,"format":fmt,
             "played":"e2f3","played_loss":float(row.expected_score_loss),
             "sf_choice":"g2f3","sf_expected":{"e2f3":float(row.played_expected_score),
                                                "g2f3":float(row.best_expected_score)},
             "legal_count":int(legal.sum()),"vocabulary":len(MOVE_INDEX),
             "clock_fields":CLOCKS, "clock_input":[float(row[k]) for k in CLOCKS],
             "encoded_clock":game[0].tolist(),"elo":int(row.player_elo),"unknown_opponent":True,
             "elo_index_both":int(map_to_category(int(row.player_elo),ELO)),"models":{}}
    for name in names:
        if name=="generic":
            tail = net.transformer.elo_layers[-1][-1]
            h = finish_embedding(tokens,tail,net.transformer.norm,net.last_ln)
            base = net.fc_1(h)
            residual = torch.zeros_like(base)
            temperature = 1.
            logits = base
        else:
            player = Ghost(name)
            model = player.model
            h = finish_embedding(tokens,model.tails[fmt],model.token_norm,model.board_norm)
            base = model.policy(h)
            head = model.moves[fmt]
            latent = torch.tanh(torch.cat([h,game],1)@head.to_latent)
            residual = latent@head.to_policy
            temperature = float(head.log_temperature.clamp(-1.,1.).exp())
            _,logits = model(fmt,game,tokens)
            torch.testing.assert_close(logits,base/temperature+residual)
        denom,p = summarize(logits[0],legal[0])
        result = {"temperature":temperature,"legal_logsumexp":denom,
                  "top_uci":VOCAB[int(p.argmax())],"recorded_nll":float(-p[MOVE_INDEX["e2f3"]].log()),
                  "moves":{}}
        for code in ["e2f3","g2f3"]:
            i = MOVE_INDEX[code]
            result["moves"][code] = {"san":b.san(chess.Move.from_uci(code)), "index":i,
                "tail_policy":float(base[0,i]),"personal_residual":float(residual[0,i]),
                "final_logit":float(logits[0,i]),"p":float(p[i]),
                "legal_rank":1+int((p>p[i]).sum()),
                "imitation_gradient":float(p[i])-int(code==row.move_uci)}
        intro["models"][name] = result
    return intro


def update_trace(data,panel,teacher,assignments):
    """Reconstruct the first full batch. Its update never touches a saved checkpoint."""
    fmt = "rapid"
    torch.manual_seed(SEED)
    model = Ghost().model
    model.eval()
    train = panel.select("train",list(assignments))
    ids = np.random.default_rng(SEED).permutation(train)[:LESSONS]
    data.use_norm(panel.inputs[fmt]["info"])
    support = style_frame(data,fmt,"train").i.to_numpy()
    replay = np.random.default_rng(SEED+1).choice(support,LESSONS,replace=True)
    a,x,l,y = data.inputs(replay)
    inputs = panel.inputs[fmt]
    prefix = torch.cat([inputs["tokens"][ids],a])
    extra = torch.cat([inputs["extra"][ids],x])
    legal = torch.cat([inputs["legal"][ids],l])
    targets = panel.targets(assignments)[ids]
    optimizer = student_optimizer(model,fmt)
    _,logits = model(fmt,extra,prefix)
    logits.retain_grad()
    loss,distill,personal = transfer_loss(logits,legal,targets,y,WEIGHT)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    before = logits.detach().masked_fill(~legal,-torch.inf).softmax(-1)
    target = torch.cat([targets,F.one_hot(y,num_classes=len(VOCAB)).float()])
    factor = 1./(LESSONS*(1+WEIGHT))
    theoretical = factor*(before-target)
    theoretical[LESSONS:] *= WEIGHT
    torch.testing.assert_close(logits.grad,theoretical,rtol=1e-4,atol=1e-7)
    first = panel.rows[ids[0]]
    assert first["split"]=="train"
    code = int(targets[0].argmax())
    param = model.moves[fmt].to_policy
    entry = {"parameter":"moves.rapid.to_policy","index":[0,code],"before":float(param[0,code].detach()),
             "gradient":float(param.grad[0,code])}
    optimizer.step()
    entry["after"] = float(param[0,code].detach())
    with torch.no_grad():
        _,changed = model(fmt,extra,prefix)
        next_loss,next_ce,next_replay = transfer_loss(changed,legal,targets,y,WEIGHT)
        after = changed.masked_fill(~legal,-torch.inf).softmax(-1)
    def example(i,fen):
        board = chess.Board(fen)
        rows = []
        for k in legal[i].nonzero().flatten().tolist():
            move = VOCAB[k] if board.turn else mirror_move(VOCAB[k])
            q,p = float(target[i,k]),float(before[i,k])
            rows.append(dict(uci=move,san=board.san(chess.Move.from_uci(move)),slot=k,
                        target=q,before=p,after=float(after[i,k]),raw_gradient=p-q,
                        batch_gradient=float(logits.grad[i,k]),before_logit=float(logits[i,k].detach()),
                        after_logit=float(changed[i,k])))
        return {"fen":fen,"cross_entropy":float(-(target[i]*before[i].clamp_min(1e-30).log()).sum()),
                "moves":sorted(rows,key=lambda r:(-r["target"],-r["before"]))}
    recorded = data.rows.iloc[replay[0]]
    assert recorded.split=="train" and recorded.use
    return {"arm":teacher,"format":fmt,"step":1,"seed":SEED,"batch_teacher":LESSONS,
        "batch_replay":LESSONS,"personal_weight":WEIGHT,"gradient_scale":factor,
        "max_abs_gradient_disagreement":float((theoretical-logits.grad).abs().max()),
        "batch_before":{"total":loss.item(),"teacher":distill.item(),"personal":personal.item()},
        "batch_after":{"total":next_loss.item(),"teacher":next_ce.item(),"personal":next_replay.item()},
        "optimizer":"AdamW","weight_entry":entry,
        "lesson":{"id":first["id"],"theme":first["theme"],"source_game":first["source_game"],
                  "teacher":assignments[first["theme"]],"solution":first["solution"],
                  **example(0,first["fen"])},
        "replay":{"row_id":recorded.row_id,"played":recorded.move_uci,**example(LESSONS,recorded.fen)}}


def run(phase):
    data = Historic()
    panel = Panel()
    models = ["generic","original"]
    if phase=="full":
        models.extend(["A","B","combined","transformer","general","practical"])
    trace = worked_forward(data,models)
    write("forward_trace.json",trace)
    if phase=="preview":
        # This diagnostic replay uses the frozen encoder and a disposable copy.
        write("encoder_step.json",update_trace(data,panel,"encoder",{t:"encoder" for t in THEMES}))
    else:
        recaptures(trace)
        selected = json.loads((HERE/"selection.json").read_text())["assignments"]["rapid"]
        for arm in ("A","B","combined"):
            assignment = selected if arm=="combined" else {t:arm for t in THEMES}
            write(arm+"_step.json",update_trace(data,panel,arm,assignment))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["preview","full"])
    torch.set_num_threads(1)
    run(parser.parse_args().phase)
