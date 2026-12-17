"""Trace one real board through the first self-attention block and perturb one edge at a time."""
import csv
import json
import math
import chess
import torch

from final_pipeline.engine import MOVES, move_id, encode
from . import load_model
from .audit import BISHOP
from .model import RUN, WIDTH, HEADS

DIM = WIDTH//HEADS
FOCUS = chess.E2
PAWN = chess.C4
SQUARES = [FOCUS,chess.G2,PAWN,chess.F3,chess.D1]
MOVES_OF_INTEREST = ["e2f3","g2f3"]


def heads(x):
    return x.reshape(len(x),64,HEADS,DIM).transpose(1,2)


def summarize(raw, value, ids):
    allowed = raw.index_select(1,ids)
    prob = allowed.softmax(1)
    idx = [ids.tolist().index(MOVES.index(s)) for s in MOVES_OF_INTEREST]
    return [dict(bishop_p=float(p[idx[0]]),pawn_p=float(p[idx[1]]),
                 bishop_logit=float(z[idx[0]]),pawn_logit=float(z[idx[1]]),
                 margin=float(z[idx[0]]-z[idx[1]]),value=float(v),
                 winner=MOVES[int(ids[z.argmax()])])
            for z,p,v in zip(allowed,prob,value)]


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    model = load_model("encoder")
    board = chess.Board(BISHOP)
    ids = torch.tensor([move_id(board,m) for m in board.legal_moves])
    x = torch.tensor(encode(board))[None]
    planes = x.flatten(2).transpose(1,2)
    t = model.token(planes)+model.position
    first = model.layers[0]
    attn = first.attend
    z = first.norm(t)
    query = heads(attn.q(z))
    key, value = map(heads,attn.kv(z).chunk(2,dim=2))
    offset = model.relative.index_select(1,model.offset).reshape(1,HEADS,64,64)
    scores = (query @ key.transpose(-1,-2))/math.sqrt(DIM) + offset
    weights = scores.softmax(-1)
    # Choose the most visible c4 weight for illustration, before any intervention.
    h = int(weights[0,:,FOCUS,PAWN].argmax())
    context = weights @ value
    joined = context.transpose(1,2).reshape(1,64,WIDTH)
    projected = attn.out(joined)
    residual = t + projected
    ff = first.mix(residual)
    output = residual + ff
    torch.testing.assert_close(output,first(t,bias=offset))

    def finish(b):
        for layer in model.layers[1:]:
            b = layer(b,bias=offset)
        last = model.norm(b)
        return last, model.policy(last), model.value(last).flatten()

    memory, raw, estimate = finish(output)
    ref_logits,ref_value = model(x)
    torch.testing.assert_close(raw, ref_logits)
    torch.testing.assert_close(estimate,ref_value)
    normal = summarize(raw,estimate,ids)[0]
    trace = {"fen":BISHOP,"checkpoint":"encoder_primary","epoch":model.epoch,
             "indexing":"Zero-based, rows ordered a1, b1, ... h8.",
             "dimensions":{"planes":18,"squares":64,"width":WIDTH,"heads":HEADS,
                           "head_width":DIM,"blocks":len(model.layers),"legal_moves":len(ids)},
             "head":h,"selection":"Largest e2 query weight on c4 in the first block, before intervening.",
             "normal":normal, "squares":{}, "e2_reads_c4":{}}
    for i in SQUARES:
        active=planes[0,i].nonzero().flatten()
        wq = attn.q.weight[h*DIM]
        wk = attn.kv.weight[h*DIM]
        wv = attn.kv.weight[WIDTH+h*DIM]
        terms = joined[0,i]*attn.out.weight[0]
        norm2 = first.mix[0](residual)[0,i]
        hidden = first.mix[1](norm2)
        activated = first.mix[2](hidden)
        ff_terms=activated*first.mix[3].weight[0]
        torch.testing.assert_close((z[0,i]*wq).sum(),query[0,h,i,0])
        torch.testing.assert_close((z[0,i]*wk).sum(),key[0,h,i,0])
        torch.testing.assert_close((z[0,i]*wv).sum(),value[0,h,i,0])
        torch.testing.assert_close(terms.sum()+attn.out.bias[0],projected[0,i,0])
        torch.testing.assert_close(ff_terms.sum()+first.mix[3].bias[0],ff[0,i,0])
        trace["squares"][chess.square_name(i)] = dict(
            piece=board.piece_at(i).symbol(),active_planes=active.tolist(),
            embedding_terms=model.token.weight[0,active].tolist(),embedding_bias=float(model.token.bias[0]),
            position=float(model.position[0,i,0]),token=t[0,i].tolist(),token_mean=float(t[0,i].mean()),
            token_variance=float(t[0,i].var(unbiased=False)),eps=first.norm.eps,
            gamma=float(first.norm.weight[0]),beta=float(first.norm.bias[0]),normalized=z[0,i].tolist(),
            query_first_terms=(wq*z[0,i]).tolist(),key_first_terms=(wk*z[0,i]).tolist(),
            value_first_terms=(wv*z[0,i]).tolist(),
            query=query[0,h,i].tolist(),key=key[0,h,i].tolist(),value=value[0,h,i].tolist(),
            context=context[0,h,i].tolist(),projection_terms=terms.tolist(),
            projection_by_head=terms.view(HEADS,DIM).sum(-1).tolist(),output_bias=float(attn.out.bias[0]),
            attention_out=float(projected[0,i,0]),after_skip=float(residual[0,i,0]),
            norm2=norm2.tolist(),hidden0_linear=float(hidden[0]),hidden0_activated=float(activated[0]),
            mix_out_terms=ff_terms.tolist(),mix_out_bias=float(first.mix[3].bias[0]),
            mix_out=float(ff[0,i,0]),block_out=float(output[0,i,0]),
            final_representation=memory[0,i].tolist())
    products=query[0,h,FOCUS]*key[0,h,PAWN]
    contributions=weights[0,h,FOCUS]*value[0,h,:,0]
    row=scores[0,h,FOCUS]
    torch.testing.assert_close(contributions.sum(),context[0,h,FOCUS,0])
    trace["e2_reads_c4"] = dict(
        products=products.tolist(),dot=float(products.sum()),scaled_dot=float(products.sum()/math.sqrt(DIM)),
        relative_bias=float(offset[0,h,FOCUS,PAWN]),attention_score=float(row[PAWN]),
        numerator=float(row[PAWN].exp()),denominator=float(row.exp().sum()),
        weight=float(weights[0,h,FOCUS,PAWN]),value0=float(value[0,h,PAWN,0]),
        contribution=float(contributions[PAWN]),other_63=float(contributions.sum()-contributions[PAWN]),
        context0=float(context[0,h,FOCUS,0]),weights=weights[0,h,FOCUS].tolist(),
        value0_by_square=value[0,h,:,0].tolist(),contributions=contributions.tolist())
    for sq in MOVES_OF_INTEREST:
        m=chess.Move.from_uci(sq)
        src,dst,a,b=model.policy.head(memory)[0].split((8,8,1,1),-1)
        products = src[m.from_square]*dst[m.to_square]
        bias = model.policy.bias[MOVES.index(sq)]
        score = products.sum()/math.sqrt(8)+a[m.from_square,0]+b[m.to_square,0]+bias
        torch.testing.assert_close(score,raw[0,MOVES.index(sq)])
        trace[sq] = dict(products=products.tolist(),dot=float(products.sum()),
                         scaled_dot=float(products.sum()/math.sqrt(8)),origin=float(a[m.from_square,0]),
                         destination=float(b[m.to_square,0]),bias=float(bias),score=float(score),
                         denominator=float(raw[0,ids].exp().sum()))

    # Change one query-key logit, with the remaining attention row renormalized.
    interventions=[(src,j,k,0.) for src in (FOCUS,chess.G2) for j in range(HEADS) for k in range(64)]
    interventions += [(FOCUS,h,PAWN,mul) for mul in (.5,1.,2.)]
    rows=[]
    for start in range(0,len(interventions),32):
        batch=interventions[start:start+32]
        altered=scores.expand(len(batch),-1,-1,-1).clone()
        for n,(src,j,k,mul) in enumerate(batch):
            altered[n,j,src,k]+= math.log(mul) if mul>0 else -torch.inf
        new_weights=altered.softmax(-1)
        altered_context=new_weights@value
        new_residual=t + attn.out(altered_context.transpose(1,2).reshape(len(batch),64,WIDTH))
        new_output=new_residual+first.mix(new_residual)
        _, logit, v = finish(new_output)
        for n,((src,j,k,mul),out) in enumerate(zip(batch,summarize(logit,v,ids))):
            w=weights[0,j,src,k].item()
            modified=float(altered_context[n,j,src,0])
            expected=(float(context[0,j,src,0])+(mul-1)*w*float(value[0,j,k,0]))/(1+(mul-1)*w)
            assert math.isclose(modified,expected,abs_tol=2e-5)
            rows.append(dict(query=chess.square_name(src),head=j,key=chess.square_name(k),
                         multiplier=mul,weight=w,new_weight=float(new_weights[n,j,src,k]),
                         original_context0=float(context[0,j,src,0]),modified_context0=modified,
                         block_out=float(new_output[n,src,0]),**out,
                         delta_bishop_pp=(out["bishop_p"]-normal["bishop_p"])*100,
                         delta_margin=out["margin"]-normal["margin"]))
    focus=[r for r in rows if r["query"]=="e2" and r["head"]==h and r["key"]=="c4"]
    assert abs(focus[2]["delta_bishop_pp"])<1e-3
    trace["change_c4_weight"]=focus
    trace["controls"]=[]
    for src in ("e2","g2"):
        comparable=[r for r in rows if r["query"]==src and r["multiplier"]==0.]
        trace["controls"].append(dict(query=src,n=len(comparable),
                    new_choice=sum(r["winner"]!=normal["winner"] for r in comparable),
                    highest_weight=max(comparable,key=lambda r:r["weight"]),
                    largest_effect=max(comparable,key=lambda r:abs(r["delta_bishop_pp"])),
                    pawn_across_heads=[r for r in comparable if r["key"]=="c4"]))
    with (RUN/"attention_edges.csv").open("w") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RUN/"attention.json").write_text(json.dumps(trace,indent=2,allow_nan=False)+"\n")
    print("Head index",h,normal)
    print("Intervention",focus[0])
    for c in trace["controls"]:
        print(c["query"],c["new_choice"],c["highest_weight"],c["largest_effect"])


if __name__=="__main__":
    run()
