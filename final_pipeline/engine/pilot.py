import chess
import torch
import time
import json
from itertools import islice
from .network import load_model,RUN
from .supervise import rows
from .search import search

def run():
    torch.set_num_threads(2)
    boards=[chess.Board(r['fen']) for r in islice(rows('train'),128)]
    out=[]
    for device in ['cpu','mps']:
        if device=='mps' and not torch.backends.mps.is_available():
            continue
        model=load_model("supervised", device)
        for n,w in ([(1,8), (16,8)] if device=='cpu' else [(1,8),(16,8),(64,4),(64,8),(128,4)]):
            search(model,boards[:n],sims=8,width=w)
            start=time.perf_counter()
            rs=search(model,boards[:n],sims=400,width=w)
            seconds=time.perf_counter()-start
            assert all(sum(r.visits.values())==400 for r in rs)
            out.append(dict(device=device, batch=n, width=w, sims=400, s=seconds,
                       simulations_per_s=n*400/seconds, ms_per_board=seconds*1000/n,
                       avg_depth=sum(r.mean_depth for r in rs)/n))
            print(json.dumps(out[-1]),flush=True)
    (RUN/"pilot.json").write_text(json.dumps(out,indent=2))

if __name__=="__main__":
    run()
