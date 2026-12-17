import time
import torch
from .network import Network

def benchmark(device):
    torch.set_num_threads(3)
    model = Network().eval().to(device)
    with torch.inference_mode():
        for n in (32, 128, 384):
            x = torch.randn(n,18,8,8)
            for _ in range(4):
                model(x.to(device))[0].cpu()
            start=time.perf_counter()
            for _ in range(75):
                model(x.to(device))[0].cpu()
            print(device, n, int(75*n/(time.perf_counter()-start)), "leaves/s",flush=True)
    model.train()
    opt=torch.optim.AdamW(model.parameters())
    x=torch.rand(256,18,8,8,device=device)
    start=time.perf_counter()
    for i in range(60):
        y,z=model(x)
        opt.zero_grad()
        (y.square().mean()+z.square().mean()).backward()
        opt.step()
    z.detach().cpu()
    print(device,"avg epoch (30k) seconds",round((time.perf_counter()-start)*30000/(60*256),2),flush=True)

if __name__=="__main__":
    if torch.backends.mps.is_available():
        benchmark("mps")
    benchmark("cpu")
