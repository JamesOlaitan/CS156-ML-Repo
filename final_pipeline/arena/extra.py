"""Post-hoc validation experiment on drift. Separate results from the main field."""
from . import play
from .summary import load,summary
import time
import pandas as pd
import torch

def main():
    files={'S400':play.HERE.parent/'engine/results/supervised.pt',
           'R400':play.HERE.parent/'engine/results/anchored/r024.pt'}
    original=play.checkpoint
    def resolve(name,stage):
        if name in files:return files[name]
        return original(name,stage)
    play.checkpoint=resolve
    torch.set_num_threads(1)
    while not (files['R400'].is_file() and (play.OUT/'before_rapid.json.gz').exists()):time.sleep(15)
    games=[]
    for fmt in ['bullet','rapid']:
        play.run([('S400','B400'),('R400','B400'),('R400','S400')],fmt,'test','drift')
        games.append(load('drift',fmt))
    summary(pd.concat(games),['format','player','opponent']).to_csv(play.OUT/'drift.csv',index=False)
if __name__=='__main__':main()
