"""This driver can run while training is in progress. Only consume complete saved rounds."""
import subprocess,sys,time,datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent
def gate(paths):
    while not all(path.exists() for path in paths):
        time.sleep(12)
def run(module,*args):
    print(datetime.datetime.now(),module,*args,flush=True)
    subprocess.run([sys.executable,'-u','-m','final_pipeline.arena.'+module,*args],cwd=HERE.parents[1],check=True)
if __name__=='__main__':
    gate([HERE.parent/'engine/results'/k/'r024.pt' for k in 'AB'])
    run('play','qualify')
    try:run('summary','qualify')
    except subprocess.CalledProcessError:
        gate([HERE.parent/'engine/results/sweep'/f'{k}_summary.csv' for k in 'AB'])
        run('summary','qualify')
    run('play','before')
    run('play','field')
    run('play','deep')
    gate([HERE.parent/'ghost/weights'/f'{k}.pt' for k in ('A','B','combined','transformer','practical')])
    run('play','after')
    run('summary','final')
