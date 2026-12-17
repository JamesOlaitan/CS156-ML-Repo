"""Build an explicit allowlist archive, then verify it offline from an empty directory."""
import argparse, hashlib, json, os, sys, subprocess, tempfile, zipfile, re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
OUT=PROJECT/'output'
BASE='Beat_Your_Ghost/'
EXTRA=('data_pipeline.py','risk_metrics.py','maia_transfer.py','maia_features.py',
       'data/raw/selected_games.jsonl.gz','data/raw/prior_pilot_game_urls.json','data/processed/positions.csv.gz',
       'data/processed/metadata.json','data/README.md')
def eligible(p):
    r=p.relative_to(ROOT)
    if p.is_symlink() or not p.is_file():return False
    if any(k.startswith('.') or k in {'__pycache__','review','cache','tmp'} for k in r.parts):return False
    if len(r.parts)==1:return p.name in ('README.md','Beating_My_Ghost.ipynb','Explore.html','Arena.html','check_personality.py','notebook.py','notebook_files.txt','setup_cell.py','runtime.py','requirements.txt','verify.py','deliver.py','__init__.py')
    if r.parts[0] not in {'arena','clocks','endgames','engine','fresh','ghost','interpretation','music','practice','report','transformers'}:return False
    if 'pilot_' in p.name:return False
    if r.parts[0]=='music' and p.name in ('bundle.py','listening_page.py','the_last_tenth.wav'):return False
    if p.name in ('The_Last_Tenth.ipynb','server_log.json','votes.json','practice.json','demo.json','session.json'):return False
    if p.name in ('preferences.csv','effects.csv') and r.parts[0]=='music' and not (ROOT/'music/study/listener.json').exists():return False
    if p.suffix=='.pt':
        return str(r.parent) in ('transformers/results/primary','transformers/results/masked','engine/results') or (
            str(r.parent) in ['engine/results/'+f for f in ['A','B','anchored']] and p.name=='r024.pt')
    if p.suffix=='.wav':return p.name=='cinematic_backing.wav'
    if p.suffix=='.gz' and p.name.startswith('r0') and r.parts[0]=='engine':return str(r)=='engine/results/B/r001.jsonl.gz'
    if p.suffix=='.jsonl' and p.stem in ('forced','supplement','triplets_sf'):return False
    if p.suffix=='.json' and 'rounds' in r.parts:return False
    if p.suffix=='.png' and p.with_suffix('.pdf').exists():
        return p.name in ('decoder_board.png','budget-study.png','progress-study.png','search_stories.png','checks.png','benchmark.png','visits.png','patch.png','learning.png')
    return p.suffix in {'.npz','.py','.cpp','.hpp','.md','.txt','.csv','.gz','.jsonl','.json','.html','.css','.js','.svg','.tex','.pdf','.png','.sh','.pgn','.mid','.in'}
def data(f):
    buf=f.read_bytes()
    if f==ROOT/'Beating_My_Ghost.ipynb' and (OUT/f.name).exists():
        full=(OUT/f.name).read_bytes()
        # Never substitute another run's audio if cells have been edited.
        def inputs(raw):
            return [(c['id'],c['source']) for c in json.loads(raw)['cells']]
        if inputs(full)==inputs(buf):
            buf=full
    if f.suffix in ('.json','.jsonl','.md','.csv','.txt','.ipynb','.tex') and str(PROJECT).encode() in buf:
        buf=buf.replace((str(PROJECT)+'/').encode(),b'')
    return buf
def write(path,items):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        sums=[]
        for title,file in sorted(items):
            part=data(file)
            if title=='README.md':
                part=b'# Beating My Ghost\n\nOpen [the paper](Beat_Your_Ghost.pdf), [the executed notebook](final_pipeline/Beating_My_Ghost.ipynb), [the matches](final_pipeline/Arena.html), [the search explorer](final_pipeline/Explore.html), [the replay](final_pipeline/music/Replay.html) or [the run guide](final_pipeline/README.md).\n'
            sums.append(hashlib.sha256(part).hexdigest()+'  '+title+'\n')
            z.writestr(BASE+title,part)
        z.writestr(BASE+'SHA256SUMS',''.join(sums))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
        assert not any('/.local/' in k or any(t in k for t in ('/cache/','/.cache/','.sqlite','/votes.json','/practice.json','/.env')) for k in z.namelist())
    tmp.replace(path)
    print(path.name,len(items),'files',round(path.stat().st_size/1e6,2),'MB',flush=True)
def export(out=OUT,adapters=False):
    if adapters:
        names='original A B combined transformer practical'.split()
        files=[ROOT/'ghost/weights'/(k+'.pt') for k in names]+[ROOT/'fresh/weights/updated.pt']
        assert all(k.exists() for k in files)
        write(out/'Personal_Adapters.zip',[(str(f.relative_to(PROJECT)),f) for f in files])
        return
    files=[f for f in ROOT.rglob('*') if eligible(f)]
    files.extend([PROJECT/'pipeline_2'/name for name in EXTRA])
    archive=out/'Beat_Your_Ghost.zip'
    write(archive,[(str(f.relative_to(PROJECT)),f) for f in files]+[
        ('Beat_Your_Ghost.pdf',OUT/'pdf/Beat_Your_Ghost.pdf'),('README.md',ROOT/'README.md')])
    return archive
def verify(archive):
    with tempfile.TemporaryDirectory(dir=str(PROJECT/'tmp'),prefix='submissionQA-') as temp:
        with zipfile.ZipFile(archive) as z:z.extractall(temp)
        base=Path(temp)/BASE
        env={**os.environ,'PYTHONPATH':'','PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':temp+'/mpl','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'}
        subprocess.run([sys.executable,'-m','final_pipeline.verify','--execute'],check=True,cwd=base,env=env)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--adapters',action='store_true')
    ap.add_argument('--draft',action='store_true')
    a=ap.parse_args()
    target=PROJECT/'tmp/final-report' if a.draft else OUT
    if a.verify:
        if a.adapters:ap.error("The verification suite requires the project archive.")
        target.mkdir(exist_ok=True,parents=True)
        # An interrupted refresh must not overwrite the last verified ZIP.
        with tempfile.TemporaryDirectory(dir=target,prefix='.checking-') as stage:
            archive=export(Path(stage))
            verify(archive)
            archive.replace(target/archive.name)
    else:
        export(target,a.adapters)
