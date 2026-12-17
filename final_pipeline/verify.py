"""Validate the submitted bytes and rerun the short CPU examples in a clean copy."""
import argparse,hashlib,os,json,subprocess,sys,shutil
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    checks=BASE/'SHA256SUMS'
    if checks.exists():
        rows=checks.read_text().splitlines()
        for line in rows:
            required,name=line.split('  ',1)
            assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==required,name
        print(len(rows),'checksums verified.',flush=True)
    folder=BASE/'final_pipeline'
    subprocess.run([sys.executable,str(folder/'ghost/demo.py')],check=True)
    subprocess.run([sys.executable,str(folder/'fresh/verify_independent.py')],check=True)
    if checks.exists() or (folder/'arena/results/pairs.csv').exists():
        subprocess.run([sys.executable,'-B','-m','final_pipeline.arena.audit','--complete','--drift','--portable'],
                       check=True,cwd=BASE)
    if shutil.which(os.getenv('CXX','c++')):
        subprocess.run([sys.executable,'-m','final_pipeline.engine.test_search'],check=True,cwd=BASE)
    subprocess.run([sys.executable,'-m','unittest','detector.test_rules'],check=True,cwd=folder/'music')
    if args.execute:
        import nbformat as nb
        from .notebook import execute
        book=nb.read(folder/'Beating_My_Ghost.ipynb',as_version=4)
        nb.validate(book)
        assert all(c.execution_count is not None for c in book.cells if c.cell_type=='code')
        assert not any(o.output_type=='error' for c in book.cells for o in c.get('outputs',[]))
        execute(book,folder)
        print('Fresh-folder test passed.')
if __name__=='__main__':main()
