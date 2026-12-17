# Run All uses the same files from a checkout, the course archive or GitHub.
from pathlib import Path
import hashlib, importlib.util, os, subprocess, sys, tempfile, urllib.request, zipfile

def project_folder():
    expected = 'RELEASE_SHA256'
    filename = f'run_all_{expected[:12]}.zip'
    local = (Path.cwd(), Path.cwd()/'final_pipeline')
    for folder in local:
        manifest = folder/'notebook_files.txt'
        if manifest.is_file() and all((folder.parent/p).is_file() for p in manifest.read_text().splitlines()):
            return folder
    work = Path(tempfile.mkdtemp(prefix='beating_my_ghost_'))
    bundle = next((p/filename for p in local if (p/filename).is_file()), None)
    if bundle is None:
        print('Getting the saved models, game records, plots and music from GitHub…')
        url = 'https://raw.githubusercontent.com/JamesOlaitan/CS156-ML-Repo/main/final_pipeline/'
        bundle = work/filename
        with urllib.request.urlopen(url + filename, timeout=120) as response:
            bundle.write_bytes(response.read())
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != expected:
        raise ValueError('The notebook and its files do not match. Download the current notebook and run it again.')
    with zipfile.ZipFile(bundle) as z:
        if any(not (work/p).resolve().is_relative_to(work.resolve()) for p in z.namelist()):
            raise ValueError('Unexpected archive path.')
        z.extractall(work)
    return work/'final_pipeline'

ROOT = project_folder()
packages = {'chess':'chess>=1.11.2', 'numpy':'numpy>=1.24', 'pandas':'pandas>=2.0',
            'scipy':'scipy>=1.10', 'torch':'torch>=2.2', 'sklearn':'scikit-learn>=1.3',
            'threadpoolctl':'threadpoolctl>=3'}
missing = [pkg for key,pkg in packages.items() if importlib.util.find_spec(key) is None]
if missing:
    print('Installing', ', '.join(missing))
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', *missing])
    importlib.invalidate_caches()
