"""Only audio for the current randomized blind trial can be retrieved over localhost."""
import os, json, hashlib, time, threading, sys, webbrowser, argparse
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
HERE=Path(__file__).resolve().parent
MUSIC=HERE.parent
LOCAL=MUSIC.parent/'.local'
AUDIO=MUSIC.parents[1]/'tmp/benchmark/recordings'
class Ballot:
    def __init__(self,key,log):
        data=json.loads(key.read_text())
        assert data['frozen']==hashlib.sha256((HERE/'frozen.csv').read_bytes()).hexdigest()
        self.hash=hashlib.sha256(key.read_bytes()).hexdigest()
        self.trials=data['trials']
        self.log=log
        for trial in self.trials:
            for f,h in zip(trial['audio'],trial['hashes'],strict=True):assert hashlib.sha256((AUDIO/f).read_bytes()).hexdigest()==h
    def current(self):
        rec=json.loads(self.log.read_text()) if self.log.exists() else {'plan':self.hash,'answers':[]}
        assert rec['plan']==self.hash
        return rec
    def state(self):
        i=len(self.current()['answers'])
        return dict(i=i,stage='finished' if i==len(self.trials) else ('pair' if i<48 else 'rate'))
    def audio(self,i,k):
        assert i==self.state()['i'] and k in [0,1]
        return (AUDIO/self.trials[i]['audio'][k]).read_bytes()
    def vote(self,d):
        rec=self.current()
        i=len(rec['answers'])
        if d.get('i')==i and i<len(self.trials):
            vote=d['vote']
            assert vote in (['a','b','tie','skip'] if i<48 else ['1','2','3','4','5','skip'])
            rec['answers'].append(dict(vote=vote,time=time.time()))
            self.log.parent.mkdir(parents=True,exist_ok=True)
            tmp=self.log.with_suffix('.tmp')
            with tmp.open('w') as f:
                json.dump(rec,f);f.flush();os.fsync(f.fileno())
            os.replace(tmp,self.log)
        return self.state()
lock=threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def send(self,body,mime='application/json'):
        if isinstance(body,dict):body=json.dumps(body).encode()
        self.send_response(200)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers();self.wfile.write(body)
    def guard(self):
        host=f'127.0.0.1:{self.server.server_port}'
        return self.headers.get('Host')==host and self.headers.get('Origin','http://'+host)=='http://'+host
    def do_GET(self):
        if not self.guard():return self.send_error(403)
        if self.path=='/':return self.send((HERE/'listen.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/state':return self.send(self.server.ballot.state())
        if self.path.startswith('/clip/'):
            try:
                _,_,i,k=self.path.split('/')
                return self.send(self.server.ballot.audio(int(i),int(k)),'audio/wav')
            except (AssertionError,ValueError,IndexError):pass
        self.send_error(404)
    def do_POST(self):
        if not self.guard() or self.path!='/vote' or self.headers.get('Content-Type')!='application/json':return self.send_error(403)
        try:
            n=int(self.headers.get('Content-Length','0'));assert 0<n<512
            with lock:r=self.server.ballot.vote(json.loads(self.rfile.read(n)))
            self.send(r)
        except (AssertionError,ValueError,KeyError):self.send_error(400)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--open',action='store_true')
    ap.add_argument('--test',action='store_true')
    args=ap.parse_args()
    if args.test:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            b=Ballot(HERE/'plan.json',Path(temp)/'test.json')
            for i in range(72):
                for k in range(2 if i<48 else 1):assert b.audio(i,k)[:4]==b'RIFF'
                d=dict(i=i,vote='a' if i<48 else '5')
                assert b.vote(d)==b.vote(d)
            assert b.state()==dict(i=72,stage='finished')
            print('72 simulated votes, stale-click rejection and audio checks passed')
        return
    ballot=Ballot(HERE/'plan.json',LOCAL/'votes.json')
    url='http://127.0.0.1:8158/'
    try:srv=ThreadingHTTPServer(('127.0.0.1',8158),Handler)
    except OSError as exc:
        if exc.errno==48 and args.open:
            import urllib.request
            with urllib.request.urlopen(url+'state',timeout=2) as f:assert 'stage' in json.load(f)
            webbrowser.open(url)
            return
        raise
    srv.ballot=ballot
    if args.open:threading.Timer(.3,webbrowser.open,args=[url]).start()
    print(url,flush=True);srv.serve_forever()
if __name__=='__main__':main()
