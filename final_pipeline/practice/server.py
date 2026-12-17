"""Single-player local practice. No internet calls, no answer key served to the player."""
import os, argparse, json, time, secrets, threading, random, hashlib, webbrowser
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import chess,chess.svg
HERE=Path(__file__).resolve().parent
PACIFIC=ZoneInfo('America/Los_Angeles')
DB=HERE.parent/'.local'/'practice.json'
LIMIT=20
STUDY=75
PHASES=('baseline','immediate','retention')
CARDS=json.loads((HERE/'cards.json').read_text())
RNG=random.Random(1562026)
ORDER=list(CARDS);RNG.shuffle(ORDER)
LESSONS=[c for k in ORDER for c in CARDS[k]]
ROWS=[r for r in json.loads((HERE/'transfer.json').read_text()) if r['split']=='human']
TESTS={}
for phase in PHASES:
    bytheme={k:[r for r in ROWS if r['phase']==phase and r['theme']==k] for k in sorted({r['theme'] for r in ROWS})}
    for group in bytheme.values():RNG.shuffle(group)
    seq=[]
    for j in range(6):
        keys=list(bytheme)
        while True:
            RNG.shuffle(keys)
            if not seq or keys[0]!=seq[-1]['theme']:break
        seq.extend(bytheme[k][j] for k in keys)
    TESTS[phase]=seq
PROTOCOL=hashlib.sha256(json.dumps([TESTS,LESSONS,LIMIT,STUDY],sort_keys=True).encode()).hexdigest()
def initial():
    return dict(protocol=PROTOCOL,stage='welcome',i=0,phase='baseline',rev=0,attempts=[],studies=[],breaks=[],opened=None)
def remaining(s,now):
    if s['stage']=='trial':return max(0.,s['opened']+LIMIT-now)
    if s['stage']=='lesson':return max(0.,STUDY-s['visible'])
    return None
def finish_trial(s,now,move):
    row=TESTS[s['phase']][s['i']]
    s['attempts'].append(dict(id=row['id'],index=s['i'],phase=s['phase'],start=s['opened'],end=now,
        elapsed=min(LIMIT,now-s['opened']),uci=move,timeout=move is None,interrupted=s['interrupted']))
    s.update(i=s['i']+1,stage='ready',opened=None)
    if s['i']==30:
        s['stage']={'baseline':'class','immediate':'overnight','retention':'complete'}[s['phase']]
        s['i']=0
        if s['stage']=='overnight':
            tomorrow=datetime.fromtimestamp(s['lessons_end'],PACIFIC).date()+timedelta(days=1)
            s['unlock']=datetime.combine(tomorrow,datetime.min.time().replace(hour=5),tzinfo=PACIFIC).timestamp()
            # A session spilling over midnight can still be tested after sleep that morning.
            if datetime.fromtimestamp(s['lessons_end'],PACIFIC).hour<5:
                s['unlock']=datetime.fromtimestamp(s['lessons_end'],PACIFIC).replace(hour=6,minute=0,second=0).timestamp()
def transition(s,action,d,now):
    if d.get('rev')!=s['rev']:return
    st=s['stage']; i=s['i']
    if st=='trial' and remaining(s,now)<=0:
        finish_trial(s,now,None)
    elif action=='advance' and st=='welcome':s.update(stage='warm')
    elif st=='warm' and action=='play':
        chess.Board().parse_uci(d['move'])
        if d['move']!='e2e4':raise ValueError("For the warm-up, move e2 to e4.")
        s.update(stage='ready')
    elif st=='ready' and action=='advance':
        s.update(stage='trial',opened=now,interrupted=False)
        if s['phase']=='retention' and i==0:s['retention_start']=now
    elif st=='trial' and action=='play':
        b=chess.Board(TESTS[s['phase']][i]['fen'])
        if not b.parse_uci(d['move']):raise ValueError()
        finish_trial(s,now,d['move'])
    elif st=='trial' and action=='hidden':
        s['interrupted']=True;return
    elif st=='class' and action=='advance':
        s.update(stage='lesson',opened=now,visible=0,beat=now,choice=None,paused=False)
    elif st=='lesson' and action in ('pulse','hidden','play','reveal'):
        if not s['paused']:s['visible']=min(STUDY,s['visible']+min(1.6,max(0.,now-s['beat'])))
        s.update(beat=now,paused=action=='hidden')
        card=LESSONS[i]
        if action=='play' and s['choice'] is None and s['visible']<20:
            if not chess.Board(card['fen']).parse_uci(d['move']):raise ValueError()
            s['choice']=d['move']
        if s['choice'] is None and (action=='reveal' or s['visible']>=20):s['choice']=''
        if s['visible']>=STUDY:
            s['studies'].append(dict(id=card['id'],start=s['opened'],end=now,visible=s['visible'],uci=s['choice']))
            s.update(stage='class',i=i+1,opened=None)
            if s['i']==len(LESSONS):s.update(stage='ready',phase='immediate',lessons_end=now,i=0)
        else:return
    elif st=='overnight' and action=='return' and now>=s['unlock']:
        if d.get('practiced') not in ['yes','no']:raise ValueError('Select one option.')
        s.update(stage='ready',phase='retention',intervening=d['practiced'],notes=str(d.get('notes',''))[:500])
    else:return
    s['rev']+=1
def present(s,now):
    stage=s['stage']; i=s['i']
    data=dict(stage=stage,phase=s['phase'],i=i,rev=s['rev'],seconds=remaining(s,now),count=len(s['attempts']))
    if stage=='overnight':data.update(unlocked=now>=s['unlock'])
    if stage in ('trial','warm','lesson'):
        if stage=='lesson':
            r=LESSONS[i]
            data.update(title=r['title'],rule=r['rule'],question=r['question'])
            if s['choice'] is not None:
                data.update(paths=[{k:v for k,v in p.items() if k!='expected'} for p in r['paths']],arrows=r['arrows'],choice=s['choice'])
            b=chess.Board(r['fen'])
        elif stage=='warm':b=chess.Board()
        else:b=chess.Board(TESTS[s['phase']][i]['fen'])
        data.update(fen=b.fen(),moves=[m.uci() for m in b.legal_moves])
    return data
def save(s,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(s,f,indent=1)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def handle(d,path,now):
    s=json.loads(path.read_text()) if path.exists() else initial()
    if s['protocol']!=PROTOCOL:raise RuntimeError("Protocol mismatch")
    old=s.copy()
    if s['stage']=='trial' and remaining(s,now)<=0:
        finish_trial(s,now,None);s['rev']+=1
    elif d:transition(s,d['action'],d,now)
    if old!=s:save(s,path)
    return present(s,now)
lock=threading.Lock()
SPRITES='<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>'+''.join(chess.svg.PIECES.values())+'</defs></svg>'
class Server(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def deliver(self,body,typ='application/json',status=200):
        if not isinstance(body,str):body=json.dumps(body)
        payload=body.encode()
        self.send_response(status)
        self.send_header('Content-Type',typ+'; charset=utf-8')
        self.send_header('Content-Length',str(len(payload)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers();self.wfile.write(payload)
    def check(self):
        host='127.0.0.1:'+str(self.server.server_port)
        return self.headers.get('Host')==host and self.headers.get('Origin','http://'+host)=='http://'+host
    def do_GET(self):
        if not self.check():return self.send_error(403)
        if self.path=='/':return self.deliver((HERE/'index.html').read_text().replace('<!--SPRITES-->',SPRITES),'text/html')
        if self.path in ('/app.js','/app.css'):
            return self.deliver((HERE/self.path[1:]).read_text(),'text/javascript' if self.path.endswith('js') else 'text/css')
        if self.path=='/state':
            with lock:res=handle(None,self.server.db,time.time())
            return self.deliver(res)
        self.send_error(404)
    def do_POST(self):
        if not self.check() or self.path!='/step' or self.headers.get('Content-Type')!='application/json':return self.send_error(403)
        n=int(self.headers.get('Content-Length','0'))
        if not (0<n<5000):return self.send_error(400)
        try:
            d=json.loads(self.rfile.read(n))
            with lock:res=handle(d,self.server.db,time.time())
            self.deliver(res)
        except (KeyError,ValueError,TypeError,AttributeError):
            self.deliver({'error':'Try a legal move. For the warm-up, play e2 to e4.'},status=400)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--demo',action='store_true')
    ap.add_argument('--open',action='store_true')
    args=ap.parse_args()
    port=8157 if args.demo else 8156
    url=f'http://127.0.0.1:{port}/'
    try:server=ThreadingHTTPServer(('127.0.0.1',port),Server)
    except OSError as exc:
        if exc.errno==48 and args.open:
            import urllib.request
            with urllib.request.urlopen(url+'state',timeout=2) as f:assert 'stage' in json.load(f)
            webbrowser.open(url)
            return
        raise
    server.db=DB.with_name('demo.json') if args.demo else DB
    print(url,PROTOCOL,flush=True)
    if args.open:threading.Timer(.25,webbrowser.open,args=[url]).start()
    server.serve_forever()
if __name__=='__main__':main()
