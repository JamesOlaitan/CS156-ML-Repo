"""Exercise a full mock player, restart at each request, never touch the real record."""
from tempfile import TemporaryDirectory
from server import *
with TemporaryDirectory() as tmp:
    now=datetime(2026,12,16,23,30,tzinfo=PACIFIC).timestamp()
    f=Path(tmp)/'sim.json'
    def step(action=None,wait=0,**kw):
        global now,s
        now+=wait
        s=handle(dict(action=action,rev=s['rev'],**kw) if action else None,f,now)
        if s['stage']=='trial':
            assert not set(s).intersection(['id','solution','rating','theme','paths','title','direct','choice'])
        return s
    s=step()
    step('advance');step('play',move='e2e4')
    for ph in PHASES:
        assert s['stage']=='ready' and s['phase']==ph
        for j in range(30):
            assert s['i']==j
            step('advance')
            assert s['stage']=='trial'
            last=s['rev']
            if j==2:
                step('hidden')
                step(wait=18.5)
                assert s['seconds']==1.5
                step('play',2,move=s['moves'][0])
            else:step('play',15,move=s['moves'][0])
            assert s==handle(dict(action='play',rev=last,move='e2e4'),f,now)
        if ph=='baseline':
            for j in range(16):
                assert s['stage']=='class'
                step('advance')
                assert s['stage']=='lesson' and 'paths' not in s
                if j%2==0:step('play',1,move=s['moves'][0])
                else:step('reveal',1)
                assert s.get('paths')
                step('hidden');step('pulse',25);assert s['seconds']==74
                for k in range(74):step('pulse',1)
        if ph=='immediate':
            assert s['stage']=='overnight' and not s['unlocked']
            step('return',1,practiced='no')
            assert s['stage']=='overnight'
            now=datetime(2026,12,17,7,0,tzinfo=PACIFIC).timestamp()
            assert step()['unlocked']
            step('return',practiced='no')
    x=json.loads(f.read_text())
    assert s['stage']=='complete' and len(x['studies'])==16 and len(x['attempts'])==90
    assert len(set(m['id'] for m in x['attempts']))==90
    assert sum(m['timeout'] for m in x['attempts'])==sum(m['interrupted'] for m in x['attempts'])==3
    print('Passed 90 trials, late clicks, hidden tabs, duplicates, 16 lessons, overnight retest',PROTOCOL)
