'use strict';
const $=id=>document.getElementById(id), app=$('app');
const phases={baseline:'First round',immediate:'After practice',retention:'Next day'};
const btn=(text,act='advance')=>'<button data-act="'+act+'">'+text+' &nbsp; →</button>';
const pieceNames={k:'king',q:'queen',r:'rook',b:'bishop',n:'knight',p:'pawn'};
const name=p=>(p===p.toUpperCase()?'white-':'black-')+pieceNames[p.toLowerCase()];
const piece=p=>'<svg viewBox="0 0 45 45"><use href="#'+name(p)+'"/></svg>';
let S={}, busy=false, selected=null, pointer=null, path=0, ply=1, deadline=0, marked='', lastBeat=0;
let pos={},coords={},board,attempt='',retry=false;
function clearDrag(){if(pointer){pointer.node.classList.remove('dragging');$('drag')?.remove();pointer=null}}
async function act(action,data={}){
 if(busy)return;
 busy=true;
 try{
  const res=await fetch(action?'/step':'/state',action?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,rev:S.rev,...data})}:{cache:'no-store'});
  const n=await res.json();
  if(!res.ok){$('error').textContent=n.error||'Try again.';selected=null;highlight();return}
  $('error').textContent='';retry=false;
  let same=S.rev===n.rev&&!!S.paths===!!n.paths&&S.stage===n.stage&&S.unlocked===n.unlocked;
  S=n;
  if(n.seconds!==null)deadline=performance.now()+n.seconds*1000;
  if(!same){selected=null;path=0;ply=1;attempt='';clearDrag();render()}
  clock();
 }catch(e){$('error').textContent='Reconnecting to your local practice session…';retry=true;console.warn(e)}
 finally{busy=false}
}
function page(label,title,body,after=''){
 app.innerHTML='<article><div class="kicker">'+label+'</div><h1>'+title+'</h1>'+body+after+'</article>';
}
function render(){
 const s=S.stage,p=S.phase,i=S.i;
 $('tag').textContent=(p==='retention'?'Session 02':'Session 01')+'   /   '+(p==='retention'?'Retention':'Practice');
 window.scrollTo(0,0);
 if(s==='welcome')return page('Two sessions · one question','Can I learn what<br>my ghost learns?', '<p class="lead">Find your best move. See what sticks tomorrow.</p><div class="steps"><div><strong>01 &nbsp; Play</strong>30 positions, up to 20 seconds apiece.</div><div><strong>02 &nbsp; Practice</strong>Four short lessons with two lines to explore on each board.</div><div><strong>03 &nbsp; Play again</strong>30 new positions now. Another 30 tomorrow.</div></div><p>Allow about 45–55 minutes tonight. Play without hints or an engine. Take breaks between boards. Scores stay hidden until the last round.</p>',btn('Try the untimed warm-up'));
 if(s==='ready'){
  let txt=i===0?(p==='baseline'?'The warm-up is done. The first timed board opens when you’re ready.':p==='immediate'?'All four lessons are saved. Take a short break before the next 30 boards.':'You’ll see 30 new positions. No review first.'):'Your last board is saved. Take a breath here if you need one.';
  return page(phases[p]+' &nbsp; / &nbsp; '+i+' of 30 saved','Board '+(i+1)+' of 30','<div class="progress"><div style="width:'+i/30*100+'%"></div></div><p>'+txt+'</p><p class="note">You have 20 seconds. Your first legal move is final. The clock runs even if you leave this tab.</p>',btn('Show board')+' &nbsp; <span class="note">or press <span class="key">Space</span></span>');
 }
 if(s==='class')return page('Lesson '+(Math.floor(i/4)+1)+' of 4 &nbsp; / &nbsp; Example '+(i%4+1)+' of 4',i===0?'Time to practice.':i%4===0?'A new idea.':'Try another board.', '<p>'+(i%4===0?'Take up to 20 seconds to try a move. Then click through both lines. Use the arrows to replay the sequence and look for what changed.':'A different position, the same idea. Try the move first, then compare the replies.')+'</p><p class="note">Each example lasts 75 seconds including your first try. Only visible time counts. The next example waits for you.</p>',btn('Show example'));
 if(s==='overnight'){
  if(!S.unlocked)return page('Session 01 &nbsp; / &nbsp; 60 of 60 saved','That’s it for tonight.','<p>Your moves and four lessons are saved on this Mac. Tomorrow, return here before reviewing any solutions. Allow 15–20 minutes for the final round.</p><p class="note">If you play chess in between, make a note of what you did. You can close this tab now.</p>','<button data-act="refresh" class="subtle">Check next session</button>');
  $('tag').textContent='Session 02   /   Retention';
  return page('Session 02 &nbsp; / &nbsp; About 15 minutes','What stuck overnight?', '<p>Before you review anything, play 30 new positions under the same clock.</p><label for="practiced">Did you play, study or review chess since the last session?</label><select id="practiced"><option value="">Choose one</option><option value="no">No</option><option value="yes">Yes</option></select><label for="notes">What did you do and for how long? (optional)</label><textarea id="notes" maxlength="500" rows="2"></textarea>',btn('Continue','return'));
 }
 if(s==='complete')return page('Both sessions finished','All 90 boards saved.','<p>Your moves are ready for the comparison with your ghost. No upload needed. You can close this tab.</p>');
 const warm=s==='warm',lesson=s==='lesson',side=S.fen.split(' ')[1]==='w'?'White':'Black';
 const label=warm?'Warm-up &nbsp; / &nbsp; Untimed':lesson?'Lesson '+(1+Math.floor(i/4))+' &nbsp; / &nbsp; Example '+(i%4+1)+' of 4':phases[p]+' &nbsp; / &nbsp; '+(i+1)+' of 30';
 const head='<div class="heading"><div class="pair"><div class="kicker">'+label+'</div><div class="clock" id="clock"></div></div>'+(warm?'':'<div id="meter"><div id="bar"></div></div>')+'<h2>'+(lesson?S.title:side+' to move')+'</h2>'+(lesson?'<div class="kicker">'+side+' to start</div>':'')+'</div>';
 let detail=warm?'<p class="lead">Move the pawn from e2 to e4.</p><p>Click a piece, then its destination. You can also drag it or type the two squares. Click the same piece again to deselect.</p><p class="note">In the timed rounds, you will play from the bottom of the board as either color. Legal moves save immediately.</p>':lesson?'<p class="rule">'+S.rule+'</p>'+(S.paths?'<div id="explore"></div>':'<p>'+S.question+'</p><p class="note">Try one move. The explanation opens after 20 seconds.</p><button data-act="reveal" class="subtle">Show both lines now</button>'):'<p class="lead">Find the strongest move.</p><p class="note">Click or drag a piece. A legal move saves automatically.</p>';
 app.innerHTML='<div class="game"><div class="board" id="board" role="group" aria-label="Chessboard"></div><aside>'+head+'<div>'+detail+'<p id="notation" class="note"></p></div></aside></div>';
 board=$('board');
 if(S.paths)explore();else draw(S.fen);
}
function explore(){
 const p=S.paths[path], n=p.line.length;
 $('explore').innerHTML='<div class="note">'+(S.choice?(S.choice===S.paths[0].line[0]?'You found this move.':'You tried '+S.choice.slice(0,2)+'–'+S.choice.slice(2)+'.'):'Compare both continuations.')+'</div><div class="tabs">'+['Main line','Tempting alternative'].map((t,k)=>'<button data-path="'+k+'" class="subtle '+(k===path?'active':'')+'">'+t+'</button>').join('')+'</div><div class="moves">'+['Start',...p.san].map((t,k)=>'<button data-ply="'+k+'" class="subtle '+(k===ply?'active':'')+'">'+t+'</button>').join('')+'</div><div class="pair"><button class="subtle" data-ply="'+(ply-1)+'" '+(!ply?'disabled':'')+'>← Back</button><span class="note">Step '+ply+' of '+n+'</span><button class="subtle" data-ply="'+(ply+1)+'" '+(ply===n?'disabled':'')+'>Next →</button></div><p class="text">'+p.detail+'</p>';
 draw(p.fens[ply],ply?p.line[ply-1]:'',path===0&&ply===1?S.arrows:[]);
}
function draw(fen,last='',arrows=[]){
 const a=fen.split(' ')[0].replace(/[1-8]/g,n=>'.'.repeat(+n)).split('/').join('');
 let white=S.fen.split(' ')[1]==='w',html='';coords={};pos={};
 for(let j=0;j<64;j++){
  let ix=white?j:63-j,file=ix%8,rank=8-Math.floor(ix/8),sq='abcdefgh'[file]+rank,p=a[ix];
  coords[sq]=[j%8+.5,Math.floor(j/8)+.5];pos[sq]=p;
  const cls=((file+rank)%2?' dark':'')+(last.includes(sq)?' mark':'');
  html+='<button aria-label="'+sq+(p!=='.'?' '+name(p):'')+'" class="sq'+cls+'" data-sq="'+sq+'">'+(p!=='.'?piece(p):'')+(j%8===0?'<i>'+rank+'</i>':'')+(j>55?'<em>'+sq[0]+'</em>':'')+'</button>';
 }
 if(arrows.length){
  html+='<svg class="overlay" viewBox="0 0 8 8"><defs><marker id="arrow" markerWidth="3" markerHeight="3" refX="2.6" refY="1.5" orient="auto"><path d="M0 0 L3 1.5 L0 3Z" fill="#b4461d"/></marker></defs>';
  for(let m of arrows){
   let [x,y]=coords[m.slice(0,2)],[u,v]=coords[m.slice(2)],l=Math.hypot(x-u,y-v);
   html+='<line x1="'+(x+.25*(u-x)/l)+'" y1="'+(y+.25*(v-y)/l)+'" x2="'+(u-.23*(u-x)/l)+'" y2="'+(v-.23*(v-y)/l)+'" stroke="#b4461d" stroke-width=".11" opacity=".88" marker-end="url(#arrow)"/>';
  }
  html+='</svg>';
 }
 board.innerHTML=html;
}
function highlight(){
 if(!$('board'))return;
 for(let node of board.querySelectorAll('.sq')){
  let sq=node.dataset.sq,legal=selected&&S.moves.some(m=>m.startsWith(selected+sq));
  node.classList.toggle('sel',sq===selected);node.classList.toggle('target',!!legal&&pos[sq]==='.');node.classList.toggle('cap',!!legal&&pos[sq]!=='.');
 }
 $('notation').textContent=selected?'Selected '+selected:attempt.toUpperCase();
}
function pick(sq){
 if(S.paths||busy||!S.moves)return;
 let opts=selected?S.moves.filter(m=>m.startsWith(selected+sq)):[];
 if(opts.length){let m=opts[0];if(opts.length>1){let p=prompt('Promote to Q, R, B or N','Q');if(!p)return;m=opts.find(x=>x.endsWith(p.toLowerCase()));if(!m)return}act('play',{move:m});return}
 selected=selected!==sq&&S.moves.some(m=>m.startsWith(sq))?sq:null;highlight();
}
document.addEventListener('pointerdown',e=>{
 const node=e.target.closest('.sq');if(!node||S.paths||busy||e.button!==0)return;
 pointer={node,sq:node.dataset.sq,x:e.clientX,y:e.clientY};e.preventDefault()
});
document.addEventListener('pointermove',e=>{
 if(!pointer||!S.moves.some(m=>m.startsWith(pointer.sq)))return;
 if(!pointer.drag&&Math.hypot(e.clientX-pointer.x,e.clientY-pointer.y)>5){
  pointer.drag=true;selected=pointer.sq;highlight();
  const ghost=pointer.node.querySelector('svg').cloneNode(true);ghost.id='drag';ghost.style.width=pointer.node.offsetWidth+'px';document.body.append(ghost);pointer.node.classList.add('dragging');
 }
 if(pointer.drag){$('drag').style.left=e.clientX+'px';$('drag').style.top=e.clientY+'px'}
});
document.addEventListener('pointercancel',clearDrag);
document.addEventListener('pointerup',e=>{
 if(!pointer)return;let to=document.elementFromPoint(e.clientX,e.clientY)?.closest('.sq')?.dataset.sq;
 if(to)pick(to);clearDrag()
});
app.onclick=e=>{
 const b=e.target.closest('button');if(!b)return;let d=b.dataset;
 if(d.sq&&e.detail===0)pick(d.sq);
 if(d.act==='return')return act('return',{practiced:$('practiced').value,notes:$('notes').value});
 if(d.act)return act(d.act==='refresh'?null:d.act);
 if(d.path!==undefined){path=+d.path;ply=1;explore()}
 if(d.ply!==undefined){ply=+d.ply;explore()}
};
document.addEventListener('keydown',e=>{
 if(e.metaKey||e.ctrlKey||e.altKey||e.repeat||['TEXTAREA','SELECT'].includes(e.target.tagName))return;
 if(e.key===' '&&S.stage==='ready'){e.preventDefault();act('advance');return}
 if(S.paths&&['ArrowLeft','ArrowRight'].includes(e.key)){ply=Math.max(0,Math.min(S.paths[path].line.length,ply+(e.key==='ArrowLeft'?-1:1)));explore();return}
 if(!S.moves||S.paths)return;
 if(e.key==='Escape'){attempt='';selected=null;highlight()}
 if(/^[a-h1-8]$/i.test(e.key)){
  attempt+=e.key.toLowerCase();$('notation').textContent=attempt;
  if(attempt.length===4){let m=attempt;attempt='';selected=m.slice(0,2);pick(m.slice(2))}
 }
});
function clock(){
 if(!$('clock')||S.seconds===null)return;
 let v=Math.max(0,(deadline-performance.now())/1000),danger=v<5&&S.stage==='trial';
 $('clock').textContent=Math.ceil(v)+'s';$('clock').classList.toggle('low',danger);
 $('bar').style.width=Math.min(100,v/(S.stage==='lesson'?75:20)*100)+'%';$('bar').classList.toggle('danger',danger);
 if(!busy&&S.stage==='trial'&&v<=0)act(null)
}
setInterval(()=>{if(!document.hidden)clock()},70);
setInterval(()=>{if(!busy&&!document.hidden){if(retry)act(null);else if(S.stage==='lesson')act('pulse')}},550);
document.addEventListener('visibilitychange',()=>{
 if(document.hidden&&['trial','lesson'].includes(S.stage)){
  navigator.sendBeacon('/step',new Blob([JSON.stringify({action:'hidden',rev:S.rev})],{type:'application/json'}))
 }else if(!document.hidden)act(null)
});
act(null)
