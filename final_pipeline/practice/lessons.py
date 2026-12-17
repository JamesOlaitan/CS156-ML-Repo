"""Write the 16 examples and independently check the two branches of each."""
from pathlib import Path
import chess, chess.engine, json
HERE=Path(__file__).resolve().parent
SECTIONS={
 'fork':('Give one piece two jobs','Pick two targets. Find a square that hits both, then check whether the opponent can save both with one reply.'),
 'defender':('Who takes back?','Before a trade, trace the piece that can recapture. Can you remove it first? Run the same check on the piece you plan to move.'),
 'clearance':('See through your own piece','Trace a line from your bishop, rook or queen through your own blocker. Can the blocker leave with a threat that buys you a second move?'),
 'kingside':('Bring a second attacker','Before you go after a pawn by the king, name the piece that will join in. If the king steps away, what have you actually won?')}
# Each arrow shows an attack or supporting line immediately after the first move.
CARDS=[
(7,'Which piece can you attack while checking the king?',
 'Qc5+ Qf2 Qxe5','The queen looks down the diagonal to g1 and across to the bishop on e5. White has to address the check. Blocking on f2 leaves the bishop behind.',
 'Bd6 Bxf6 Bc5+ Kh1 Qxf6','Starting with the bishop gives White time to take your knight. Count what you gave up to win the piece.','c5g1 c5e5'),
(4,'Two enemy rooks are on your second rank. Can you buy a move against their queen?',
 'Nf3 Qf4 Nxd2 Rxd2','The knight hits h4 and d2. Even though the other rook can take back, you have traded a knight for a rook. Test the forcing reply Qxf2+ too. Your rook on f1 can take it.',
 'Ra1 Rxa1 Qxd2 Qe4','Chasing the rooks with a rook gives one away first. Your queen recovers a rook, but the invading rook on a1 survives.','f3h4 f3d2'),
(5,'Can you make White deal with the king while you reach a knight?',
 'Qc1+ Qe1 Qxf4','Follow the diagonal from c1 through d2 and e3. The queen checks along the back rank and reaches the knight on f4. Blocking on e1 only deals with the check.',
 'Bxc5 Qxc2','The pawn looks free. Before taking it, notice that your queen on c2 is staring straight at White’s queen on e2. White takes yours.','c1g1 c1f4'),
(10,'The king is far away. Which two other pieces are worth attacking?',
 'Bd4 Qg3 Bxb6','A fork works without a check. From d4 the bishop attacks the queen on f2 and the rook on b6. Your knight also supports the bishop on d4.',
 'Ne5 d4 Ng4 Qf4','Moving the knight first lets the pawn occupy d4. Put the position back and try to draw the two bishop diagonals again.','d4f2 d4b6'),
(26,'White can take on c5 or c6. Does the order matter?',
 'Qxc6 bxc6 Bxc5','The queen on c6 guards c5. Trade queens first. The pawn that replaces the queen on c6 attacks b5 and d5. Neither square is c5.',
 'Bxc5 Qxc5','Black’s queen gets to recapture. Rewind one move. Which defender would you want gone before taking the bishop?','e3c5'),
(31,'Is the check on d4 urgent, or can you make it stronger?',
 'Qxd2 Nxd2 Bxd4+','White’s queen guards the bishop on d4. After the queen trade a knight takes its place. A knight on d2 cannot move straight up the file to d4.',
 'Bxd4+ Qxd4','Checking first invites the queen to recapture. Try the trade again with the queen missing and count the surviving bishops.','g7d4'),
(22,'What lets Black trade bishops on g4? Can you change that first?',
 'Bxf6 Bxf6 Bxg4 Bxa1 Rxa1','The knight protects g4. Taking the knight frees the bishop on e2 to take on g4. Look down the long diagonal too. Black can take a rook, but White recaptures. Count the entire exchange.',
 'Bxg4 Nxg4','The knight is still there and recaptures. When a capture seems to trade equally, see if you can remove the defender with another trade.','e2g4'),
(18,'Which piece keeps the rook on a8 safe?',
 'Rxd7 Qxd7 Qxa8+','Black’s queen covers a8 from d8. Your rook takes on d7. When the queen takes back, it steps off the back rank. Your queen takes the rook with check.',
 'Rhd1 Qc8','Doubling rooks looks powerful, but the queen can move to c8 and keep protecting a8. Test forcing moves before adding another attacker.','b7a8 d8d7'),
(34,'Where would your queen be looking if your knight disappeared?',
 'Nf6+ gxf6 Qxb7','The knight on d5 blocks your own queen. It leaves with check. Even if the pawn takes it, the line from e4 to b7 is now open. Trade the knight for the queen.',
 'bxa3 Rab8','The pawn on a3 is close to your king. Taking it gives the rook time to protect the queen on b7. Look along the diagonal again.','e4b7'),
(37,'Can you open a diagonal without giving check?',
 'd3 Qf3 Bxb2','Your pawn attacks the queen on e2 as it leaves d4. That opens the diagonal from f6 all the way to b2. Moving the queen lets you take the bishop.',
 'g6 d3','This quiet move gives White the chance to occupy d3. Now your pawn cannot step forward and the bishop is still blocked.','f6b2 d3e2'),
(42,'Your bishop is in the way. Where can you send it with tempo?',
 'Bh7+ Kxh7 Qxb2','The bishop checks from h7. The king takes it, but removing the bishop from c2 gives your queen a clear path to the rook on b2. Trade a bishop for a rook.',
 'Ne1 Rxe1 Qxe1 Rxc2','Blocking the rook with the knight leaves your bishop in the firing line. The other rook is still on b2.','e2b2 h7g8'),
(45,'Which piece is hidden behind your knight on d4?',
 'Nf3+ gxf3 Qxb2','Trace f6, e5, d4, c3, b2. Your knight checks and vacates d4 at the same time. White can take your knight, but you can take the queen.',
 'Rxc5 Kh1 Rc7','Taking the pawn does not move your knight out of the way. White can step off the square where a knight on f3 would give check.','f6b2 f3g1'),
(52,'If the king moves to g8, who can keep the attack going?',
 'Rxh7+ Kg8 Bc4+ Rf7 Bxf7+','Your pawn on g6 protects h7. The king cannot take the rook. Once it moves, your bishop joins from f1 along the c4–g8 diagonal. Now even the blocking rook comes off.',
 'Nf3 Kg7','Developing the knight lets the king leave h8 before you open the file. Check what made the rook safe to send in.','g6h7 h7h8'),
(55,'Both the knight and the bishop can take on h2. Which one leaves the next attacker a path?',
 'Bxh2+ Kh1 Qh4','The bishop takes with check and the knight still guards h2. The queen slides along d8–h4. Now three pieces are involved. Try to find a safe square for White’s king.',
 'Nxh2 Rfe1 Qh4 Ne3','The knight capture is not check. The rook has time to move and the knight can come back to defend. Count the extra move you gave White.','g4h2 h2g1'),
(49,'Two of your pieces can take on e3. Which one do you need for the next check?',
 'Nxe3 fxe3 Bxe3+ Kh1 Bxc1 Rxc1','The pawn leaves f2 to take the knight. Your bishop comes through e3 with check along that newly open diagonal. On the other diagonal it reaches the rook on c1.',
 'Bxe3 Rxc2','The bishop takes without check because the f2 pawn is still there. White takes your knight. Look at the two diagonals from e3 again.','c5e3 e3f1'),
(62,'Can a check near the king win you something elsewhere?',
 'Nxf6+ Qxf6 Qxg4','Checking on f6 pulls the queen away from the bishop on g4 in this line. Your queen can now take that bishop. Before hunting mate, look for what the reply leaves loose.',
 'h4 Bxf3 hxg5 Bxe2','Attacking the queen lets the bishop take your own queen. After you take theirs, the bishop takes again. Finish calculating both sides’ captures.','f6g8 f3g4')]
def compile_cards():
    rows=json.loads((HERE/'examples.json').read_text())
    sf=chess.engine.SimpleEngine.popen_uci(str(HERE.parents[1]/'pipeline_2/.cache/stockfish/stockfish-macos-universal'))
    sf.configure({'Threads':1,'Hash':32,'UCI_ShowWDL':True})
    out={t:[] for t in SECTIONS}
    try:
        for i,ask,main,why,alt,warning,arrows in CARDS:
            row=rows[i]
            def branch(string,detail):
                b=chess.Board(row['fen']); line=[]; fens=[b.fen()]
                for san in string.split():
                    m=b.parse_san(san)
                    assert b.san(m)==san,(i,san,b.san(m))
                    line.append(m.uci());b.push(m);fens.append(b.fen())
                base=chess.Board(row['fen'])
                result=sf.analyse(base,chess.engine.Limit(nodes=250000),root_moves=[chess.Move.from_uci(line[0])],game=object())
                return dict(san=string.split(),line=line,fens=fens,detail=detail,expected=result['wdl'].pov(base.turn).expectation())
            good=branch(main,why);other=branch(alt,warning)
            assert good['line'][0]==row['solution'] and good['expected']-other['expected']>.25,i
            t=row['theme']
            out[t].append(dict(id=row['id'],title=SECTIONS[t][0],rule=SECTIONS[t][1],fen=row['fen'],question=ask,arrows=arrows.split(),paths=[good,other]))
    finally:sf.quit()
    (HERE/'cards.json').write_text(json.dumps(out,indent=1,ensure_ascii=False)+'\n')
if __name__=='__main__':compile_cards()
