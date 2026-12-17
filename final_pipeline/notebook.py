"""Compose a single executable notebook with a CPU path and audited saved results."""
import argparse,sys,os,textwrap
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
def build():
    c=[]
    def md(s):c.append(nb.v4.new_markdown_cell(textwrap.dedent(s).strip()))
    def code(s):c.append(nb.v4.new_code_cell(textwrap.dedent(s).strip()))
    def stage(title,content,body):
        md('## '+title+'\n\n'+content)
        code(body)
    md("""
    # Beating My Ghost
    **James Olaitan · CS156 · Final Pipeline**

    I trained a model to make my moves, mistakes included. Could I teach it to catch the mistakes and still have it play like me? And if one of those lessons helps the model, would that be a good place for me to start?

    **Select Run All.** The first cell finds the files locally or downloads the checked bundle from the [project folder](https://github.com/JamesOlaitan/CS156-ML-Repo/tree/main/final_pipeline) and installs missing packages. Use a Python 3.12 kernel with internet access for a first run. The short path uses the CPU, two saved transformers, my residual networks and the recorded decisions. It includes an optional live tree search if a C++17 compiler is on the path. No account, remote engine, GPU or participant session is needed. The full training programs are in the corresponding folders.

    **Reading the results** · A and B cover search and the hidden layers. C checks what the ghost learned. D and E cover the tournament and lessons. F checks retention. M1 through M11 are the listening guide. The last cells reproduce my music rankings. The PDF explains the decisions and equations.""")
    from .runtime import setup
    code(setup() + textwrap.dedent('''
    from pathlib import Path
    import os, sys, json, csv, io, gzip, math, shutil
    import numpy as np
    import pandas as pd
    import torch, chess, chess.pgn, chess.svg
    from IPython.display import display, SVG, Image, Markdown
    sys.path[:0] = [str(ROOT.parent),str(ROOT/'music')]
    torch.set_num_threads(1)
    from final_pipeline.engine.network import load_model, encode, move_id
    from final_pipeline.engine.search import search, policies
    from final_pipeline import transformers as tr
    ER = ROOT/'engine/results'
    TR = ROOT/'transformers/results'
    M = ROOT/'music/study'
    AR = ROOT/'arena/results'
    def grab(path):
        return json.loads(path.read_text())
    def figure(path):
        display(Image(filename=str(path),width=820))
    print("CPU run with PyTorch",torch.__version__)
    '''))
    stage('A1 · Stop the game before I move','I replay the recorded moves, reconstructing both clocks. On my eleventh move, the target is on the answer side. I check my reconstructed board against the one used in the numerical walkthrough.', '''
    DATA = ROOT.parent/'pipeline_2/data'
    with gzip.open(DATA/'raw/selected_games.jsonl.gz','rt') as fh:
        game = next(r for r in map(json.loads,fh) if r['url'].split('/')[-1]=='187888491336')
    pgn = chess.pgn.read_game(io.StringIO(game['pgn']))
    board = pgn.board()
    clocks = {True:600.,False:600.}
    for node in pgn.mainline():
        if board.fullmove_number==11 and board.turn: break
        clocks[board.turn] = node.clock()
        board.push(node.move)
    trace = grab(ER/'trace/supervised.json')['recapture']
    assert board.fen()==trace['fen']
    print('Before move 11',clocks[True],clocks[False],'seconds')
    print('Answer',board.san(node.move),'| Time used',round(clocks[True]-node.clock(),1))
    display(SVG(chess.svg.board(board,size=315,arrows=[chess.svg.Arrow(chess.E2,chess.F3,color='#9a4828'),chess.svg.Arrow(chess.G2,chess.F3,color='#275b47')])))
    ''')
    stage('A2 · Count games before counting turns','The historical sample keeps up to twelve decisions per game. I used whole games for splitting, reserved illustration games and removed later positions I had seen earlier. Validation used for initial supervision retains an extra 55 repeated boards.', '''
    from final_pipeline.engine.network import EXCLUDED
    old = pd.read_csv(DATA/'processed/positions.csv.gz',dtype={'game_id':str},usecols=['game_id','format','split','row_id','fen','move_uci','expected_score_loss'])
    assert len(old)==40254 and old.groupby('game_id').split.nunique().max()==1
    eligible = old[~old.game_id.isin(EXCLUDED)]
    assert (eligible.split=='train').sum()==31782
    display(eligible.groupby(['split','format']).agg(games=('game_id','nunique'),decisions=('row_id','size')))
    print('After removing cross-split repetitions')
    counts = pd.read_csv(ROOT/'ghost/imitation.csv')
    display(counts[(counts.model=='original')&(counts.subset=='all')][['split','format','games','n']])
    ''')
    stage('A3 · A real forward pass','I take one trained network, choose the action slots allowed by the rules, then calculate the probabilities. Does this model consider only the two captures?', '''
    model = load_model('supervised')
    actions = list(board.legal_moves)
    ix = [move_id(board,m) for m in actions]
    with torch.inference_mode():
        planes = torch.from_numpy(encode(board)).unsqueeze(0)
        logits, value = model(planes)
        p = logits[0,ix].softmax(0).numpy()
    assert len(actions)==30 and np.isclose(p.sum(),1)
    print('Input',tuple(planes.shape),'| Outputs',logits.numel(),'| Legal',len(ix),'| Board value',round(value.item(),4))
    direct = pd.DataFrame({'move':[board.san(m) for m in actions],'logit':logits[0,ix].numpy(),'prior':p})
    display(direct.nlargest(5,'prior').round(5))
    figure(ROOT/'report/figures/patch.png')
    ''')
    stage('A4 · Look ahead','I run 400 batched simulations from this position. The printed table also contains two cumulative snapshots saved during the original run. Tiny numerical differences in the CPU implementation can change which branch the next simulation takes.', '''
    choices = ['e2f3','g2f3']
    tab = pd.DataFrame({str(n):{u:trace['snapshots'][str(n)]['edges'][u]['visits'] for u in choices} for n in [400,800]})
    result = None
    if shutil.which(os.getenv('CXX','c++')):
        try:
            result = search(model,[board],sims=400,depth=32,width=8)[0]
        except (OSError, subprocess.CalledProcessError) as error:
            print('The C++ search could not start on this machine.', error)
    if result is not None:
        assert sum(result.visits.values())==400 and len(result.visits)==len(ix)
        tab['CPU 400'] = [result.visits[u] for u in tab.index]
        print('Legal branches visited',sum(n>0 for n in result.visits.values()))
    else:
        print('Showing saved visits. A C++17 compiler enables a fresh search.')
    display(tab)
    figure(ROOT/'report/figures/visits.png')
    ''')
    stage('A5 · What changed in training?','One step in the self-play loop tries to match a distribution of visits and the eventual outcome. The gradient below combines the two policy terms for one move before batch averaging. Then I pick the supervised checkpoint using validation error.', '''
    d = grab(ER/'trace/update.json')
    grad = d['legal_p']-d['target'] + .1*(d['raw_p']-d['target'])
    assert np.isclose((d['value']-d['z'])**2,d['value_loss'])
    print(d['san'], 'visits reused',d['reused'],'| new',d['new'],'| gradient',round(grad,6))
    epochs = pd.read_json(ER/'supervised.jsonl',lines=True)
    best = epochs.loc[epochs.objective.idxmin()]
    print('Selected epoch',best.epoch,'| validation agreement',round(best.top1,4))
    figure(ER/'figures/supervision.png')
    ''')
    stage('A6 · Depth and simulations','The first experiment changes what the network can afford while training. In the second I hold the network fixed and change what it can do at decision time. I use the least expensive search within 0.01 expected points of the minimum.', '''
    figure(ER/'figures/training_forks.png')
    curves = []
    for name in ('supervised','A','B','anchored'):
        path = ER/'sweep'/(name+'_summary.csv')
        if not path.exists(): continue
        df = pd.read_csv(path)
        df = df[df.variant.str.endswith('_d32') & df.variant.str.startswith('learned_') | (df.variant=='direct')]
        for fmt,g in df.groupby('format'):
            choice = g[g.loss<=g.loss.min()+.01].sort_values('ms').iloc[0]
            curves.append([name,fmt,choice.variant,choice.loss,choice.ms,g.loss.min()])
    display(pd.DataFrame(curves,columns=['Checkpoint','Format','Pick','Loss','ms','Minimum']).round(4))
    figure(ER/'figures/search_stories.png')
    figure(ROOT/'report/figures/progress-study.png')
    figure(ROOT/'report/figures/budget-study.png')
    ''')
    stage('A7 · What if the exact answer is known?', 'I compare every recorded choice with the best result that a player can preserve with perfect continuation. These generated boards came from outside my games. Cell A7 uses the saved Syzygy outcomes, so I can check all 3,072 decisions without a local tablebase.', '''
    E = ROOT/'endgames'
    positions = {r['id']:r for r in grab(E/'positions.json')}
    choices = pd.read_csv(E/'choices.csv')
    assert len(positions)==256 and len(choices)==12*256
    for item in positions.values():
        position = chess.Board(item['fen'])
        assert {m.uci() for m in position.legal_moves}==set(item['move_wdl'])
        assert max(item['move_wdl'].values())==item['wdl']
    choices['kept']=[int(positions[r.id]['move_wdl'][r.move]==positions[r.id]['wdl']) for r in choices.itertuples()]
    assert (choices.kept==choices.retained).all()
    display(SVG(chess.svg.board(chess.Board(positions[1]['fen']),size=230)))
    print('All winning options on the first board', [positions[1]['san'][m] for m,y in positions[1]['move_wdl'].items() if y==2])
    display(choices.pivot_table(index=['player','budget'],columns='task',values='kept',aggfunc='sum',margins=False))
    display(pd.read_csv(E/'contrasts.csv').query("group=='all' and first=='B800'").round(4))
    ''')
    stage('B1 · Do the networks organize the boards in similar ways?','Linear centered kernel alignment compares two tables of similarities. Rows in both feature matrices must describe exactly the same boards. The calculation below uses 96 validation positions and the final block. The experiment in the paper uses the larger dedicated panels and additional controls.', '''
    boards = list(map(chess.Board,pd.read_csv(ER/'sweep/panel_96.csv').fen.iloc[:96]))
    x = torch.from_numpy(np.stack([encode(b) for b in boards]))
    def gram(net,x):
        with torch.inference_mode():
            h = net.stem(x)
            for block in net.blocks: h = block(h)
            h = h.flatten(1).double()
            h -= h.mean(0)
            K = h@h.T
            return K/K.norm()
    a,b = [gram(load_model(name),x) for name in ['A','B']]
    perm = np.random.default_rng(156).permutation(len(x))
    print('Same model',round((a*a).sum().item(),4),'| A and B',round((a*b).sum().item(),4),
          '| mismatched boards',round((a*b[perm][:,perm]).sum().item(),4))
    ''')
    stage('B2 · Does a layer make a concept easier to read?','A probe is a separate classifier trained on frozen layer outputs. Compare the labeled and shuffled columns. A high score alone cannot tell us whether the chess player actually used that idea.', '''
    I = ROOT/'interpretation/results'
    path = I/'personal_probes.csv'
    if path.exists():
        z = pd.read_csv(path)
        z = z[z['round']==z['round'].max()]
        display(z.pivot_table(index=['model','layer'],columns='concept',values='auc').round(3))
        display(z.groupby(['model','layer'])[['auc','shuffled']].mean().round(3))
    else:
        print('Independent seed check')
        display(pd.read_csv(I/'seeds_probes.csv').groupby(['model','layer'])[['auc','shuffled']].mean().round(3))
    ''')
    stage('C1 · Can it predict my mistakes?','I recompute top-one accuracy, top-three accuracy and log loss from individual forecasts. For a mistake the correct prediction is the move I really made, even if I should have played something else.', '''
    from final_pipeline.ghost.demo import demo
    demo()
    display(counts[(counts.split=='test') & (counts.subset=='mistake')].round(4))
    display(SVG(filename=str(ROOT/'ghost/learning.svg')))
    ''')
    stage('C2 · I’d played more games since Pipeline 2','I used the early portion of the new games to fit a copy, picked its epoch on the next portion, then compared it with the unchanged ghost on later games. The three review games used for music were excluded. Negative changes in log loss favor the recent update.', '''
    recent = pd.read_csv(ROOT/'fresh/paired.csv')
    compared = recent.query("model=='updated' and scope=='sampled' and period=='last_quarter'")
    assert compared.query("field=='top1'").games.sum()==26
    display(compared[['format','field','games','n','baseline','value','difference','low','high']].round(5))
    display(pd.read_csv(ROOT/'fresh/rolling_paired.csv').round(5).head(6))
    ''')
    stage('C3 · How expensive is a check?','I paired my checks with available quiet moves. The predicted difference in time is a comparison under the fitted model. Only the reply to my actual move is observed.', '''
    checked = pd.read_csv(ROOT/'clocks/results/pairs.csv')
    display(checked.groupby('kind').agg(boards=('row_id','size'),reply_seconds=('reply_diff','mean'),win_on_time=('flag_diff','mean'),score_difference=('score_diff','mean')).round(4))
    figure(ROOT/'clocks/results/checks.png')
    ''')
    stage('C4 · Did I forget a defender because I rushed?', 'I replayed each sampled training position with more than a minute left in Rapid. A piece counts as exposed when my move shifts its only defender and the opponent can legally capture it. The last column also requires a loss of 0.10 and that capture as the engine reply.', '''
    from final_pipeline.check_personality import measure
    screen = measure(filtered=True)
    display(pd.DataFrame(screen['rapid']).T)
    display(pd.DataFrame(screen['rapid_examples']))
    assert sum(v['costly_with_capture'] for v in screen['rapid'].values()) == 3
    print('Matching earlier one-minute positions on phase, my clock and opportunities to check')
    print(screen['clock_comparison'])
    ''')
    stage('D1 · Could I have used a transformer?','Each player gets the same position. The first transformer classifies a move, the second scores a source, destination and possible promotion. I save the unfiltered guess before choosing the highest-scoring legal alternative.', '''
    for name in ['encoder','decoder']:
        net = tr.load_model(name)
        guess = tr.decisions(net,[board])[0]
        assert board.parse_uci(guess['uci']) in board.legal_moves
        print(name,'| epoch',net.epoch,'| raw',guess['raw_uci'],'| legal',guess['uci'],'| repair',guess['repaired'])
    comparison = pd.read_csv(TR/'comparison.csv')
    display(comparison[comparison.split=='test'][['model','format','n','top1','raw_legal','repairs','mean_amortized_ms']].round(4))
    figure(TR/'learning.png')
    figure(TR/'decoder_board.png')
    ''')
    if (ROOT/'arena/results/qualify_bullet.json.gz').exists():
        stage('D1b · Can a legal move lose on the spot?', 'I replay both games from the same Bullet qualifier and test the knight capture on d3 after each of White’s legal choices. A move allowing no reply to the check permits mate in one.', '''
        from final_pipeline.arena.illustration import example
        boards, replies = example()
        display(SVG(chess.svg.board(boards[1],size=300)))
        print('Legal choices',len(replies),'Allow mate',sum(not v for v in replies.values()))
        print('After a3 Nxd3#',replies['a3'])
        print('After Nf3 Nxd3+',replies['Nf3'])
        ''')
    if (ROOT/'arena/results/matches.csv.gz').exists():
        stage('D2 · Simulated play before and after teaching','I keep the two colors of a given opening together. Wins are divided by every completed game, draws included. A drawn game earns half a point for the separate score comparison.', '''
        games = pd.read_csv(AR/'matches.csv.gz')
        assert (games.groupby(['stage','format','player','opponent','opening']).size()==2).all()
        print('Distinct games by stage and format')
        display(games[games.color=='white'].groupby(['stage','format']).size().unstack())
        display(pd.read_csv(AR/'qualifiers.csv')[['format','player','games','score','ms']].round(4))
        display(pd.read_csv(AR/'sufficiency.csv').round(4))
        display(pd.read_csv(AR/'phase.csv').round(3))
        display(pd.read_csv(AR/'league.csv')[['format','player','wins','draws','losses','score','ms']].round(4))
        for table in [pd.read_csv(AR/'pairs.csv').query("stage == 'deep'"),pd.read_csv(AR/'drift.csv')]:
            display(table[['format','player','opponent','wins','draws','losses','score','score_lo','score_hi']].round(3))
        ghost_games = games[games.player.str.startswith('g-')]
        assert (ghost_games.groupby(['format','player','opponent']).size()==52).all()
        rate = ghost_games.groupby(['format','player','opponent']).win.mean()
        changes = pd.read_csv(AR/'changes.csv').query("metric=='win' and champion")
        for r in changes.itertuples():
            assert np.isclose(rate[r.format,'g-'+r.student,r.opponent]-rate[r.format,'g-original',r.opponent],r.delta)
        display(changes[['format','opponent','student','n','before','after','delta','lo','hi']].round(3))
        ''')
        stage('D3 · A better player or a better teacher?', 'I can compare two students directly because they faced the same opponent, from the same board, with the same color. I resample whole openings, keeping both colors together. Better counts games in which only the first student won. Worse counts games in which only the other one won.', '''
        from final_pipeline.arena.student_pairs import compare
        differences = compare(games)
        pd.testing.assert_frame_equal(differences, pd.read_csv(AR/'student_pairs.csv'))
        chosen = grab(AR/'champions.json')
        shown = differences[(differences.metric=='win') & (differences.reference!='original')]
        display(shown[[r.opponent in chosen[r.format].values() for r in shown.itertuples()]].round(3))
        ''')
        stage('D4 · Where did the games split?', 'I step through each combined rematch, comparing it with the original ghost in the same color until the first different decision. I recorded each network’s first choice at both sets of clock readings on the CPU. Stable means both players repeated their respective moves at both times. These checks use the selected opponents only.', '''
        from final_pipeline.arena.divergence import compare as first_difference
        turns = pd.concat([first_difference(f) for f in ('bullet','rapid')],ignore_index=True)
        pd.testing.assert_frame_equal(turns,pd.read_csv(AR/'divergences.csv'))
        display(turns.groupby(['format','opponent','first']).size().unstack(fill_value=0))
        fixed = pd.read_csv(AR/'fixed_clocks.csv')
        assert len(fixed) == (turns['first']=='ghost').sum()
        assert np.allclose(fixed.change,fixed.sf_combined-fixed.sf_original)
        same = (fixed.original_old==fixed.original) & (fixed.original_new==fixed.original)
        same &= (fixed.combined_old==fixed.combined) & (fixed.combined_new==fixed.combined)
        assert (same==fixed.stable).all()
        display(fixed.groupby(['format','opponent']).agg(choices=('stable','size'), stable=('stable','sum'), mean_change=('change','mean')).round(4))
        longer = pd.read_csv(AR/'long_check.csv')
        pd.testing.assert_frame_equal(longer[fixed.columns],fixed[fixed.stable].reset_index(drop=True))
        assert np.allclose(longer.long_change,longer.long_combined-longer.long_original)
        print('Mean change in expected points for the stable choices at 25,000 and 250,000 nodes')
        display(longer.groupby('format')[['change','long_change']].mean().round(4))
        top = longer.assign(extreme=abs(longer.long_change)).sort_values(
            ['extreme','turn','opening','color','opponent'],ascending=[False,True,True,True,True]).groupby('format').head(1)
        print('Largest absolute swings at the larger budget. The last two columns give the actual game points.')
        display(top[['format','opening','opponent','color','turn','original_san','combined_san','long_original','long_combined','before','after']])
        for example in top.itertuples():
            board = chess.Board(example.fen)
            display(SVG(chess.svg.board(board,arrows=[chess.svg.Arrow.from_pgn('B'+example.original[:4]),chess.svg.Arrow.from_pgn('G'+example.combined[:4])],size=300)))
            print(example.variation_original, 'or', example.variation_combined)
        ''')
    if (ROOT/'ghost/practical.json').exists() and (ROOT/'ghost/combined_step.json').exists():
        md('## E · Can my ghost learn from them?')
        from .ghost.notebook_cells import cells
        for intro,body in cells():md(intro);code(body)
        stage('E7 · Would the answer change with a deeper referee?', 'I regraded disagreements with 250,000 nodes per search. If two policies chose the same move, their difference in loss was zero at either depth. All 256 puzzles still count. These are exploratory checks on the same test games.', '''
        check = pd.read_csv(GD/'deeper.csv')
        saved = pd.read_csv(GD/'deeper_moves.csv',dtype={'id':str}).set_index(['id','move']).loss
        tests = pd.read_csv(GD/'transfer_rows.csv.gz',dtype={'id':str})
        tests = tests[(tests.split=='test') & tests.theme.isin(['fork','defender','clearance','kingside'])]
        for fmt, group in tests.groupby('format'):
            data = group.pivot(index='id',columns='model',values='move')
            d = [0. if old==new else saved.loc[i,old]-saved.loc[i,new]
                 for i,old,new in data[['original','combined']].itertuples()]
            row = check[(check['format']==fmt)&(check.model=='combined')&(check.reference=='original')].iloc[0]
            assert len(d)==256 and np.isclose(np.mean(d),row.gain_250k)
        display(check[check.theme=='all_taught'].round(4))
        display(pd.read_csv(GD/'recapture.csv').round(5))
        ''')
    stage('F · Did the same lessons help me?','The private practice app uses fresh matched positions and an overnight interval. I audit the assignment here. Participant moves stay private. Only a completed study can produce aggregate estimates.', '''
    assessment = pd.DataFrame(grab(ROOT/'practice/transfer.json')).query("split=='human'")
    assert len(assessment)==assessment.source_game.nunique()==90
    assert (assessment.groupby('triplet').phase.nunique()==3).all()
    display(pd.crosstab(assessment.theme,assessment.phase))
    print('Maximum within-triplet rating spread',assessment.groupby('triplet').rating.agg(lambda x:x.max()-x.min()).max())
    result = ROOT/'practice/results'
    if (result/'study.json').exists():
        from scipy.stats import spearmanr
        study = grab(result/'study.json')
        phases = pd.read_csv(result/'phase.csv')
        all_rounds = phases[phases.theme.isin(['all_trials','all_taught'])].copy()
        # A timeout costs a full point. Submitted moves are graded from zero to one.
        all_rounds['answered_cost'] = (all_rounds.n-all_rounds.timeouts)*all_rounds.answered_mean_loss
        assert np.allclose(all_rounds.answered_cost+all_rounds.timeouts,all_rounds.n*all_rounds.mean_loss)
        assert all_rounds.loc[all_rounds.theme=='all_trials','n'].sum()==study['assessments']==90
        print('I returned after',round(study['retention_hours'],1),'hours. The taught rows exclude pins.')
        display(all_rounds[['phase','theme','n','solved','timeouts','answered_cost','answered_mean_loss','mean_loss']].round(4))
        tab = pd.read_csv(result/'paired.csv')
        assert np.allclose(tab.baseline_loss-tab.retention_loss, tab.human_gain)
        assert np.allclose(tab.human_gain-tab.ghost_gain,tab.human_minus_ghost)
        display(tab[['theme','baseline_loss','immediate_loss','retention_loss','human_gain','ghost_gain','human_rank','ghost_rank']].round(6))
        display(SVG(filename=str(result/'comparison.svg')))
        taught = tab[tab.human_rank.notna()]
        assert len(taught)==4
        # Preserve ties for the two mathematically equal gains of one sixth.
        rho = spearmanr(taught.human_gain.round(12),taught.ghost_gain.round(12)).statistic
        assert np.isclose(rho,study['spearman'])
        print('Rank correlation',round(rho,3),'and 95% interval',study['spearman_bootstrap_interval'])
        print('Dropping whole sets with a timeout',study['sensitivity']['without_timeouts'])
        if (result/'deeper.csv').is_file():
            deep = pd.read_csv(result/'deeper.csv').set_index('theme')
            print('Exploratory check with 250,000 nodes per decision, up from 25,000.')
            for col in ['human_gain','ghost_gain','human_rank','ghost_rank']:
                assert np.allclose(deep[col+'_25k'],tab.set_index('theme').loc[deep.index,col],equal_nan=True)
            choices = pd.read_csv(ROOT/'ghost/transfer_rows.csv.gz',dtype={'id':str})
            choices = choices.query("split=='human' and format=='rapid' and model in ['original','combined']")
            by_move = choices.pivot(index=['theme','id'],columns='model',values='move')
            changed = by_move.original.ne(by_move.combined).groupby(level='theme').sum()
            assert (deep.loc[changed.index,'different_moves']==changed).all()
            display(deep.round(6))
    else:
        print("No completed retention results in this edition.")
    ''')
    sys.path.insert(0,str(ROOT/'music'))
    try:
        from build_listening_notebook import build as build_music
        music = build_music()
    finally:
        sys.path.pop(0)
    for cell in music.cells:
        cell.source = cell.source.replace(
            'The audio is saved here. To regenerate it, extract the whole ZIP, open this notebook\nbeside listening.py and run M1 through M11 in order.',
            'Run the setup cell and then M1 through M11 in order to hear the audio.').replace(
            'Path("detector/149621891317_labels.json")','(ROOT/"music/detector/149621891317_labels.json")')
        if cell.cell_type=='code':
            cell.outputs=[];cell.execution_count=None
        c.append(cell)
    stage('M12 · Do the chart features predict streams?','I refit all five folds here. Songs with a shared artist stay together. The second score averages the similarity of a recording to the most streamed quarter of the training data.', '''
    from final_pipeline.music.study.benchmark import fit
    from sklearn.model_selection import GroupKFold
    from scipy.stats import spearmanr
    chart = pd.read_csv(M/'chart_inputs.csv')
    predictions = np.zeros((len(chart),3))
    for train,test in GroupKFold(n_splits=5).split(chart,groups=chart.group):
        ref, unseen = chart.iloc[train],chart.iloc[test]
        assert set(ref.group).isdisjoint(unseen.group)
        predictions[test,:2] = np.column_stack(fit(ref,unseen))
        predictions[test,2] = np.log1p(ref.streams).median()
    y = np.log1p(chart.streams.to_numpy())
    print('Out-of-fold rank correlations', [round(float(spearmanr(y,s).statistic),4) for s in predictions.T[:2]])
    print('Absolute log errors for regression and median',np.abs(y[:,None]-predictions[:,[0,2]]).mean(0).round(4))
    display(pd.read_csv(M/'cadences.csv').sum().to_frame('Total'))
    ''')
    stage('M13 · How does this hold up across genres?','I recompute the full-piece predictions for the original 60 games. Positive associations mean better chess tended to get a higher score. The 12 extra games enter only the separate listening study.', '''
    songs = pd.read_csv(M/'full_ranking.csv')
    assert len(songs)==180 and songs.game_id.nunique()==60
    auto,sim = fit(chart,songs.assign(bpm=songs.full_bpm))
    assert np.allclose(auto,songs.whole_prediction)
    summary = pd.read_csv(M/'associations.csv')
    for r in summary.itertuples():
        sample = songs[(songs['format']==r.format)&(songs.genre==r.genre)]
        assert np.isclose(spearmanr(-sample.own_mean_loss,sample.whole_prediction).statistic,r.chess_rho)
    display(summary[['format','genre','games','chess_rho','lo','hi','change_from_piano','change_lo','change_hi']].round(3))
    display(songs[songs['rank']<=1][['genre','format','game_id','own_category','own_mean_loss','full_bpm']].round(3))
    figure(ROOT/'report/figures/benchmark.png')
    ''')
    stage('M13b · Would one line of code change my conclusion?','I score each game with the other mode as a sensitivity check. The recordings and the original ballot never change. These extra forests use only the chart data. Release year makes sense there, but it has no useful role in ranking music I generated all at once.', """
    from final_pipeline.music.study.limitations import compare, mode
    sensitivity = mode()
    display(sensitivity.pivot(index=['format','genre'],columns='rule',values='rho').round(3))
    more = compare()
    assert np.allclose(more.rho,pd.read_csv(M/'extensions.csv').rho)
    display(more.round(3))
    """)
    stage('M14 · Which would I play again?','The ballot was fixed before I listened. One experiment compares songs, and the other changes only the accent tracks and loudness normalization. I keep the actual votes private.', '''
    plan = grab(M/'plan.json')
    import hashlib
    assert hashlib.sha256((M/'frozen.csv').read_bytes()).hexdigest()==plan['frozen']
    print('Pair comparisons',len([x for x in plan['trials'] if 'left' in x]))
    print('Single excerpt ratings',len([x for x in plan['trials'] if 'code' in x]))
    if (M/'listener.json').exists():
        votes = grab(M/'listener.json')
        print(votes)
        pairs = pd.read_csv(M/'pair_choices.csv')
        assert votes['decisive']+votes['ties']+votes['skips']==48
        assert pairs.decisive.sum()==votes['decisive']
        for metric in ['prediction','similarity','better_chess']:
            if votes['decisive']:
                assert pairs[metric].sum()==votes[metric]['hits']
        print('Hits by genre. Better chess is a follow-up comparison using my lower average loss.')
        display(pairs)
        print('The music scores picked opposite clips in',pairs.opposite.sum(),'pairs. I chose the similarity favorite in',pairs.similarity_wins.sum(),'of those.')
        effects = pd.read_csv(M/'effects.csv')
        assert (effects.both-effects.great-effects.error+effects.neither==effects.interaction).all()
        display(effects.groupby('genre')[['neither','great','error','both','interaction']].mean())
        for name in ['preference_ranks','preference_own_category','preference_all_category','effects']:
            display(pd.read_csv(M/(name+'.csv')).round(3))
    else:
        print('The blind study has no scored results in this edition.')
    ''')
    for j,cell in enumerate(c):cell['id']=f'ghost-{j:03}'
    return nb.v4.new_notebook(cells=c,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
def execute(notebook,cwd):
    client=NotebookClient(notebook,kernel_name='python3',timeout=240,resources={'metadata':{'path':str(cwd)}})
    client.execute()
    import base64, io, re, wave
    players=[o['data']['text/html'] for c in notebook.cells for o in c.get('outputs',[])
             if '<audio ' in o.get('data',{}).get('text/html','')]
    audios=len(players)
    assert audios==22,audios
    for player in players:
        payload=re.search('data:audio/wav;base64,([A-Za-z0-9+/=]+)',player).group(1)
        with wave.open(io.BytesIO(base64.b64decode(payload,validate=True))) as wav:
            data=wav.readframes(wav.getnframes())
            assert len(data)==wav.getnframes()*wav.getnchannels()*wav.getsampwidth() and any(data)
    print('Verified',sum(c.cell_type=='code' for c in notebook.cells),'code cells and',audios,'audio players.')
    nb.validate(notebook)
    return notebook
def github_preview(book):
    # The notebook still generates all 22 players. Skip the embedded WAVs in Git.
    import copy
    small=copy.deepcopy(book)
    for cell in small.cells:
        if cell.cell_type=='code':
            out=cell.outputs
            cell.outputs=[o for o in out if '<audio ' not in o.get('data',{}).get('text/html','')]
            if len(cell.outputs)!=len(out):
                cell.outputs.append(nb.v4.new_output('stream',name='stdout',
                    text='Run this cell after setup to hear the audio.\n'))
    nb.validate(small)
    return small

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--cwd',type=Path,default=ROOT.parent)
    args=ap.parse_args()
    out=ROOT/'Beating_My_Ghost.ipynb'
    book=build()
    if args.execute:
        execute(book,args.cwd.resolve())
        rich=ROOT.parent/'output'/out.name
        rich.parent.mkdir(exist_ok=True)
        nb.write(book,rich)
        book=github_preview(book)
    nb.write(book,out)
    print(out.name)
