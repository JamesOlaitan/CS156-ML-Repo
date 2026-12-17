"""Small, executable report checks. All training and UCI work stays in the study scripts."""
from textwrap import dedent


def cells():
    """Return narrative and Python pairs ready for the main project notebook."""
    sections = []

    def add(markdown, code):
        sections.append((dedent(markdown).strip(),dedent(code).strip()))

    add("""
    ### What does a chess lesson change?

    The personal player gets two kinds of examples in the same update. For a tactical board it tries to match a teacher’s probabilities over legal moves. For a separate replay board it tries to predict my recorded move. Here I reconstruct step one of the combined Rapid student, using its first example of each kind. The derivative of cross-entropy with respect to a move score is the student probability minus the target, divided here by 64 because both groups of 32 have equal weight. All 64 examples update shared parameters.
    ""","""
    GD = ROOT / "ghost"
    step = json.loads((GD / "combined_step.json").read_text())
    scale = 1 / (step["batch_teacher"] + step["batch_replay"])
    assert step["personal_weight"] == 1 and scale == step["gradient_scale"]
    examples = []
    for source in ["lesson", "replay"]:
        case = step[source]
        legal = pd.DataFrame(case["moves"])
        np.testing.assert_allclose(legal[["target", "before", "after"]].sum(), 1., atol=1e-6)
        derivative = (legal.before - legal.target) * scale
        np.testing.assert_allclose(derivative, legal.batch_gradient, atol=1e-7)
        np.testing.assert_allclose(-(legal.target * np.log(legal.before)).sum(), case["cross_entropy"], atol=1e-5)
        slots = [legal.target.idxmax(), legal.before.idxmax()]
        if source == "lesson":
            slots.append(legal.index[legal.uci.eq(case["solution"])][0])
        examples.append(legal.loc[list(dict.fromkeys(slots))].assign(source=source))
    lesson = step["lesson"]
    print("Training puzzle", lesson["id"], "·", lesson["theme"], "· teacher", lesson["teacher"])
    display(pd.concat(examples)[["source","san","target","before","batch_gradient","after"]].round(6).reset_index(drop=True))
    print("Mean loss on the same batch", round(step["batch_before"]["total"], 5), "→", round(step["batch_after"]["total"], 5))
    """)

    add("""
    ### Which teacher helps on each topic?

    A and B teach separate copies of the original ghost. Each copy sees 256 boards four times, with identical replay examples and optimizer settings. On 64 different validation games per topic, I select the teacher whose student loses fewer expected points. A positive gain means that the student beats the original on this measure. I compare the chosen student with equal practice on general puzzles from that same teacher. I require both gains to be positive before recommending a topic. The last column counts how often the chosen student changed the original move. One changed move can account for the entire apparent gain.
    ""","""
    chosen = pd.read_csv(GD / "teacher_selection.csv")
    lessons = ["fork", "defender", "clearance", "kingside"]
    validation = pd.read_csv(GD / "validation_isolated.csv.gz", dtype={"id":str})
    comparison = []
    for row in chosen.itertuples():
        part = validation[(validation["format"] == row.format) & (validation.theme == row.theme)]
        v = part.pivot(index="id", columns="model", values="loss")
        assert len(v) == 64
        gain = {m: (v.original - v[m+"_"+row.theme]).mean() for m in ["A","B"]}
        margin = (v["general_"+row.teacher] - v[row.teacher+"_"+row.theme]).mean()
        assert np.isclose(gain[row.teacher], max(gain.values())) and np.isclose(margin, row.over_general)
        moves = part.pivot(index="id", columns="model", values="move")
        changed = (moves.original != moves[row.teacher+"_"+row.theme]).sum()
        comparison.append([row.format,row.theme,gain["A"],gain["B"],row.teacher,margin,changed])
    display(pd.DataFrame(comparison, columns=["Format","Lesson","Gain from A","Gain from B","Chosen","Over general","Changed / 64"]).round(4))
    """)

    add("""
    ### Do those lessons transfer to unseen games?

    I start new students for the four-topic comparison. Each gets 1,024 distinct positions and 128 updates. The combined copy uses the frozen validation choices. The transformer copy learns from the qualifying transformer for that format. The general control gets the same number of recommendations per teacher as the combined copy.

    For each move, Stockfish 19 independently searches the position and checks the proposed move with 25,000 nodes per search. Loss is the drop in expected points, floored at zero. The table compares how well teachers play with how much their students improve. The intervals resample the same held-out games together.
    ""","""
    transfer = pd.read_csv(GD / "transfer_rows.csv.gz", dtype={"id":str,"source_game":str})
    holdout = transfer[transfer.split.eq("test")].copy()
    base = holdout[holdout.model.eq("original")]
    assert set(base.id).isdisjoint(validation.id)
    assert set(base.source_game).isdisjoint(validation.source_game)
    np.testing.assert_allclose(holdout.loss, (holdout.reference - holdout.forced).clip(lower=0))
    summary = []
    for fmt, block in holdout[holdout.theme.isin(lessons)].groupby("format"):
        loss = block.pivot(index="source_game", columns="model", values="loss")
        assert len(loss) == 4 * 64 and not loss.isna().any().any()
        draws = np.random.default_rng(156).integers(len(loss), size=(4000,len(loss)))
        for name in ["A","B","transformer","combined","general"]:
            improvement = (loss.original - loss[name]).to_numpy()
            low,high = np.quantile(improvement[draws].mean(axis=1), [.025,.975])
            teacher = loss["teacher_"+name].mean() if "teacher_"+name in loss else np.nan
            summary.append([fmt,name,teacher,loss.original.mean(),loss[name].mean(),improvement.mean(),low,high])
    print("256 games per format · A and B each search 400 simulations · dashes mark mixed supervision")
    display(pd.DataFrame(summary, columns=["Format","Student","Teacher loss","Original loss","Student loss","Gain","Low","High"]).round(4).fillna("—"))
    from IPython.display import SVG
    display(SVG(filename=str(GD / "gains.svg")))
    """)

    add("""
    ### Did the choice of examples matter?

    A smaller comparison holds topic, side, rating band and example count fixed. A probe selects examples using the teacher’s hidden features. The rule selector uses the geometry of the teacher’s move. The random selector samples within the same groups. The auxiliary student sees the identical probe-selected examples plus a concept prediction target. Each run uses 512 boards. Positive differences favor the first method. The pin column tests the main combined student on a topic it never studied.

    The first table uses the original seed. As an exploratory check I varied the probe folds, matching, lesson order and personal replay over four more seeds. The same 256 test games recur, so I average the five differences on each game before resampling games. This separates consistency across training runs from uncertainty about other boards.
    ""","""
    select_rows = pd.read_csv(GD / "selector_rows.csv.gz", dtype={"id":str})
    checks = []
    for fmt, block in select_rows[select_rows.theme.isin(lessons)].groupby("format"):
        s = block.pivot(index="id", columns="model", values="loss")
        pin = holdout[(holdout["format"]==fmt) & holdout.theme.eq("pin")].pivot(index="id",columns="model",values="loss")
        assert len(s) == 256 and len(pin) == 64
        checks.append([fmt,(s.random-s.probe).mean(),(s.rules-s.probe).mean(),
                       (s.probe-s.auxiliary).mean(),(pin.original-pin.combined).mean()])
    display(pd.DataFrame(checks, columns=["Format","Probe vs random","Probe vs rules","Auxiliary vs probe","Combined gain on pins"]).round(4))
    repeats = pd.read_csv(GD / "replication_rows.csv.gz", dtype={"source_game":str})
    repeated = []
    for fmt, block in repeats[repeats.theme.isin(lessons)].groupby("format"):
        tab = block.pivot(index=["source_game","seed"], columns="model", values=["loss","move"])
        assert len(tab)==256*5 and not tab.isna().any().any()
        sampling = np.random.default_rng(156).integers(256,size=(4000,256))
        for m,r in [("probe","random"),("probe","rules"),("rules","random"),("auxiliary","probe")]:
            diff = (tab["loss"][r].astype(float) - tab["loss"][m].astype(float)).unstack("seed")
            assert diff.shape == (256,5)
            gain = diff.mean(axis=1).to_numpy()
            lo,hi = np.quantile(gain[sampling].mean(axis=1),[.025,.975])
            changed = (tab["move"][m]!=tab["move"][r]).sum()
            repeated.append([fmt,m+" vs "+r,(diff.mean()>0).sum(),changed,gain.mean(),lo,hi])
    display(pd.DataFrame(repeated,columns=["Format","Contrast","Wins / 5","Changed / 1,280","Gain","Low","High"]).round(5))
    """)

    add("""
    ### Does the student still make my choices?

    I separate two questions. How much probability goes to any sound choice? Among those choices, how much goes to mine? A fresh multi-line search and forced checks define the sound alternatives. At least two checked moves, including mine, must come within 0.02 expected points of the best in a competitive position. The last two columns measure what happened to the greedy choice on recorded errors and previously sound moves. Those percentages use their own larger samples.
    ""","""
    pref = pd.read_csv(GD / "preferences.csv.gz")
    pref = pref[np.isclose(pref.tolerance,.02)]
    np.testing.assert_allclose(pref.actual / pref.sound, pref.preference, atol=1e-6)
    recorded = pd.read_csv(GD / "choosing_scores.csv.gz")
    styles = []
    for fmt in ["bullet","rapid"]:
        for name in ["generic","original","A","B","combined","transformer","practical"]:
            p = pref[(pref["format"]==fmt) & pref.model.eq(name)]
            h = recorded[(recorded["format"]==fmt) & recorded.model.eq(name)]
            errors = h[h.substantial_mistake.eq(1)]
            good = h[h.actual_loss.le(.02+1e-9)]
            styles.append([fmt,name,len(p),p.sound.mean(),p.preference.mean(),
                           errors.loss.lt(.10-1e-9).mean(),good.loss.le(.02+1e-9).mean()])
    style_table = pd.DataFrame(styles,columns=["Format","Player","Style turns","Sound","Mine given sound","Errors avoided","Good kept sound"])
    display(style_table.round(3))
    practical = json.loads((GD / "practical.json").read_text())
    print("Validation choice allowing a one-point drop in preference", practical["choice"])
    """)

    add("""
    ### How much does preserving style cost?

    I vary the personal replay weight over 0, 0.25, 1 and 4. At each tolerance I use validation games to select the strongest qualifying policy, allowing the original ghost too. The figure then compares those fixed choices on the same 256 held-out tactical boards per format. A flat curve means the experiment detected no cost at the tested settings. These models cannot establish a personal rating ceiling.
    ""","""
    frontier = pd.read_csv(GD / "validation_frontier.csv")
    for fmt in ["bullet","rapid"]:
        line = frontier[(frontier["format"]==fmt) & np.isclose(frontier.tolerance,.01)]
        assert line.winner.item() == practical["choice"][fmt]
    display(SVG(filename=str(GD / "frontier.svg")))
    """)

    return sections
