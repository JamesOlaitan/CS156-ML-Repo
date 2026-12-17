"""Build and execute the Second Pipeline notebook with the current Python kernel."""

import hashlib
import io
import os
from pathlib import Path
import sys
import zipfile

import nbformat
from nbclient import NotebookClient


OUT = Path(__file__).resolve().parent
cells = []


def make_runtime():
    """Pack the specific inputs used by Run All. Omit private logs and optional training files."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        names = (OUT / "runtime_files.txt").read_text().splitlines()
        for name in sorted(names):
            data = (OUT.parent / name).read_bytes()
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    blob = buffer.getvalue()
    sha = hashlib.sha256(blob).hexdigest()
    (OUT.parent / f"runtime-{sha[:12]}.zip").write_bytes(blob)
    return sha


def text(source):
    cells.append(nbformat.v4.new_markdown_cell(source.strip()))


def code(source):
    cells.append(nbformat.v4.new_code_cell(source.strip()))


text(r"""
# A personalized coach for bullet and rapid chess

**James Olaitan · CS156 Second Pipeline**

I found chess in high school and kept playing online. In my one-minute Bullet games I have one minute for all my moves. A typical Rapid game gives me ten. This project asks whether I make predictable mistakes in either format and what I should practice.

I fit a **risk model** to predict whether I will play a move that makes my expected result much worse. One example is turning a likely win into a likely draw. I also fit a **move model** to rank the legal moves I might choose. Stockfish, a program that searches possible moves and replies, compares my actual choice with the best move it finds. That gives the risk model a label and gives the coach a way to explain a particular move.

My Chess.com games span December 2019 through November 2026. I train on earlier games, choose model settings on the next group, and hold the newest games for the final assessment. That tests what the coach can do on future play. I also test how much time helps using existing Lichess positions under randomly assigned clocks.

**Choose Run All** in Colab or Jupyter. The first cell checks for the [Pipeline 2 files](https://github.com/JamesOlaitan/CS156-ML-Repo/tree/main/pipeline_2) and installs any missing Python packages. If you opened just the notebook, it downloads the files from that folder and checks their SHA-256 fingerprint. The replay can take a few minutes as it reconstructs 40,254 decisions. I use saved weights and predictions to trace real moves through the fitted networks and compare the models. Retraining is optional.
""")

code(r"""
from pathlib import Path
from importlib.util import find_spec
from urllib.request import urlopen
import hashlib, io, subprocess, sys, tempfile, zipfile

dependencies = {"chess": "chess==1.11.2", "numpy": "numpy>=1.24", "pandas": "pandas>=2",
                "matplotlib": "matplotlib>=3.7", "sklearn": "scikit-learn>=1.3", "jinja2": "Jinja2>=3.1"}
missing = [package for module, package in dependencies.items() if find_spec(module) is None]
if missing:
    print("Installing", ", ".join(missing), flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *missing])

def pipeline_files():
    digest = "__DIGEST__"
    filename = f"runtime-{digest[:12]}.zip"
    here = Path.cwd()
    folder = next((p for p in (here, here.parent, here / "pipeline_2") if (p / filename).is_file()), None)
    if folder:
        payload = (folder / filename).read_bytes()
    else:
        print("Getting the replay files from GitHub…", flush=True)
        with urlopen("https://raw.githubusercontent.com/JamesOlaitan/CS156-ML-Repo/main/pipeline_2/" + filename,
                     timeout=120) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("The Pipeline 2 archive differs from this notebook's version. Please reopen it from GitHub.")
    with zipfile.ZipFile(io.BytesIO(payload)) as inputs:
        if folder and all((folder / name).is_file() for name in inputs.namelist()):
            return folder
        target = Path(tempfile.mkdtemp(prefix="chess-pipeline-2-")).resolve()
        if any(not (target / name).resolve().is_relative_to(target) for name in inputs.namelist()):
            raise ValueError("Unexpected path in archive")
        inputs.extractall(target)
        return target

ROOT = pipeline_files()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
print("Pipeline 2 is ready.")
""".replace("__DIGEST__", make_runtime()))

code(r"""
import inspect
import json
import unittest

import chess
import chess.svg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, SVG, display

RESULTS = ROOT / "results"
POSITIONS = ROOT / "data/processed/positions.csv.gz"
TABLE_DTYPES = {"row_id": str, "game_id": str}
positions = pd.read_csv(POSITIONS, dtype=TABLE_DTYPES)
formats = ["bullet", "rapid"]

def read_json(path):
    return json.loads(path.read_text())

def show_figure(relative_path, width=900):
    display(Image(filename=str(ROOT / relative_path), width=width))

def excerpt(function, match, lines_before=0, lines_after=0):
    source = inspect.getsource(function).splitlines()
    start = next(index for index, line in enumerate(source) if match in line)
    print("\n".join(source[max(0, start-lines_before):start+lines_after+1]))

metadata = read_json(POSITIONS.with_name("metadata.json"))
show_figure("docs/diagram/workflow.png")
""")

text(r"""
## 1 Replay games and label a move

The archive contains both sides' moves. I replay both sides in order, but I create a prediction row only when it is my turn. Each row starts with the position in its original colors, the initial clock and increment, both clocks at the beginning of that turn, and the move number. The baseline board inputs use those known details. Maia also uses rating categories, with ratings recovered from earlier completed games. The outcome fields are the chosen move, the board and clock after the move, elapsed time, and the engine's evaluation. The risk models never receive those outcome fields as inputs.

I use rated Bullet and Rapid games under standard chess rules. I consider my turns 6 through 45 when there were at least two legal moves. I keep every turn when 12 or fewer qualify. In a longer game I keep 12 choices spaced from the first qualifying turn to the last. Splitting by whole game keeps boards from the same match together, since consecutive positions often look almost identical. The first and last dates below use UTC.
""")

code(r"""
counts = positions.groupby(["split", "format"]).agg(
    games=("game_id", "nunique"), positions=("row_id", "size"),
    substantial_mistakes=("substantial_mistake", "sum"),
    rate=("substantial_mistake", "mean"), first_game_utc=("game_end_utc", "min"),
    last_game_utc=("game_end_utc", "max"),
)
index = pd.MultiIndex.from_product([["train", "validation", "test"], formats])
display(counts.reindex(index).style.format({"rate": "{:.1%}"}))
cells = metadata["cells"]
assert all(cell["games_selected_for_replay"] == cell["eligible_games_after_pilot_exclusion"]
           for cell in cells.values())
format_counts = metadata["raw_games_by_format"]
display(pd.Series({
    "Archive games across all formats": metadata["raw_deduplicated_games"],
    "Archive games classified as Bullet or Rapid": sum(format_counts[mode] for mode in formats),
    "Games replayed": sum(cell["games_selected_for_replay"] for cell in cells.values()),
    "Replayed games without a qualifying turn": sum(cell.get("games_without_eligible_personal_turns", 0)
                                                   for cell in cells.values()),
    "Games contributing model rows": metadata["games"],
}, name="Games").to_frame())
""")

code(r"""
from audit_data import load_positions, verify_dataset, verify_prior_ratings
from data_pipeline import PILOT_URLS, build_candidates, load_pilot_urls, restore_games

archive, selection = restore_games()
replayed = build_candidates(archive, selection)
verify_prior_ratings(archive)
verify_dataset(load_positions(), replayed, metadata, load_pilot_urls(PILOT_URLS))
print(f"Verified {len(positions):,} rows across {metadata['games']:,} whole games.")
print("Replayed the retained PGNs and checked both clocks, both board states, legal engine lines,")
print("the recorded move, UTC splits, previous ratings, and the label arithmetic.")
print("Dataset SHA-256:", metadata["positions_sha256"])

state = positions.fen.map(lambda fen: " ".join(fen.split()[:4]))
in_training = set(state[positions.split.eq("train")])
held_out = positions.split.eq("test")
seen_placement = state[held_out].isin(in_training)
print(f"{seen_placement.sum():,} of {held_out.sum():,} test boards shared their first four FEN fields "
      "with a board in a training game.")
""")

text(r"""
### Follow one Black turn

The game trace below was chosen to make the clock accounting visible. My previous move left Black with 33.7 seconds. White moved next and their clock became 39.2. Those are the two clock readings used when I start my decision as Black. After I make my next move, the 33.0-second annotation says how much time remained afterward. With no increment, that implies 0.7 seconds elapsed. The increment would be added back before computing elapsed time. This reading belongs in the analysis of what happened, so the risk model uses the two previous readings.
""")

code(r"""
from data_pipeline import Labeler, position_rows

trace = positions.loc[positions.row_id.eq("187559924502:39")].iloc[0]
pgn = next(game["pgn"] for game in archive if game["url"] == trace.game_url)
parsed = chess.pgn.read_game(io.StringIO(pgn))
nodes = list(parsed.mainline())
for n in nodes[trace.ply-2:trace.ply+1]:
    print(f"{n.san():5s}  {n.comment}")
print(f"Before: {trace.fen}")
print(f"After:  {trace.post_fen}")
assert chess.Board(trace.fen).turn == chess.BLACK
before = chess.Board(trace.fen)
before.push(chess.Move.from_uci(trace.move_uci))
assert before.fen() == trace.post_fen
display(pd.DataFrame([trace[["player_color", "pre_clock_seconds", "opponent_pre_clock_seconds",
                            "increment_seconds", "move_uci", "move_san", "post_clock_seconds",
                            "thinking_time_seconds"]]]).reset_index(drop=True))
excerpt(position_rows, "post_clock = node.clock()", lines_before=5, lines_after=6)
""")

text(r"""
### Turn two engine evaluations into one target

I used **full native Stockfish 19** with its standard embedded NNUE network. For each row I searched from the pre-move position, once with every legal move available and once forcing the recorded move as the first move. Both searches use 25,000 nodes and look at the position from the player's color. If the engine already chooses my move, one evaluation serves both roles. This makes a Black win count as a win when I play Black.

Stockfish returns wins, draws and losses per 1,000 engine-model games. A win earns one game point and a draw earns half, so $E=(W+D/2)/1000$. I use $\Delta=\max(0,E_{\mathrm{engine}}-E_{\mathrm{played}})$ and $y=\mathbf{1}\{\Delta\geq 0.10\}$. The zero floor handles small search-order reversals. Chess.com's expected-points scale starts its mistake band at 0.10. I use the same cutoff with Stockfish's own outcome estimates and test two other cutoffs below. The WDL calibration describes engine self-play, so these game points are an engine-based scale for comparing two moves in the same position.

The deeper-search audit selected one turn per test game with a salted hash of the row ID before looking at outcomes. The label and the precise recommended move can have different degrees of stability. [Stockfish 19 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) · [Stockfish WDL model](https://official-stockfish.github.io/docs/stockfish-wiki/Useful-data.html) · [Chess.com Published-Data API](https://www.chess.com/news/view/published-data-api)
""")

code(r"""
best_w, best_d, _ = map(int, trace.best_wdl.split())
played_w, played_d, _ = map(int, trace.played_wdl.split())
best_score = (best_w + best_d / 2) / 1000
played_score = (played_w + played_d / 2) / 1000
loss = max(0, best_score - played_score)
assert np.isclose(loss, trace.expected_score_loss)
print(f"Best {trace.best_move_san}: ({best_w} + {best_d}/2)/1000 = {best_score:.4f}")
print(f"Played {trace.move_san}: ({played_w} + {played_d}/2)/1000 = {played_score:.4f}")
print(f"Loss {loss:.4f}; target {int(loss >= 0.10)}")
engine = metadata["engine"]
print(f"{engine['name']}, {engine['bytes']:,} bytes, {engine['network']}, "
      f"{engine['nodes_per_root_search']:,} nodes per root search")
excerpt(Labeler.label, "loss_numerator", lines_before=5, lines_after=2)

engine_audit = read_json(POSITIONS.with_name("engine_audit.json"))
print(f"Deeper audit: {engine_audit['audit_nodes']:,} nodes per root search")
tactical_audit = read_json(POSITIONS.with_name("tactical_engine_audit.json"))
audit_cols = ["games", "num_labels_agree", "num_best_moves_agree"]
audit_reports = {"One turn per test game": engine_audit,
                 "One flagged turn per game": tactical_audit}
display(pd.concat({name: pd.DataFrame(audit["cells"]).T[audit_cols]
                   for name, audit in audit_reports.items()}))
overlap = sum(cell["overlap_with_unrestricted_audit"] for cell in tactical_audit["cells"].values())
print(f"The samples share {overlap} turns.")
""")

text(r"""
## 2 How the risk models learn

I give the fully connected network and the boosted trees the same 54 values. The tree tests whether cutoffs on features such as time remaining can pick out high-risk turns. The network tests whether learning combinations of those values helps. Both use summaries such as the number of pieces under attack. The convolutional network (CNN) tests what happens when the input keeps the location of each piece.

The CNN gets one 8-by-8 map for each piece type and side, four maps for castling rights, a map for a special pawn-capture square and 11 values for the clocks and game context. When I play Black I flip the board and swap the colors so that my pawns move the same way in the model's view. Numeric scaling is learned from training rows.
""")

code(r"""
from baseline_features import CONTEXT_NAMES, PLANE_NAMES, TABULAR_NAMES, build_features
from manual_models import ManualCNN, ManualMLP, ManualXGBoost, cross_correlate, sigmoid

show_figure("figures/inputs_exploded.png")
sample = trace.to_frame().T
encoded = build_features(sample)
print("Engineered features:", len(TABULAR_NAMES))
print("Board plane shape:", encoded.planes[0].shape)
print("Separate context features:", len(CONTEXT_NAMES))
features = pd.Series(encoded.tabular[0], index=TABULAR_NAMES, name="pre-move input")
display(features[["log_player_clock", "player_clock_fraction", "in_check", "legal_moves",
                  "legal_captures", "own_loose_attacked_count", "opponent_loose_attacked_count"]]
        .to_frame().style.format("{:.3f}"))
""")

text(r"""
### Fully connected network

For a row $x$, the model computes $h_1=\max(0,xW_1+b_1)$, $h_2=\max(0,h_1W_2+b_2)$ and $z=h_2W_3+b_3$. A hidden unit adds weighted input values and a bias. The ReLU sets any negative sum to zero. The final logit $z$ becomes a probability $p=\sigma(z)=1/(1+e^{-z})$. I minimize mean binary cross-entropy, which for one row is $\log(1+e^z)-yz$. Differentiating the first term gives $p$, and differentiating the second gives $-y$, so the signal going backward is $(p-y)/B$ in a batch of size $B$. A dense weight changes in proportion to how strongly its input unit was active and how the loss depends on the output. The ReLU passes the error signal through only at positive activations.

The cell below uses an archived fitted checkpoint on the Black position. It exposes the hidden activations, final weighted sum, probability and single-row loss. NumPy handles matrix multiplication. The layer weights, chain rule and Adam updates with decoupled weight decay are implemented in the source. [Murphy, chapter 13](https://probml.github.io/pml-book/book1.html) · [Adam](https://arxiv.org/abs/1412.6980) · [AdamW](https://arxiv.org/abs/1711.05101)
""")

code(r"""
from baseline_features import Standardizer

with np.load(RESULTS / "baseline_checkpoints/fully_connected_pooled.npz") as checkpoint:
    weights = {name: checkpoint[name] for name in checkpoint.files
               if name.endswith(("_weight", "_bias"))}
    standardize = Standardizer(*(checkpoint[name] for name in ["medians", "means", "scales", "active"]))
model = ManualMLP(len(TABULAR_NAMES), (weights["first_bias"].size, weights["second_bias"].size),
                  prior_logit=0, seed=156)
model.parameters = weights
logits, h1, h2 = model.forward(standardize.transform(encoded.tabular))
mlp_probability = float(sigmoid(logits)[0])
print("First five activations in layer 1:", np.round(h1[0, :5], 4))
print("First five activations in layer 2:", np.round(h2[0, :5], 4))
print(f"Logit {logits[0]:+.4f} -> probability {mlp_probability:.4f}; target {trace.substantial_mistake}")
print(f"Single-position loss: {np.logaddexp(0, logits[0]) - trace.substantial_mistake*logits[0]:.4f}")
excerpt(ManualMLP.gradients, "delta =", lines_before=1, lines_after=6)
""")

text(r"""
### Boosted trees with a second-order update

The boosted model starts at the logit of the training mistake rate. Each fitted tree adds a small correction. With the current probability $p_i$ for row $i$, the first derivative is $g_i=p_i-y_i$ and the local curvature is $h_i=p_i(1-p_i)$. Both come from differentiating binary cross-entropy with respect to the logit. When $G$ is negative, expected mistakes sum to less than the observed count in that group and the update raises their logit. A candidate leaf gives the same logit correction $w$ to its rows. Summing their gradients $G$ and curvatures $H$, its approximate objective is $Gw+\frac{1}{2}(H+\lambda)w^2$. Differentiating with respect to $w$ and setting the derivative to zero gives $w=-G/(H+\lambda)$.

For a candidate split, I compare the optimized objectives for the two new leaves with the optimized objective for their parent. The gain is $\tfrac12[G_L^2/(H_L+\lambda)+G_R^2/(H_R+\lambda)-G^2/(H+\lambda)]-\gamma$. The squared term is the square of the sum of gradients. The penalty $\gamma$ makes an extra split worthwhile only if its estimated improvement is large enough. Here $\lambda=3$, $\gamma=0.05$ and each accepted tree correction is multiplied by 0.06. Training-only quantile histograms limit the candidate thresholds. This implementation follows the objective in the paper and uses a compact histogram search. [Chen and Guestrin, section 2](https://arxiv.org/abs/1603.02754)
""")

code(r"""
tree_spec = read_json(RESULTS / "baseline_checkpoints/xgboost_pooled.json")
tree_normalizer = Standardizer(*(np.asarray(tree_spec["scaling"][name])
                                 for name in ["medians", "means", "scales", "active"]))
tree_row = tree_normalizer.transform(encoded.tabular)[0]
leaf = tree_spec["trees"][0]
path = []
while leaf["feature"] is not None:
    feature = leaf["feature"]
    threshold = tree_spec["edge_values"][feature][leaf["boundary"]]
    left = bool(tree_row[feature] <= threshold)
    path.append({"feature": TABULAR_NAMES[feature], "standardized input": tree_row[feature],
                 "standardized threshold": threshold, "branch": "left" if left else "right"})
    leaf = leaf["left"] if left else leaf["right"]
display(pd.DataFrame(path).style.format(precision=3))
z0 = tree_spec["prior_logit"]
step = tree_spec["settings"]["learning_rate"] * leaf["value"]
print(f"Training prior {sigmoid(z0):.3f}; first tree leaf weight {leaf['value']:+.3f}.")
print(f"Logit change {step:+.3f}; updated probability after one tree {sigmoid(z0+step):.3f}.")
excerpt(ManualXGBoost.grow, "gain = ", lines_before=1, lines_after=7)
""")

text(r"""
### Convolutional network

A shared $3\times3$ filter can activate whenever a pattern appears in a local board neighborhood. For square $(r,c)$ and filter $k$, the first layer adds $K_{a,b,j,k}X_{r+a,c+b,j}$ over all nine offsets $(a,b)$ and all input channels $j$, then adds the filter bias and applies ReLU. The code implements cross-correlation, the usual neural-network convention in which the kernel is slid without reversing it. Two layers expand the region that can affect a response. Averaging over $2\times2$ regions shrinks the board maps to $4\times4$ while retaining rough location. Then I add the clock and turn variables and use a dense readout.

In the example, one filter uses the same weights at all 64 squares. Its gradient adds up the effects of those 64 uses. The heatmap displays one intermediate activation from the first layer on a validation board. It shows where a filter responds on one position. The final mistake probability uses all channels and both spatial layers. [Murphy, chapter 14](https://probml.github.io/pml-book/book1.html) · [Olah, weight sharing](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/)
""")

code(r"""
from baseline_features import canonical_board

cnn = read_json(RESULTS / "cnn_example.json")
selected_plane = np.asarray(cnn["patch_values"])
selected_kernel = np.asarray(cnn["kernel_values"])
patch_sum = np.sum(selected_plane * selected_kernel)
np.testing.assert_allclose(max(0, patch_sum + cnn["filter_bias"]), cnn["activation"], atol=1e-6)
square_name = chess.square_name(chess.square(cnn["column"], cnn["row"]))
print(f"Filter {cnn['filter']}, canonical square {square_name}:")
print(f"Patch dot product {patch_sum:.4f} + bias {cnn['filter_bias']:+.4f} "
      f"-> ReLU {cnn['activation']:.4f} -> later layers give p={cnn['predicted_probability']:.3f}.")
print("Largest three signed plane contributions by magnitude:")
display(pd.Series(cnn["per_plane_contributions"], name="patch × kernel")
        .sort_values(key=abs, ascending=False).head(3).to_frame())
display(SVG(chess.svg.board(canonical_board(cnn["fen"]), size=275,
                            squares=chess.SquareSet([chess.parse_square(square_name)]))))
fig, ax = plt.subplots(figsize=(4.7, 3.4), layout="constrained")
heat = ax.imshow(cnn["activation_map"], origin="lower", cmap="cividis")
ax.scatter(cnn["column"], cnn["row"], marker="s", facecolor="none", edgecolor="white", s=90)
ax.set(xticks=range(8), yticks=range(8), xticklabels=list("abcdefgh"),
       yticklabels=range(1, 9), title="First-layer activations for filter zero")
fig.colorbar(heat, ax=ax, label="ReLU activation")
plt.show()
excerpt(cross_correlate, "windows =", lines_before=1, lines_after=3)
""")

code(r"""
history = pd.read_csv(RESULTS / "baseline_history.csv")
baselines = read_json(RESULTS / "baseline_models.json")
names = ["XGBoost", "Fully connected", "CNN"]
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), layout="constrained")
for ax, name in zip(axes, names):
    setting = next(item for item in baselines["models"]
                   if item["model"] == name and item["training_scope"] == "pooled")
    curve = history[(history.model == name) & (history.training_scope == "pooled")
                    & (history.candidate == setting["candidate"])]
    ax.plot(curve.step, curve.train_ap, color="#2e586d", label="Training rows")
    ax.plot(curve.step, curve.validation_ap, color="#a54b28", label="Validation macro")
    ax.axvline(setting["step"], color="#536071", linestyle=":", label="Selected step")
    ax.set(title=name, xlabel="Trees" if name == "XGBoost" else "Epochs", ylabel="Average precision")
axes[-1].legend(fontsize=8)
plt.show()

suite = unittest.defaultTestLoader.loadTestsFromNames(["test_data_pipeline", "test_baselines"])
report = unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(suite)
assert report.wasSuccessful()
""")


text(r"""
### Follow the same bishop move through both fitted networks

Here I use the Rapid board from the paper. My bishop moved from e2 to f3 and left the pawn on c4 undefended. Stockfish labeled it a mistake. A dense unit starts with a weighted sum plus an intercept, like the equation in linear regression. Its rectifier sends zero if that sum is negative. The CNN does the same calculation on a small patch of squares, applying each filter across the board. These traces use the saved model weights. The gradients show how the loss would respond to changing an early weight on this example.
""")

code(r"""
from model_walkthrough import cnn_walkthrough, dense_walkthrough

saved_trace = read_json(RESULTS / "model_walkthrough.json")
rapid_turn = positions.loc[positions.row_id.eq(saved_trace["row_id"])]
rapid_x = build_features(rapid_turn)
rapid_y = int(rapid_turn["substantial_mistake"].iloc[0])
dense_trace = dense_walkthrough(rapid_x.tabular, rapid_y)
cnn_trace = cnn_walkthrough(rapid_x, rapid_y)
for name, result in [("fully_connected", dense_trace), ("cnn", cnn_trace)]:
    np.testing.assert_allclose(result["risk"], saved_trace[name]["risk"], rtol=1e-6)

show_figure("figures/opening_move_labeled.png")
display(pd.DataFrame(dense_trace["first_terms"]).style.format(precision=4))
print(f"Dense: first unit {dense_trace['first_activation']:.6f}, "
      f"second-layer unit {dense_trace['second_activation']:.6f}, "
      f"logit {dense_trace['logit']:.6f}, risk {dense_trace['risk']:.2%}.")
print(f"Clock-weight gradient for this turn: {dense_trace['clock_weight_gradient']:+.6f}.")

show_figure("figures/attacker_geometry.png", width=750)
display(pd.DataFrame(cnn_trace["nonzero_inputs"]).style.format(precision=4))
print(f"CNN: e2 activation {cnn_trace['first_activation']:.6f}, "
      f"second filter {cnn_trace['second_activation']:.6f}, "
      f"pooled response {cnn_trace['pooled_activation']:.6f}, "
      f"dense unit {cnn_trace['dense_activation']:.6f}, risk {cnn_trace['risk']:.2%}.")
early = cnn_trace["early_kernel_gradient"]
display(pd.DataFrame(early["bishop_centers"]).style.format(precision=6))
print(f"Shared center bishop weight gradient: {early['gradient']:+.6f}.")
""")

text(r"""
## 3 Adapt a pretrained chess model

A checkpoint is a saved set of model weights. I start with the same public Rapid Maia-2 checkpoint for both formats. Maia predicts what a person at a given rating might do. I use its board-and-rating summary along with the clocks for two new predictions. One scores my risk of a mistake. The other adjusts Maia's scores for the legal moves. For most opponents I had no earlier rating in my records. I use the documented fallback for those rows and show its frequency below. This limits claims about how much opponent-specific information Maia saw.

The frozen model treats Maia's 1,024-component board representation as a fixed input to one risk head per format. The matched context control gives similarly structured heads the identical clock and turn values without the board representation. The fine-tuned models release the final feed-forward block. The shared version learns one adapted copy for both formats. The separate version learns a copy for each. The original pretrained policy output also receives a rank-16 residual adapter and a learned temperature for each format. The residual starts at zero so it can learn corrections to the pretrained move scores.

I fit the risk labels with binary cross-entropy and the chosen moves with a masked cross-entropy. Only legal moves enter the move softmax. If move $a$ was played and $L$ is the legal move set, its loss is $\log\sum_{b\in L}e^{z_b}-z_a$. For an adapted variant the training objective averages risk loss plus 0.30 times move loss within each format and gives both formats equal weight. I saved the best validation epoch independently for risk and moves. [Maia-2 paper](https://arxiv.org/abs/2409.20553) · [Official Maia-2 code](https://github.com/CSSLab/maia2)
""")

code(r"""
show_figure("figures/maia_inputs.png")
maia = read_json(RESULTS / "maia_run.json")
display(pd.Series(maia["checkpoint"], name="Maia-2 checkpoint").to_frame())
display(pd.DataFrame(maia["ratings"]["missing_by_format_split"]))
display(pd.DataFrame([
    {"method": name, "risk checkpoint epoch": details["risk_epoch"],
     "move checkpoint epoch": details["move_epoch"],
     "head parameters": details["trainable_head_parameters"],
     "tail parameters": details["trainable_encoder_parameters"]}
    for name, details in maia["models"].items()
]))
print("Legal move loss as implemented:")
source = (ROOT / "maia_transfer.py").read_text().splitlines()
start = next(i for i, line in enumerate(source) if line.startswith("def move_loss"))
print("\n".join(source[start:start+5]))
""")

text(r"""
## 4 Evaluate probabilities on the same new games

Average precision (AP) answers a triage question. If I review the highest-risk positions first, how many actual mistakes does the ranking bring to the front? At each score threshold I calculate precision as the fraction of reviewed positions that were mistakes and recall as the fraction of all mistakes covered. AP sums precision weighted by each new step of recall. A constant score gives the mistake rate as a baseline. AUROC is the probability that a random mistake ranks ahead of a random nonmistake, with ties split evenly. Flagging every move gives full recall, while flagging one obvious error can give perfect precision. AP helps me weigh both when choosing how to order my review list. Brier score is the average squared probability error. On a nonmistake, predicting 90% costs .81, while 60% costs .36. Lower is better.

I choose the production risk model by taking the arithmetic mean of validation AP in bullet and rapid, so the larger training or test format does not have extra weight in the choice. Every method predicts the same test positions, with counts shown in the replay table. The intervals resample whole games so that repeated positions from one game travel together. Paired comparisons reuse each game draw across methods. [AP definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
""")

code(r"""
from evaluate_risk import load_predictions, measure, rank_validation

population, probabilities = load_predictions(POSITIONS, [
    RESULTS / "baseline_predictions.csv.gz", RESULTS / "maia_risk_predictions.csv.gz",
])
metrics = measure(population, probabilities)
ranking, selected, best_scratch = rank_validation(metrics)
assert selected[0] == read_json(RESULTS / "risk_selection.json")["selected_risk"]["model"]
print(f"Validation selected {selected[1]} {selected[0]}; macro AP {ranking.loc[selected, 'macro_ap']:.4f}.")
display(Markdown((RESULTS / "risk_heldout_table.md").read_text()))
display(ranking[["bullet_ap", "bullet_rank", "rapid_ap", "rapid_rank", "macro_ap", "selection_eligible"]]
        .style.format({"bullet_ap": "{:.3f}", "rapid_ap": "{:.3f}", "macro_ap": "{:.3f}"}))
""")

code(r"""
contrasts = pd.read_csv(RESULTS / "risk_bootstrap_contrasts.csv")
display(contrasts.query("metric == 'ap'")[["contrast", "format", "difference", "ci_low", "ci_high", "games"]]
        .style.format({"difference": "{:+.3f}", "ci_low": "{:+.3f}", "ci_high": "{:+.3f}"}))

""")

text(r"""
The full-tree comparison measures the contribution of engineered board inputs beyond clock and turn information. The matched Maia comparison asks whether its frozen representation adds information to its own context heads. The shared-versus-separate comparison asks how much one adapted encoder can serve both formats. Each interval describes a paired difference on these particular test games. A test estimate does not change which model validation selected.

### Transfer between formats and reliability of probability estimates

Each scratch architecture has a pooled, bullet-only and rapid-only fit, tuned using only its own training scope. Every test set below is the same newest block. Moving from rapid to bullet changes the clock distribution as well as play conditions. A classifier's ranking can still be useful while its actual probability scale fails in the new format.
""")

code(r"""
transfer = pd.read_csv(RESULTS / "risk_transfer_grid.csv")
transfer_table = transfer.pivot(index=["model", "training_scope"], columns="format",
                               values=["ap", "auroc", "brier", "log_loss"])
display(transfer_table.style.format("{:.3f}"))

fc = pd.read_csv(RESULTS / "baseline_predictions.csv.gz", dtype=TABLE_DTYPES)
fc = fc.query("model == 'Fully connected' and training_scope == 'rapid' and split == 'test'")
display(fc.groupby("format").agg(mean_prediction=("probability", "mean"),
                                 observed_rate=("substantial_mistake", "mean"))
        .style.format("{:.3f}"))
display(positions[positions.split.eq("test")].groupby("format")
        [["base_seconds", "pre_clock_seconds", "opponent_pre_clock_seconds"]].median())

fig, ax = plt.subplots(figsize=(5.4, 4.3), layout="constrained")
for mode, color in (("bullet", "#a54b28"), ("rapid", "#2e586d")):
    part = fc[fc.format.eq(mode)].copy()
    part["bin"] = pd.qcut(part.probability, 5, duplicates="drop")
    groups = part.groupby("bin", observed=True).agg(prediction=("probability", "mean"),
                                                     actual=("substantial_mistake", "mean"))
    ax.plot(groups.prediction, groups.actual, "o-", label=f"Test {mode}", color=color)
ax.plot([0, 1], [0, 1], color="#667484", linestyle=":", label="Prediction = outcome")
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean probability in a fifth of scores",
       ylabel="Observed mistake rate", title="Rapid-only dense model on both test formats")
ax.legend()
plt.show()
""")

text(r"""
The table and figure compare the rapid-only dense model's predicted probabilities with the actual outcomes. Compare its AP and Brier score in the same column. A model can rank mistakes ahead of other turns even when its risk estimates are too high. Bullet and rapid differ sharply in available clock time. This shift is a plausible contributor and the observational comparison leaves other explanations open.

### How training-set size affects mistake ranking

I train the pooled fully connected network at 10%, 25%, 50%, 75% and 100% of the 2,725 training games. I use boosted trees as a second check. For each of six subset seeds, I sample whole games within format and chronological blocks. A larger subset contains every game from the smaller subset under that seed. Each selected game contributes all its retained turns, up to 12 per game. For each fit, I hold the architecture and training rules fixed, fit preprocessing on its own subset and choose the stopping checkpoint using the same validation games. The 130 test games stay fixed.

Macro AP is the average of Bullet and Rapid AP. I average those scores across draws of smaller training sets and show how results vary with the draw. The full set has one fit because every seed draws the same games at 100%. The final comparison subtracts the mean 75% score from the full-fit score and resamples the same test games for both. This gives an evaluation interval conditional on these fitted models. The spread across the six training draws describes a different source of variation.
""")

code(r"""
size = pd.read_csv(RESULTS / "training_size_summary.csv")
final_test = size.loc[size.split.eq("test")]
by_size = final_test.pivot(
    index=["model", "train_percent"], columns="format", values=["ap_mean", "brier_mean"]
)
sizes = final_test.loc[final_test["format"].eq("macro")].set_index(["model", "train_percent"])
display(sizes[["train_games_mean", "train_positions_mean", "fits"]].join(by_size.set_axis(
    [f"{mode.title()} {score.split('_')[0].upper()}" for score, mode in by_size.columns], axis=1
)).style.format(precision=3))
show_figure("figures/training_size.png")
gain = pd.read_csv(RESULTS / "training_size_contrasts.csv")
display(gain[["model", "format", "metric", "smaller_seed_mean", "full_value",
              "difference", "ci_low", "ci_high", "seed_delta_min", "seed_delta_max"]]
        .style.format(precision=3))
""")


text(r"""
### Check the definition of a mistake

I keep the same dated game splits and fit the same model families at .05 and .15 expected points lost. I choose each cutoff's winning model using validation. The main .10 results come from the original fitted models. I compare AP with the mistake rate at each cutoff because changing the label changes the number of mistakes the model can find. Whole test games are the units for the bootstrap intervals.
""")

code(r"""
cutoff_models = pd.read_csv(RESULTS / "threshold_sensitivity.csv")
cutoff_selected = pd.read_csv(RESULTS / "threshold_sensitivity.selected.csv")
assert cutoff_selected.loc[cutoff_selected.cutoff.eq(.10), "positives"].to_list() == [190, 56, 246]
display(cutoff_selected[["cutoff", "format", "positives", "n", "positive_rate", "ap", "brier",
                        "ap_lift", "ap_lift_ci_low", "ap_lift_ci_high"]]
        .style.format({"positive_rate": "{:.1%}", "ap": "{:.3f}", "brier": "{:.3f}",
                       "ap_lift": "{:+.3f}", "ap_lift_ci_low": "{:.3f}", "ap_lift_ci_high": "{:.3f}"}))
variants = cutoff_models.query("split == 'test' and format == 'macro'")
display(variants.pivot(index="method", columns="cutoff", values="ap").style.format("{:.3f}"))
""")

text(r"""
The tree reached .293 mean AP at half the training games and .307 at full size. From 75% to full size, the dense model gained .022 mean AP with a paired game interval of [-.005, .053]. Its Bullet gain was .041 [.008, .074]. The tree gained .011 mean AP [-.005, .022]. The smaller sets already show ranking signal in this archive, and the Bullet result supports using more of the history for the dense model. The experiment tests the chosen training procedure. A larger dense-network subset also produces more batches per epoch.

### Check which move the model anticipates

Move top-1 counts exact first choices. Top-3 counts the true move anywhere in the three highest probabilities. Mean negative log probability also rewards spreading confidence sensibly across multiple plausible moves. I choose the move system by validation mean log loss across formats, independently from the risk choice. The uniform reference gives each legal move probability $1/L$ on a board with $L$ choices.
""")

code(r"""
move = pd.read_csv(RESULTS / "maia_move_metrics.csv")
move_validation = move.query("split == 'validation'").groupby("model")["move_log_loss"].mean().sort_values()
print("Validation selection for moves:", maia["selected_by_validation"]["move"])
display(move_validation.rename("validation mean move log loss").to_frame().style.format("{:.3f}"))
display(move.query("split == 'test'")[["model", "format", "n", "top1", "top3",
                                         "move_log_loss", "uniform_top3"]]
        .style.format({"top1": "{:.1%}", "top3": "{:.1%}", "move_log_loss": "{:.3f}", "uniform_top3": "{:.1%}"}))
paired_move = pd.read_csv(RESULTS / "maia_move_comparison.csv")
display(paired_move[["format", "metric", "candidate", "reference", "difference", "ci_low", "ci_high"]]
        .style.format(precision=3))
""")


text(r"""
### Add recent moves and a graph of attacks and protection

The sequence model asks how I reached the current board. It reads the eight completed half-moves before my turn. A completed move supplies the piece, squares, capture and check indicators, and the time already used. The GRU carries some of its state forward and proposes an update for the rest, $h_t=u_t\odot h_{t-1}+(1-u_t)\odot c_t$. The 16 final values join the 54 board and clock inputs. The actual move I am about to play and the time I will spend making it are still unknown.

A graph represents each piece as a node on its current square. Incoming attack links and protection links have different learned weights. For example, on the Rapid bishop board, c4 receives one signal from the knight on e5 and another from the bishop on e2. The update averages each type separately, then adds those results to a weighted representation of the c4 pawn itself. The whole board's average and strongest responses by side join the 54 existing inputs.
""")

code(r"""
from sequence_risk import ManualSequenceGRU

recent = read_json(RESULTS / "sequence_trace.json")
graph = read_json(RESULTS / "graph_trace.json")
assert recent["row_id"] == graph["row_id"] == saved_trace["row_id"]
assert recent["recent_moves"][-1]["ply"] + 1 == recent["ply_under_prediction"]
display(pd.DataFrame(recent["recent_moves"])[["side", "uci", "elapsed_seconds", "clock_after",
                                             "carry", "resulting_state"]].style.format(precision=3))
last = recent["recent_moves"][-1]
new_state = last["carry"] * last["previous_state"] + (1 - last["carry"]) * last["proposal"]
assert np.isclose(new_state, last["resulting_state"])
print(f"Last completed move updates one GRU entry to {new_state:.4f}. "
      f"The whole model gives {recent['risk']:.2%} risk.")
excerpt(ManualSequenceGRU.forward, "proposal = ", lines_before=2, lines_after=3)

show_figure("figures/graph_rapid_messages.png")
channel = graph["strongest_active_protection_channel"]
terms = [channel[key] for key in ("own_term", "attack_term", "protect_term", "bias")]
assert np.isclose(max(0, sum(terms)), channel["first_layer_activation"], atol=1e-6)
print(f"One c4 pawn channel: self {terms[0]:+.4f}, attack {terms[1]:+.4f}, "
      f"protection {terms[2]:+.4f}, bias {terms[3]:+.4f}, activation {max(0, sum(terms)):.4f}.")
print(f"The whole model gives {graph['probability']:.2%} risk.")
# Read the training code here so this walkthrough can run without PyTorch.
source = (ROOT / "graph_model.py").read_text().splitlines()
start = next(i for i, line in enumerate(source) if line.strip().startswith("def updates("))
print("\n".join(source[start:start+6]))
""")

text(r"""
### Test order, board links, and a blend of risk scores

The shuffled-history control sees the same completed moves in a different order. The graph control mixes information from every other teammate and every opponent, instead of just the pieces linked on the board. To test whether the models complement each other, I select a weighted average of dense, sequence and graph probabilities using validation AP. I measure the test differences using the same whole-game resamples for each model.

I also group test turns by the median time on my recent completed moves. The training distribution for each format supplies the fast-history cutoff. This gives an observational check for a pattern in my clock use. The game records do not reveal why I moved quickly. Exercise choices still depend on actual improvements after practice.
""")

code(r"""
extension_study = read_json(RESULTS / "risk_extension_study.json")
extension_metrics = pd.read_csv(RESULTS / "risk_extension_metrics.csv")
comparison = pd.read_csv(RESULTS / "risk_extension_contrasts.csv")
display(pd.Series(extension_study["validation_ap"], name="Validation AP").to_frame().style.format("{:.3f}"))
print("Validation-selected blend:", extension_study["blend_weights"])
display(extension_metrics.query("split == 'test'").pivot(index="model", columns="format",
                                                           values=["ap", "brier"]).style.format("{:.3f}"))
display(comparison.query("format == 'macro' or metric == 'ap'")
        [["first", "second", "format", "metric", "difference", "ci_low", "ci_high"]]
        .style.format(precision=4))
display(pd.read_csv(RESULTS / "sequence_recent_pace.csv").style.format(
    {"training_cutoff_seconds": "{:.2f}", "mistake_rate": "{:.1%}", "mean_predicted_risk": "{:.1%}"}))
display(pd.DataFrame(extension_study["case_risks"]).style.format("{:.1%}"))
""")

text(r"""
## 5 Find the pattern and explain individual moves

I assign each position tactical markers that are available before the move, then group test positions by those markers. A game can recur inside a marker or contribute to multiple markers. The weakness map shows both the observed mistake rate and the selected model's average probability. I resample games within a format for intervals and use the same rules in both formats. The differences describe my recorded play under these conditions, which also vary in days, opponents and time controls.
""")

code(r"""
show_figure("figures/tactical_examples.png")
show_figure("figures/weakness_map.png")
weakness = pd.read_csv(RESULTS / "weakness_map.csv")
display(weakness[["motif", "format", "positions", "games", "mistakes", "observed_rate", "mean_risk"]]
        .style.format({"observed_rate": "{:.1%}", "mean_risk": "{:.1%}"}))
""")

text(r"""
The selected risk model can put a board on my review list. The move model estimates what I am tempted to play, and a deeper Stockfish search explains its concrete consequence. The two held-out examples below use zero-shot Maia to make the pretrained system's contribution visible and show how the personalized checkpoint ranked the same move. They include a successful anticipation and a miss. Each is a diagnostic example, separate from the aggregate evaluation.

In the rapid example, Maia puts about 95% probability on **Bxf3**, the move I played. That bishop leaves its defense of c4, so Black's knight can capture there. **gxf3** takes the same target while keeping the defense in place. A practice prompt follows directly from the move comparison: before recapturing, check which pieces or pawns each candidate would stop defending. In the bullet example, Maia ranks **Qb8** far outside its top three. I moved the queen away from c6's defense and allowed **Nxc6**. Here the model's most likely move gives a different lesson from my actual mistake.
""")

code(r"""
show_figure("figures/chess_cases.png")
cases = read_json(RESULTS / "cases.json")
selected_scores = pd.read_csv(RESULTS / "selected_test_risk.csv", dtype=TABLE_DTYPES).set_index("row_id")
for case in cases:
    print(f"{case['format'].title()} · {case['case']} · {case['game_url']}")
    print(f"  Chosen move rank {case['actual_rank']} from zero-shot Maia and {case['personalized_rank']} "
          f"from the personalized checkpoint ({case['personalized_actual_probability']:.2%} probability).")
    print(f"  Selected risk model predicted {selected_scores.loc[case['row_id'], 'risk']:.1%}.")
    print(f"  Played: {case['deep_actual']['pv_san']}  |  engine: {case['deep_best']['pv_san']}")
    print(f"  Deeper engine loss: {case['deep_loss']:.3f} expected points.")
    display(pd.DataFrame(case["zero_shot_top_three"])[
        ["rank", "move_san", "probability", "expected_score", "pv_san"]]
        .style.format({"probability": "{:.1%}", "expected_score": "{:.3f}"}))
    analog = case["training_analog"]
    if analog:
        print(f"  Training analogy: {analog['pv_san']} (lost defense of {analog['defended_square']}).")
""")

text(r"""
## 6 What my rated puzzle attempts say about pace

I reviewed all 25 rated attempts visible on Chess.com, including misses. The web history gives **My Time** and **Avg Time**. The phone screenshot gives **Target** and **My Time**. Target is Chess.com's suggested time based on my puzzle rating. It is a different reference from Avg Time. I match both displays by date, puzzle rating and the correct/required move counts, then verify the elapsed field after converting mobile `mm:ss` to seconds. [How Chess.com describes Target Time](https://support.chess.com/en/articles/8608686-how-do-puzzles-work-on-chess-com)

For each web attempt, I divide elapsed time by web average. A ratio below 1 means I used less time than the site's displayed average. A full solve requires every move to be correct. This uses the puzzle result itself, without making time part of the definition of success.
""")

code(r"""
from experiment.analyze_puzzle_history import load_attempts, summarize

history, mobile_web = load_attempts()
overview = summarize(history, mobile_web)
assert overview == read_json(RESULTS / "recent_puzzles_summary.json")
display(mobile_web.loc[mobile_web.puzzle_id.eq("5114090"),
                       ["puzzle_rating", "correct_moves", "required_moves",
                        "target_seconds", "my_seconds", "average_seconds"]])
display(pd.DataFrame({
    "At or below web average": overview["at_or_below_average"],
    "Above web average": overview["above_average"],
    "Above web average without the longest attempt": overview["above_average_without_longest"],
}).T)
show_figure("figures/recent_puzzle_timing.png", width=780)
""")

text(r"""
All 12 matched attempts agree on My Time and differ on the two reference times. The 1,987-rated puzzle took me 41 seconds, above my 24-second target and below the displayed 98-second average. Using the web average consistently, I solved 5 of 14 at or below it and 5 of 11 above it. A 19:14 partial attempt stays in the analysis. The sensitivity row shows the result without it.

These are benchmarks for ordinary practice. An incorrect first move can end a puzzle quickly. A harder puzzle or a longer solution can affect both time and accuracy. There is no assigned deadline or first-move timestamp in these rows.

### Randomized deadlines on fresh positions

Before I played, a script selected 24 existing Lichess puzzles, matched 12 pairs by tactical theme, side to move and puzzle rating, and randomly assigned one board in each pair to 6 seconds and one to 20. I played the moves. The original answers and the Stockfish search scored them afterward. The primary outcome is whether I played the first correct move by the deadline. I use the Lichess move and accept another immediate checkmate. The secondary score gives a timely legal move $1-\Delta$ for Stockfish loss $\Delta$ at 250,000 nodes. A timeout receives zero on both outcomes.
""")

code(r"""
study = read_json(RESULTS / "thinking_time.json")
deadlines = pd.DataFrame([
    {"seconds": int(seconds), "boards": row["n"], "correct": row["correct"],
     "timeouts": row["status_counts"].get("timeout", 0),
     "quality by deadline": row["mean_quality_by_deadline"],
     "median submitted seconds": row["median_elapsed_seconds_on_submitted_moves"]}
    for seconds, row in study["deadline"].items()
]).set_index("seconds")
display(deadlines.style.format({"quality by deadline": "{:.3f}", "median submitted seconds": "{:.2f}"}))
paired = pd.DataFrame({name: study[name] for name in ("correctness", "quality")}).T
display(paired[["pairs", "favors_long", "favors_short", "tied",
                "mean_difference_long_minus_short", "two_sided_sharp_null_p"]].style.format(precision=3))
themes = pd.DataFrame([
    {"theme": theme, "seconds": int(seconds), **row}
    for theme, schedules in study["themes"].items() for seconds, row in schedules.items()
])
display(themes.pivot(index="theme", columns="seconds", values=["correct", "timeouts"]))
adjusted = study["response_model"]["common_rating_adjusted_accuracy"]
display(pd.DataFrame.from_dict(adjusted, orient="index").style.format("{:.1%}"))
""")

text(r"""
Seven pairs favored 20 seconds for correctness and two favored 6 seconds. The other three tied. So the long-clock advantage in this session was $(7-2)/12=.417$, or 41.7 percentage points. The exact test enumerates all $2^{12}$ within-pair deadline swaps and gives $p=.180$ for accuracy and $p=.098$ for quality. The five short-clock timeouts are one visible way the deadline constrained performance. The effect sizes are large in this pilot and still uncertain.

Only four pairs represent each tactical theme. The penalized logistic model shows a positive adjusted estimate for pins even though the raw result is 2 of 4 under either clock. Its common deadline term and penalized interactions make the adjusted values descriptive. The next study uses both deadlines to assess practice gains separately.
 
### Extend the coach into practice

The practice prototype selects a motif, difficulty and deadline. For example, a fork exercise can use the cue “before recapturing, what did this piece defend?” Each block assigns four minutes for practice, plus separate assessments on unseen positions before and after. The reward is the change in Stockfish-scored quality on the assessment positions, averaged equally over both deadlines. This makes the exercise's feedback distinct from the evidence of improvement.

The policy starts with a rule informed by the weakness map and switches to a contextual bandit after four scored adaptive blocks. For logged feature vectors $x_i$ and rewards $r_i$, it solves $(I+\sum_i x_ix_i^\top)\theta=\sum_i x_i r_i$. The prediction for a possible action with features $x$ is $x^\top\theta$. The policy adds an uncertainty bonus and sometimes explores one of the 12 choices uniformly. Features include the current motif risk, recent assessment accuracy, previous exposure, difficulty and deadline.

A pair of practice blocks uses randomized adaptive-versus-fixed order and equal practice time. The cold-start plan shows the rule's first choice before any practice rewards were available.
""")

code(r"""
cold_start = read_json(RESULTS / "curriculum_cold_start.json")
action = cold_start["action"]
display(pd.DataFrame(cold_start["context"]).T.style.format(precision=3))
print(f"Rule selected {action['difficulty']} {action['theme']} exercises "
      f"with a {action['deadline']}-second deadline.")
print(f"Action probability {cold_start['action_propensity']:.1%}, "
      f"practice time {cold_start['practice_seconds']} seconds.")
print(f"Observed rewards at assignment: {cold_start['completed_reward_observations']}.")
""")

text(r"""
### Compare the assessments before and after practice

I finished both assessments in each pilot, with four full practice slots logged per block. Both fifth reviews were interrupted. The adaptive fork drill had higher follow-up accuracy at 20 seconds and lower accuracy at 6 seconds. Accuracy stayed the same at both deadlines after the fixed pin drill. The blocks used different positions and belonged to separate pairs. They supply no reward or adaptive-versus-fixed effect estimate. The revised practice page counts review time only while the tab is visible and resumes an unfinished review when the player comes back.

I then completed a pair of four-minute blocks. The adaptive policy explored one of its 12 options and drew easier forks with six seconds to try a move. The weakness-map rule ranked the same theme and difficulty highest, with a twenty-second solve clock. The fixed schedule assigned harder puzzles with a hanging piece and six seconds to move. The assessment measured both short and long deadlines each time. After adaptive practice I got two additional boards correct at six seconds. After fixed practice I got one fewer correct at six seconds and one more at twenty seconds, with lower mean elapsed time at both deadlines.

To compare the drills, we first find the change in average Stockfish quality within each block. In the first adaptive block, the gain of .502 at six seconds and zero at twenty seconds average to .251. In the fixed block, a drop of .332 and a gain of .333 nearly cancel. Subtracting the fixed gain from the adaptive gain gives about .251 in favor of the exploratory drill.

In the second pair, both arms changed little and the paired difference was about .001. The third pair started with fixed practice. After the adaptive drill I went from one of six to four of six correct. Move quality rose by .500, while it fell by .287 in the fixed block. In the fourth pair, quality rose by .167 after adaptive practice and fell by .333 after fixed practice. The four paired differences average .3845. The third pair accounts for about half of that difference, and I started that adaptive block with lower scores. With three boards per deadline, a few positions can change the estimate.
""")

code(r"""
pilots = [read_json(RESULTS / name)
          for name in ("curriculum_pilot.json", "curriculum_pilot_fixed.json")]
scored_blocks = [read_json(path) for path in sorted(RESULTS.glob("curriculum_block_*.json"))]
blocks = [*pilots, *scored_blocks]
assessment_rows = [
    {"Block": block["number"], "Practice": block["arm"], "Clock": f"{deadline} seconds", "Phase": phase,
     "Correct": f"{row['correct']}/{row['n']}",
     "Stockfish quality": row["quality"], "Timeouts": row["statuses"].get("timeout", 0),
     "Mean elapsed seconds (including deadline on misses)": row["elapsed_censored_seconds"]}
    for block in blocks
    for deadline, phases in block["scores_by_deadline"].items()
    for phase, row in phases.items()
]
display(pd.DataFrame(assessment_rows).style.format(precision=3))
for block in blocks:
    slots = block["practice_slots"]
    print(f"Block {block['number']} had {slots['fully_completed']}/{slots['scheduled']} "
          f"verified full slots. Mean quality change: {block['mean_quality_change']:+.4f}.")

practice_comparison = read_json(RESULTS / "curriculum_comparison.json")
paired = pd.DataFrame.from_dict(practice_comparison["deadline_adaptive_minus_fixed_gain"], orient="index")
paired.index.name = "Deadline (s)"
display(paired.rename(columns={
    "quality": "Difference in quality gains",
    "accuracy": "Difference in accuracy gains",
    "elapsed_censored_seconds": "Difference in elapsed-time changes (s)",
}).style.format(precision=3))
gap = practice_comparison["mean_adaptive_minus_fixed_gain"]
print(f"Mean adaptive minus fixed quality gain: {gap:+.4f}.")
pair_rows = []
for i, (assignment, difference) in enumerate(zip(
    practice_comparison["paired_assignments"], practice_comparison["pairwise_quality_gain_difference"], strict=True
), 1):
    adaptive = assignment["adaptive"]
    pair_rows.append({"Completed pair": i,
                      "Adaptive block": adaptive["block"],
                      "Fixed block": assignment["fixed"]["block"],
                      "Difference in quality gains": difference,
                      "Adaptive exercise drawn in exploration": adaptive["explored"]})
display(pd.DataFrame(pair_rows).style.format({"Difference in quality gains": "{:+.4f}"}))
""")


text(r"""
### When the practice policy starts learning

Each completed adaptive block supplies one reward. The initial rule and its exploration step provided four rewards. This cell reproduces the first fitted policy from the logged rewards and their feature rows. For example, each row starts with a constant 1, so the first diagonal entry of $A$ is $1+4=5$. The first entry of $b$ adds the four rewards. Each exercise's score combines its predicted gain and an uncertainty bonus. This is a snapshot of the fit after block 009. The assignment procedure uses the current assessment history when it issues a drill.
""")

code(r"""
progress = read_json(RESULTS / "curriculum_progress.json")
print(f"Completed adaptive rewards: {progress['adaptive_rewards']}/{progress['rewards_required_to_fit']} "
      f"needed for the first fit.")
print(f"Blocks scored under the learned policy: {progress['learned_decisions_scored']}.")
display(pd.DataFrame(progress["completed_adaptive_blocks"]).style.format({"reward": "{:+.3f}"}))

first_fit = read_json(RESULTS / "curriculum_first_bandit_fit.json")
x = np.array([row["features"] for row in first_fit["rewards"]])
rewards = np.array([row["reward"] for row in first_fit["rewards"]])
a = first_fit["ridge"] * np.eye(x.shape[1]) + x.T @ x
b = x.T @ rewards
weights = np.linalg.solve(a, b)
np.testing.assert_allclose(a, first_fit["precision"])
np.testing.assert_allclose(b, first_fit["target"])
np.testing.assert_allclose(weights, first_fit["coefficients"])
choices = []
for row in first_fit["actions"]:
    features = np.array(row["features"])
    mean = features @ weights
    bonus = first_fit["uncertainty_weight"] * np.sqrt(features @ np.linalg.solve(a, features))
    np.testing.assert_allclose([mean, bonus, mean + bonus],
                               [row["mean_gain"], row["uncertainty_bonus"], row["score"]])
    choices.append({**row["action"], "Predicted gain": mean, "Uncertainty bonus": bonus,
                    "Choice score": mean + bonus})
print(f"First fit used {len(rewards)} adaptive rewards, with A[0,0] = {a[0, 0]:.0f} and b[0] = {b[0]:.3f}.")
display(pd.DataFrame(choices).sort_values("Choice score", ascending=False).style.format(precision=3))
""")

text(r"""
## Reproduce the stages

Run All has already replayed the games, checked the labels and compared the fitted models. To repeat the training and engine searches, use the [full project folder](https://github.com/JamesOlaitan/CS156-ML-Repo/tree/main/pipeline_2) and its training environment. Set the opt-in below and provide a full Stockfish 19 executable. The Maia package checks its downloaded checkpoint against its published digest. An existing local copy can be used in the checkpoint directory configured by `maia_features.py`. The published engine and Maia models are external dependencies. The smaller predictive models are implemented in `manual_models.py`. For optional retraining, open the notebook from the project directory or its `notebooks` subdirectory.
""")

code(r"""
import os
import subprocess

RUN_REPRODUCTION = False
if RUN_REPRODUCTION:
    stockfish = Path(os.environ["STOCKFISH_EXECUTABLE"]).expanduser().resolve()
    if not stockfish.is_file():
        raise FileNotFoundError(stockfish)
    commands = [
        ["data_pipeline.py", "--engine", str(stockfish)],
        ["audit_data.py", "--engine", str(stockfish)],
        ["audit_data.py", "--tactical", "--engine", str(stockfish)],
        ["baselines.py"],
        ["maia_transfer.py", str(POSITIONS), "--device", "cpu"],
        ["evaluate_risk.py"],
        ["threshold_sensitivity.py"],
        ["model_walkthrough.py"],
        ["training_size_study.py"],
        ["sequence_risk.py"],
        ["graph_model.py"],
        ["risk_extension_study.py"],
        ["maia_move_evaluation.py"],
        ["coach_analysis.py", "--risk", str(RESULTS / "selected_test_risk.csv")],
        ["case_studies.py", "--engine", str(stockfish)],
        ["paper_figures.py"],
        ["tactical_figure.py"],
        ["experiment/analyze_puzzle_history.py"],
    ]
    for command in commands:
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
else:
    print("Analysis complete. I used the recorded games and saved predictions.")
""")


def main():
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
    )
    # Keep Jupyter from selecting a global Python when this script runs in the project environment.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    NotebookClient(notebook, timeout=900, kernel_name="python3",
                   resources={"metadata": {"path": str(OUT)}}).execute()
    nbformat.validate(notebook)
    destination = OUT / "second_pipeline.ipynb"
    nbformat.write(notebook, destination)
    print(destination)


if __name__ == "__main__":
    main()
