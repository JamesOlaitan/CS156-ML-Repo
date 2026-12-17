"""Plot the saved model learning traces and the held-out ranking/score distinction."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results"
FIGURES = ROOT / "figures"


def learning_curves():
    logs = pd.read_csv(SOURCE / "baseline_history.csv")
    settings = json.loads((SOURCE / "baseline_models.json").read_text())
    selected = [row for row in settings["models"]
                if row["training_scope"] == "pooled" and row["model"] != "Context-only XGBoost"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.3), sharey=True)
    for axis, row in zip(axes, selected):
        model, candidate = row["model"], row["candidate"]
        points = logs.loc[logs.model.eq(model) & logs.training_scope.eq("pooled")
                          & logs.candidate.eq(candidate)].sort_values("step")
        axis.plot(points.step, points.train_ap, color="#436d91", lw=1.5, label="Training, pooled rows")
        axis.plot(points.step, points.validation_ap, color="#a04f32", lw=1.6, label="Validation, format mean")
        axis.axvline(row["step"], color="#405954", lw=1, ls="--", label="Selected checkpoint")
        axis.set_title("Boosted trees" if model == "XGBoost" else model, loc="left")
        axis.set_xlabel("Trees added" if model == "XGBoost" else "Epoch")
        axis.grid(axis="y", alpha=.16)
        axis.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Average precision")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", fontsize=9)
    fig.subplots_adjust(left=.075, right=.985, bottom=.2, top=.78, wspace=.18)
    fig.savefig(FIGURES / "learning_curves.png", dpi=200)
    plt.close(fig)


def transfer_diagnostic():
    file = SOURCE / "baseline_predictions.csv.gz"
    data = pd.read_csv(file)
    rapid = data.loc[data.model.eq("Fully connected") & data.training_scope.eq("rapid") & data.split.eq("test")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.9, 3.25), sharex=True, sharey=True)
    color = {"bullet":"#2b5f57", "rapid":"#a95032"}
    bins = np.linspace(0, 1, 21)
    for axis, fmt in zip((left,right), ("bullet","rapid")):
        group = rapid.loc[rapid.format.eq(fmt)]
        probabilities = group.probability.to_numpy()
        rate = group.substantial_mistake.mean()
        axis.hist(probabilities, bins=bins, color=color[fmt], alpha=.66,
                  weights=np.ones(len(group))/len(group))
        axis.axvline(rate, color="#262e33", lw=1.5, ls="--", label="Observed rate")
        axis.axvline(probabilities.mean(), color="#262e33", lw=1.5, label="Mean prediction")
        axis.set(title=f"Tested on {fmt.title()}", xlim=(0,1), xlabel="Predicted mistake probability")
        axis.grid(axis="y", alpha=.16)
        axis.spines[["top","right"]].set_visible(False)
    left.set_ylabel("Fraction of positions")
    handles, labels = right.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center", fontsize=9)
    fig.subplots_adjust(left=.09, right=.965, bottom=.2, top=.78, wspace=.13)
    fig.savefig(FIGURES / "rapid_to_bullet.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    learning_curves()
    transfer_diagnostic()
