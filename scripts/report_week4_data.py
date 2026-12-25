"""Reproduire la figure synthétique T72 et la référence agrégée T83."""
import csv
import io
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import binomtest

from scripts.check_week4_artifacts import verify_splits
from scripts.fix_visuals import build_loss_figure, load_runs


ROOT = Path(__file__).resolve().parents[1]
WEEK4 = ROOT / "results/week4"
SOURCE = "3f40533560f3b9f3f46a3693f714360c1d4836e2"


def validation_reference():
    verify_splits(ROOT)
    historical_train = subprocess.check_output(
        ["git", "show", f"{SOURCE}:data/splits/train_v02.csv"], cwd=ROOT
    )
    if historical_train != (ROOT / "data/splits/train_v02.csv").read_bytes():
        raise ValueError("Train historique incompatible avec le train v02")
    # Cet instantané S2 conserve le détail du split par familles.
    raw = subprocess.check_output(
        ["git", "show", f"{SOURCE}:results/week2/fuite.csv"], cwd=ROOT
    )
    detail = pd.read_csv(io.BytesIO(raw)).query("split == 'clusters'")
    val = pd.read_csv(ROOT / "data/splits/val_v02.csv", usecols=["sequence"])
    if len(val) != len(detail) or set(val.sequence) != set(detail.sequence):
        raise ValueError("Référence historique incompatible avec la validation v02")
    val = val.merge(detail[["sequence", "best_min"]], validate="one_to_one")
    if not val.best_min.between(0, 1).all():
        raise ValueError("Score historique hors domaine")
    flags = pd.read_csv(ROOT / "data/processed/toxin_flags_v02.csv",
                        usecols=["sequence", "toxicity_status"])
    allowed = flags.toxicity_status.eq("not_flagged_by_uniprot").groupby(flags.sequence).all()
    scores = val.loc[val.sequence.isin(allowed.index[allowed]), "best_min"]
    n = len(scores)
    hits = int(scores.ge(0.90).sum())
    ci = binomtest(hits, n).proportion_ci(method="wilson") if n else None
    with (WEEK4 / "validation_reference.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["reference", "metric", "threshold", "n_eligible", "n_excluded",
                         "hits", "fraction", "wilson95_low", "wilson95_high"])
        writer.writerow(["val_v02/train_v02", "best_min", 0.90, n, len(val) - n,
                         hits, hits / n if n else None, ci.low if ci else None, ci.high if ci else None])


def masking_figure():
    rows = pd.read_csv(WEEK4 / "masking_control.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.plot(rows.t, 1 - rows.expected, label="Fraction conservée théorique")
    ax.plot(rows.t, rows.expected, color="#18486b", label="Masquage théorique")
    ax.scatter(rows.t, rows.frequency, s=12, color="#bc5226", label="Masquage observé")
    ax.set(xlabel="Étape de diffusion", ylabel="Fraction des positions",
           title="Masquage synthétique · 100 000 positions par étape")
    ax.legend()
    target = WEEK4 / "visuals/1_schedule_masquage.png"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    validation_reference()
    masking_figure()
    build_loss_figure(load_runs(), WEEK4 / "visuals/courbes_s3_validation.png")
