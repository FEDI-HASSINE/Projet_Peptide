"""scripts/plot_week4_youssef.py -- Figures S4 generees uniquement depuis les CSV."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def plot_nelbo_curves(runs_csv: Path, out_png: Path) -> None:
    df = pd.read_csv(runs_csv)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for seed, grp in df.groupby("seed"):
        grp = grp.sort_values("epoch")
        ax.plot(grp["epoch"], grp["train_nelbo"], marker="o", linestyle="--", label=f"Train NELBO (seed {seed})")
        ax.plot(grp["epoch"], grp["nelbo_val_per_token"], marker="s", label=f"Val NELBO/tok (seed {seed})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("NELBO (nats / token valide)")
    ax.set_title("Courbe NELBO train / validation (D3PM absorbante)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[plot_week4_youssef] Figure -> {out_png}")


def plot_ablation_T(ablation_csv: Path, out_png: Path) -> None:
    df = pd.read_csv(ablation_csv)
    agg = (
        df.groupby("T", as_index=False)
        .agg(
            nelbo_mean=("nelbo_val_per_token", "mean"),
            nelbo_std=("nelbo_val_per_token", "std"),
            calls=("sampling_calls_per_seq", "first"),
        )
        .sort_values("T")
    )
    agg["nelbo_std"] = agg["nelbo_std"].fillna(0.0)
    fig, ax1 = plt.subplots(figsize=(7.0, 4.3))
    ax1.errorbar(
        agg["T"], agg["nelbo_mean"], yerr=agg["nelbo_std"],
        marker="o", capsize=4, color="#1f77b4",
        label="NELBO val / token (moyenne +/- ecart-type)",
    )
    ax1.set_xlabel("Nombre de pas de diffusion T")
    ax1.set_ylabel("NELBO val (nats / token)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_xticks(agg["T"].tolist())
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.bar(agg["T"], agg["calls"], width=4.0, alpha=0.25, color="#ff7f0e", label="Appels reseau / seq")
    ax2.set_ylabel("Appels reseau par sequence (= T)", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")

    plt.title("Ablation T sur validation : NELBO vs cout (appels reseau)")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[plot_week4_youssef] Figure -> {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Genere les figures S4 depuis les CSV.")
    parser.add_argument("--runs-csv", default="results/week4/control/runs.csv")
    parser.add_argument("--ablation-csv", default="results/week4/ablation_T.csv")
    parser.add_argument("--out-dir", default="results/week4/visuals")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if Path(args.runs_csv).exists():
        plot_nelbo_curves(Path(args.runs_csv), out_dir / "nelbo_train_val.png")
    if Path(args.ablation_csv).exists():
        plot_ablation_T(Path(args.ablation_csv), out_dir / "ablation_T.png")


if __name__ == "__main__":
    main()
