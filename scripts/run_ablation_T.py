"""scripts/run_ablation_T.py -- Ablation T in {10, 25, 50, 100} sur validation uniquement."""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peplib.diffusion_sampling import ablation_T_detailed, load_model_from_checkpoint
from peplib.diffusion_train import DiffusionPeptideDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation T sur validation uniquement.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--val-csv", default="data/splits/val_v02.csv")
    parser.add_argument("--T-values", type=int, nargs="+", default=[10, 25, 50, 100])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Graines des repetitions MC par T (defaut : la seule graine --seed).",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", default="results/week4/ablation_T.csv")
    parser.add_argument("--summary-out", default=None)
    args = parser.parse_args()

    model, cfg = load_model_from_checkpoint(args.checkpoint, device="cpu")
    transition = str(cfg.get("diffusion", {}).get("transition", "absorbing"))
    max_len = int(cfg.get("model", {}).get("max_len", 51))

    val_ds = DiffusionPeptideDataset(args.val_csv, pad_to=max_len)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    rows = ablation_T_detailed(
        model=model,
        val_loader=val_loader,
        T_values=args.T_values,
        seed=args.seed,
        transition=transition,
        seeds=args.seeds,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[run_ablation_T] Sauvegarde -> {out_path}")

    if args.summary_out:
        summary_rows = []
        for T_val in sorted({int(r["T"]) for r in rows}):
            vals = [float(r["nelbo_val_per_token"]) for r in rows if int(r["T"]) == T_val]
            seqs = [float(r["nelbo_val"]) for r in rows if int(r["T"]) == T_val]
            seeds = [int(r["seed"]) for r in rows if int(r["T"]) == T_val]
            n = len(vals)
            mean_tok = sum(vals) / n
            mean_seq = sum(seqs) / n
            std_tok = math.sqrt(sum((v - mean_tok) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
            std_seq = math.sqrt(sum((v - mean_seq) ** 2 for v in seqs) / (n - 1)) if n > 1 else 0.0
            summary_rows.append({
                "T": T_val,
                "n_repetitions": n,
                "seeds": " ".join(str(s) for s in seeds),
                "nelbo_val_per_token_mean": round(mean_tok, 6),
                "nelbo_val_per_token_std": round(std_tok, 6),
                "nelbo_val_mean": round(mean_seq, 6),
                "nelbo_val_std": round(std_seq, 6),
            })
        summary_path = Path(args.summary_out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"[run_ablation_T] Synthese -> {summary_path}")


if __name__ == "__main__":
    main()
