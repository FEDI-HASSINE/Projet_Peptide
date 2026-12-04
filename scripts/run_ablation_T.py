"""scripts/run_ablation_T.py -- Ablation T in {10, 25, 50, 100} sur validation uniquement."""
from __future__ import annotations

import argparse
import csv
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
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", default="results/week4/ablation_T.csv")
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
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[run_ablation_T] Sauvegarde -> {out_path}")


if __name__ == "__main__":
    main()
