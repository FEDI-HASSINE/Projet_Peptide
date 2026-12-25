"""scripts/verify_cpu_repro.py -- Reproduction bit-a-bit CPU sur une config courte (Dimanche)."""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peplib.diffusion_train import train_diffusion
from peplib.traceability import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifie la reproductibilite bit-a-bit CPU.")
    parser.add_argument("--config", default="configs/diffusion_control.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=2)
    parser.add_argument("--max-rows", type=int, default=512)
    parser.add_argument("--out", default="results/week4/cpu_repro_check.csv")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        res_a = train_diffusion(
            config_path=args.config,
            seed=args.seed,
            max_epochs_override=args.max_epochs,
            max_rows_override=args.max_rows,
            results_dir_override=tmp_path / "res_a",
            checkpoints_dir_override=tmp_path / "ckpt_a",
        )
        res_b = train_diffusion(
            config_path=args.config,
            seed=args.seed,
            max_epochs_override=args.max_epochs,
            max_rows_override=args.max_rows,
            results_dir_override=tmp_path / "res_b",
            checkpoints_dir_override=tmp_path / "ckpt_b",
        )

        ckpt_a = torch.load(tmp_path / "ckpt_a" / f"seed_{args.seed}" / "best.pt", map_location="cpu", weights_only=False)
        ckpt_b = torch.load(tmp_path / "ckpt_b" / f"seed_{args.seed}" / "best.pt", map_location="cpu", weights_only=False)
        max_weight_diff = max(
            (ckpt_a["model_state"][k] - ckpt_b["model_state"][k]).abs().max().item()
            for k in ckpt_a["model_state"]
        )

        rows = []
        all_match = True
        for ha, hb in zip(res_a["history"], res_b["history"]):
            diff_train = abs(ha["train_loss"] - hb["train_loss"])
            diff_nelbo = abs(ha["nelbo_val_per_token"] - hb["nelbo_val_per_token"])
            identical = (diff_train == 0.0 and diff_nelbo == 0.0 and max_weight_diff == 0.0)
            all_match = all_match and identical
            rows.append({
                "seed": args.seed,
                "epoch": ha["epoch"],
                "max_rows": args.max_rows,
                "run_a_train_loss": ha["train_loss"],
                "run_b_train_loss": hb["train_loss"],
                "run_a_nelbo_val_per_token": ha["nelbo_val_per_token"],
                "run_b_nelbo_val_per_token": hb["nelbo_val_per_token"],
                "max_weight_diff": max_weight_diff,
                "bit_identical": identical,
            })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if not all_match:
        raise RuntimeError(f"Echec reproductibilite bit-a-bit CPU (max_weight_diff={max_weight_diff})")
    print(f"[verify_cpu_repro] OK -- 2 runs bit-a-bit identiques (diff=0.0) -> {out_path}")


if __name__ == "__main__":
    main()
