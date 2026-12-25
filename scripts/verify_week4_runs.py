"""scripts/verify_week4_runs.py -- Verification des runs, NELBO finales et manifeste SHA-256 (Lundi)."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peplib.traceability import checkpoint_manifest
from scripts.check_week4_artifacts import verify_checkpoints, verify_runs


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = sum(values) / len(values)
    return math.sqrt(sum((x - mu) ** 2 for x in values) / (len(values) - 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifie runs.csv et genere checkpoints_sha256.csv.")
    parser.add_argument("--runs-csv", default="results/week4/control/runs.csv")
    parser.add_argument("--config", default="configs/diffusion_control.yaml")
    parser.add_argument("--checkpoints-dir", default="checkpoints/diffusion_control")
    parser.add_argument("--manifest-out", default="results/week4/checkpoints_sha256.csv")
    args = parser.parse_args()

    runs_path = Path(args.runs_csv)
    if not runs_path.exists():
        raise FileNotFoundError(f"Fichier runs.csv absent : {runs_path}")

    runs = pd.read_csv(runs_path)
    verify_runs(runs, args.config)

    best_per_seed = runs.loc[runs.groupby("seed")["nelbo_val_per_token"].idxmin()].sort_values("seed")
    vals = best_per_seed["nelbo_val_per_token"].tolist()
    mu = sum(vals) / len(vals)
    sig = _std(vals)

    print(f"[verify_week4_runs] runs.csv valide ({len(runs)} lignes, {len(vals)} graine(s))")
    for _, row in best_per_seed.iterrows():
        print(
            f"  seed={int(row['seed'])} | best_epoch={int(row['epoch'])} | "
            f"nelbo_val_per_token={row['nelbo_val_per_token']:.6f} | "
            f"nelbo_val={row['nelbo_val']:.6f}"
        )
    print(f"  Agregation (ddof=1, n={len(vals)}): {mu:.6f} +/- {sig:.6f}")

    manifest_df = checkpoint_manifest(args.checkpoints_dir)
    if manifest_df.empty:
        raise RuntimeError(f"Aucun checkpoint trouve dans {args.checkpoints_dir}")

    manifest_out = Path(args.manifest_out)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(manifest_out, index=False, lineterminator="\n")
    verify_checkpoints(manifest_out, args.checkpoints_dir)
    print(f"[verify_week4_runs] Manifeste verifie ({len(manifest_df)} fichiers) -> {manifest_out}")


if __name__ == "__main__":
    main()
