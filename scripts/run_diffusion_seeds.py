"""
scripts/run_diffusion_seeds.py -- Lance les 3 graines (42, 43, 44) de diffusion S4.

Usage :
    python -m scripts.run_diffusion_seeds --config configs/diffusion_masked.yaml
    python -m scripts.run_diffusion_seeds --config configs/diffusion_masked.yaml --seeds 43 44 --resume
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peplib.diffusion_train import train_diffusion


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = sum(values) / len(values)
    return math.sqrt(sum((x - mu) ** 2 for x in values) / (len(values) - 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lance les runs diffusion sur plusieurs graines.")
    parser.add_argument("--config", default="configs/diffusion_masked.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--results-dir", default="results/week4")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    t_total = time.perf_counter()

    for seed in args.seeds:
        print(f"\n{'=' * 60}")
        print(f"  DIFFUSION | seed={seed} | config={args.config}")
        print(f"{'=' * 60}")
        t0 = time.perf_counter()
        res = train_diffusion(
            config_path=args.config,
            seed=seed,
            resume=args.resume,
            max_epochs_override=args.max_epochs,
            max_rows_override=args.max_rows,
            results_dir_override=results_dir,
        )
        all_results.append({
            "model": res["model"],
            "seed": res["seed"],
            "T": res["T"],
            "schedule": res["schedule"],
            "transition": res["transition"],
            "lambda_ce": res["lambda_ce"],
            "n_params": res["n_params"],
            "best_nelbo_val_per_token": round(res["best_val_loss"], 6),
            "best_epoch": res["best_epoch"],
            "total_time_s": round(time.perf_counter() - t0, 2),
            "device": res["device"],
        })

    if all_results:
        detail_path = results_dir / "runs_detail.csv"
        with detail_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
            writer.writeheader()
            writer.writerows(all_results)

        vals = [r["best_nelbo_val_per_token"] for r in all_results if math.isfinite(r["best_nelbo_val_per_token"])]
        if vals:
            mu = sum(vals) / len(vals)
            sig = _std(vals)
            summary_path = results_dir / "runs_summary.csv"
            with summary_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["model", "transition", "T", "n_seeds", "nelbo_tok_mean", "nelbo_tok_std", "seeds"],
                )
                writer.writeheader()
                writer.writerow({
                    "model": "bidirectional",
                    "transition": all_results[0]["transition"],
                    "T": all_results[0]["T"],
                    "n_seeds": len(vals),
                    "nelbo_tok_mean": round(mu, 6),
                    "nelbo_tok_std": round(sig, 6),
                    "seeds": str([r["seed"] for r in all_results]),
                })
            print(f"\n[run_diffusion_seeds] nelbo_val_per_token = {mu:.4f} +/- {sig:.4f} (n={len(vals)})")

    print(f"[run_diffusion_seeds] Termine en {time.perf_counter() - t_total:.1f}s")


if __name__ == "__main__":
    main()
