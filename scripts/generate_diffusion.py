"""scripts/generate_diffusion.py -- Echantillonnage ancestral depuis un checkpoint (T78)."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peplib.config import load_diffusion_config
from peplib.diffusion_sampling import load_model_from_checkpoint, sample_diffusion_with_stats
from peplib.traceability import config_sha256, git_commit, sha256_file, utc_timestamp


def main() -> None:
    parser = argparse.ArgumentParser(description="Genere des peptides par diffusion ancestrale.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_diffusion_config(args.config)
    ckpt_dir = Path(cfg["train"]["checkpoints_dir"]) / f"seed_{args.seed}"
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (ckpt_dir / "best.pt")

    model, _ = load_model_from_checkpoint(ckpt_path, device=args.device)
    T = int(cfg["diffusion"]["T"])
    transition = str(cfg["diffusion"]["transition"])
    max_len = int(cfg["model"]["max_len"])

    stats = sample_diffusion_with_stats(
        model=model,
        n_samples=args.n,
        T=T,
        max_len=max_len,
        seed=args.seed,
        temperature=args.temperature,
        transition=transition,
    )

    out_path = Path(args.out) if args.out else Path("results/week4") / f"generated_seed_{args.seed}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["index", "sequence", "valid", "seed", "T", "transition", "checkpoint_sha256", "config_sha256", "git_commit", "utc_time"],
        )
        writer.writeheader()
        ckpt_hash = sha256_file(ckpt_path)
        cfg_hash = config_sha256(cfg)
        commit = git_commit()
        now = utc_timestamp()
        valid_set = set(stats["sequences"])
        for idx, seq in enumerate(stats["all_decoded"]):
            writer.writerow({
                "index": idx,
                "sequence": seq,
                "valid": int(bool(seq) and seq in valid_set),
                "seed": args.seed,
                "T": T,
                "transition": transition,
                "checkpoint_sha256": ckpt_hash,
                "config_sha256": cfg_hash,
                "git_commit": commit,
                "utc_time": now,
            })

    print(
        f"[generate_diffusion] n={args.n} | valides={stats['n_valid']} "
        f"({stats['taux_validite_brut']:.2%}) | passes={stats['n_forward_calls']} -> {out_path}"
    )


if __name__ == "__main__":
    main()
