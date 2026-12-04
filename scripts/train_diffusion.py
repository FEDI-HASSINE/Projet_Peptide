"""scripts/train_diffusion.py -- Point d'entree CLI pour l'entrainement diffusion (T76 / S4)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peplib.diffusion_train import train_diffusion


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraine le modele de diffusion D3PM.")
    parser.add_argument("--config", required=True, help="Chemin du YAML de configuration.")
    parser.add_argument("--seed", type=int, default=42, help="Graine d'entrainement.")
    parser.add_argument("--resume", action="store_true", help="Reprendre depuis le dernier checkpoint.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Surcharge du nombre maximal d'epoques.")
    parser.add_argument("--max-rows", type=int, default=None, help="Limiter le nombre de lignes (debug/CPU court).")
    args = parser.parse_args()

    result = train_diffusion(
        config_path=args.config,
        seed=args.seed,
        resume=args.resume,
        max_epochs_override=args.max_epochs,
        max_rows_override=args.max_rows,
    )
    print("Resultat :", {k: v for k, v in result.items() if k != "history"})


if __name__ == "__main__":
    main()
