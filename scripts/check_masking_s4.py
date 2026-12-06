"""Contrôle T72 sur des identifiants jouets. CSV sur stdout."""
import argparse
import csv
from pathlib import Path
import sys

from scipy.stats import binom
import torch

from peplib.diffusion_data import mask_batch


def measurements():
    steps, trials = 50, 100_000
    generator = torch.Generator().manual_seed(42)
    # Résidus canoniques (0-19) : jamais PAD (20), BOS (21) ni MASK (23)
    x0 = torch.randint(0, 20, (2000, 50), generator=generator, dtype=torch.long)
    for t in range(1, steps + 1):
        p = t / steps   # 1 - alpha_t = t/T, probabilite de masquage (schedule lineaire T70)
        _, mask, _ = mask_batch(x0, t, generator, T=steps)
        hits = int(mask.sum())
        # Intervalle prédictif binomial bilatéral, Bonferroni sur les 50 pas.
        low, high = binom.interval(1 - 0.05 / steps, trials, p)
        yield dict(t=t, trials=trials, hits=hits, frequency=hits / trials,
                   expected=p, low=int(low), high=int(high), passed=int(low) <= hits <= int(high))


def write_rows(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="CSV UTF-8 avec fins de ligne LF")
    args = parser.parse_args()
    rows = list(measurements())
    if args.output is None:
        write_rows(sys.stdout, rows)
    else:
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            write_rows(stream, rows)
    sys.exit(int(not all(row["passed"] for row in rows)))
