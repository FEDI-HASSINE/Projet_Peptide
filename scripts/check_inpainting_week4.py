"""Contrôle T80 sur des traces artificielles à symboles abstraits."""

import argparse
import csv
from itertools import islice, product
from pathlib import Path

from peplib.inpainting import validate_fixed_positions

ROOT = Path(__file__).resolve().parents[1]
COUNT = 200
FIXED = {0: "carré", 5: "cercle"}
MASK, EOS = "?", "|"


def synthetic_traces():
    """Construit 200 traces déterministes pour exercer les invariants à trois étapes."""
    initial = [FIXED.get(position, MASK) for position in range(11)]
    for case in islice(product(("rouge", "bleu"), repeat=8), COUNT):
        final = [FIXED[0], *case[:4], FIXED[5], *case[4:], EOS]
        yield initial, [*final[:4], *initial[4:]], final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Écrit le CSV et le graphique synthétiques.")
    args = parser.parse_args(argv)
    count = 0
    for trace in synthetic_traces():
        validate_fixed_positions(trace, FIXED, mask_token=MASK, eos_token=EOS)
        count += 1
    print(f"T80 synthétique : {count}/{COUNT} traces conformes, {len(FIXED)} positions fixées.")
    if not args.write:
        return

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    directory = ROOT / "results" / "week4"
    csv_path = directory / "inpainting_synthetique.csv"
    png_path = directory / "inpainting_synthetique.png"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("phase", "positions_conservees", "positions_controlees"))
        for phase in ("Canevas initial", "Étape intermédiaire", "Sortie décodée"):
            writer.writerow((phase, count * len(FIXED), count * len(FIXED)))

    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fractions = [int(row["positions_conservees"]) / int(row["positions_controlees"]) for row in rows]
    figure = Figure(figsize=(7, 3.6), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axis = figure.subplots()
    bars = axis.bar([row["phase"] for row in rows], fractions, color="#17606b", width=0.6)
    axis.bar_label(bars, labels=[f"{value:.0%}" for value in fractions], padding=4)
    axis.set_ylim(0, 1.18)
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    axis.set_ylabel("Positions conservées")
    axis.set_title(f"Conservation sur {count} traces synthétiques")
    canvas.print_figure(png_path, dpi=160)


if __name__ == "__main__":
    main()
