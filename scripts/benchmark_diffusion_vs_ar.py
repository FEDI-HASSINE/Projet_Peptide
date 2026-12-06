"""Réunit les agrégats disponibles en validation, sans charger de séquences."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from scripts.generate_week3 import wilson_interval

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
PROXIMITY = ("F_0.5", "F_0.7", "F_0.9")
GENERATION = ("taux_validite_brut", "taux_copies_exactes", "taux_prefixes", "unicite",
              "js_k3_vs_val", "longueur_moyenne", *PROXIMITY, "elapsed_s")
PROPERTIES = ("charge_moyenne", "pi_moyen", "gravy_moyen",
              "moment_hydrophobe_moyen", "boman_moyen")
REJECTIONS = ("rejets_manquante", "rejets_vide", "rejets_ambigues", "rejets_rares",
              "rejets_autres", "rejets_trop_courte", "rejets_trop_longue", "rejets_sans_eos")
ABLATION = ("nelbo_val_per_token", "taux_validite_brut", "taux_copies_exactes",
            "F_0.7", "F_0.9", "elapsed_s")
BUDGET = ("T", "schedule", "n_params", "epochs")
LAMBDAS = (0.0, 0.001, 0.01)


def _read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} : colonnes requises absentes {', '.join(sorted(missing))}")
        return list(reader)


def _number(row, key, *, minimum=0, maximum=math.inf):
    value = float(row[key])
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"Valeur invalide pour {key}.")
    return value


def _summary(values):
    return {"n": len(values), "mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) >= 2 else None}


def _interval(rate, n):
    hits = round(rate * n)
    if not math.isclose(rate, hits / n, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Proportion incompatible avec un échantillon de {n}.")
    return {"hits": hits, "n": n, "wilson_95": wilson_interval(hits, n)}


def read_generation_reference(directory, *, diffusion=False):
    """Agrège les CSV de validation avec une observation par modèle et graine."""
    loss_name = "nelbo_val_per_token" if diffusion else "val_ce_nats_per_token"
    loss_column = "nelbo_val_per_token" if diffusion else "val_loss"
    run_keys = ("model", "seed", "epoch", "config_sha256", loss_column)
    runs = _read_csv(directory / "runs.csv", run_keys if diffusion else (*run_keys, "val_pp"))
    required = ("model", "seed", "config_sha256", "n_attempts", "n_valid", *GENERATION)
    generation = _read_csv(directory / "generation_summary.csv",
                           (*required, "n_prox", "split") if diffusion else required)
    best = {}
    for row in runs:
        if diffusion and row.get("split") not in (None, "", "val"):
            raise ValueError("Les pertes S4 doivent provenir de la validation.")
        key = (row["model"], int(row["seed"]), row["config_sha256"])
        score, epoch = _number(row, loss_column), int(row["epoch"])
        candidate = {loss_name: score, "epoch": epoch}
        if not diffusion:
            candidate["val_pp"] = _number(row, "val_pp", minimum=1)
        if key not in best or (score, epoch) < (best[key][loss_name], best[key]["epoch"]):
            best[key] = candidate

    by_model = defaultdict(dict)
    for row in generation:
        model, seed = row["model"], int(row["seed"])
        if seed not in SEEDS or seed in by_model[model]:
            raise ValueError("Graine de génération inconnue ou dupliquée.")
        key = (model, seed, row["config_sha256"])
        if not key[2] or key not in best:
            raise ValueError(f"Point de validation de même configuration absent pour {model}, graine {seed}.")
        if diffusion and row["split"] != "val":
            raise ValueError("Le résumé de génération S4 doit porter la mention split=val.")
        metrics = {key: _number(row, key, maximum=math.inf if key in ("longueur_moyenne", "elapsed_s")
                                                else 1)
                   for key in GENERATION}
        metrics.update({key: _number(row, key, minimum=-math.inf)
                        for key in PROPERTIES if row.get(key) not in (None, "")})
        attempts, valid = int(row["n_attempts"]), int(row["n_valid"])
        if not 0 <= valid <= attempts or not attempts or not math.isclose(
            metrics["taux_validite_brut"], valid / attempts, rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError("Comptages de validité incohérents.")
        # Pour S3, le dénominateur est consigné dans PROVENANCE.md.
        n_prox = int(row["n_prox"]) if diffusion else 200
        if not 1 <= n_prox <= min(200, valid):
            raise ValueError("Effectif de proximité incompatible avec les sorties valides.")
        rejects = {key: int(row[key]) for key in REJECTIONS if row.get(key) not in (None, "")}
        if any(not 0 <= value <= attempts - valid for value in rejects.values()):
            raise ValueError("Compteur de rejet incompatible avec le nombre de tentatives.")
        by_model[model][seed] = {
            **metrics, **best[key], "n_valid": valid, "n_attempts": attempts,
            "config_sha256": row["config_sha256"],
            "n_occurrences_repeated": valid - round(valid * metrics["unicite"]),
            "rejections": rejects,
            "proximity_intervals": {key: _interval(metrics[key], n_prox) for key in PROXIMITY},
        }
    keys = (*GENERATION, *PROPERTIES, loss_name) if diffusion else (*GENERATION, loss_name, "val_pp")
    return {
        model: {
            "runs": dict(sorted(rows.items())),
            "statistics": {
                key: _summary([row[key] for row in rows.values() if key in row])
                for key in keys if any(key in row for row in rows.values())
            },
        }
        for model, rows in sorted(by_model.items())
    }


def read_ablation(path):
    """Lit le tableau T89 et forme des différences appariées sur validation."""
    required = ("transition", "lambda_ce", "seed", "nelbo_val_per_token",
                "n_params", "elapsed_s", "git_commit")
    rows = []
    seen = set()
    for raw in _read_csv(path, required):
        kind, seed, weight = raw["transition"], int(raw["seed"]), _number(raw, "lambda_ce")
        key = (kind, seed, weight)
        if kind not in ("absorbing", "uniform") or seed not in SEEDS or weight not in LAMBDAS:
            raise ValueError("Variante, graine ou λ hors protocole T89.")
        if key in seen or not raw["git_commit"].strip():
            raise ValueError("Doublon ou commit absent dans l'ablation T89.")
        seen.add(key)
        if raw.get("split") not in (None, "", "val"):
            raise ValueError("L'ablation T89 porte uniquement sur le split val.")
        row = {"transition": kind, "seed": seed, "lambda_ce": weight,
               "git_commit": raw["git_commit"], "split": raw.get("split") or None}
        for name in ("T", "n_params", "epochs", "batch_size"):
            row[name] = int(raw[name]) if raw.get(name) else None
            if row[name] is not None and row[name] <= 0:
                raise ValueError(f"Budget non positif pour {name}.")
        for name in ("schedule", "device", "config_sha256"):
            row[name] = raw.get(name) or None
        for name in ABLATION:
            if raw.get(name) not in (None, ""):
                maximum = math.inf if name in ("nelbo_val_per_token", "elapsed_s") else 1
                row[name] = _number(raw, name, maximum=maximum)
        n_prox = int(raw["n_prox"]) if raw.get("n_prox") else None
        if n_prox is not None and not 1 <= n_prox <= 200:
            raise ValueError("Effectif de proximité hors protocole T89.")
        row["proximity_intervals"] = {
            name: _interval(row[name], n_prox) for name in ("F_0.7", "F_0.9")
            if name in row and n_prox is not None
        }
        rows.append(row)

    rows.sort(key=lambda row: (row["seed"], row["transition"], row["lambda_ce"]))
    by_key = {(r["transition"], r["seed"], r["lambda_ce"]): r for r in rows}
    pairs = []
    for candidate in rows:
        kind, seed, weight = candidate["transition"], candidate["seed"], candidate["lambda_ce"]
        if kind == "absorbing" and weight == 0:
            continue
        control = by_key.get(("absorbing", seed, weight if kind == "uniform" else 0))
        comparison = ("uniforme − absorbante" if kind == "uniform" else "λ − λ=0")
        pair = {"comparison": comparison, "seed": seed, "lambda_ce": weight}
        if control is None:
            pair["status"] = "contrôle apparié absent"
        elif control["split"] != "val" or candidate["split"] != "val":
            pair["status"] = "split de validation à confirmer"
        elif any(control[key] is None or candidate[key] is None for key in BUDGET):
            pair["status"] = "budget incomplet"
        elif any(control[key] != candidate[key] for key in BUDGET) or any(
            control[key] and candidate[key] and control[key] != candidate[key]
            for key in ("batch_size", "device", "git_commit")
        ):
            pair["status"] = "budget ou provenance différents"
        else:
            pair["status"] = "apparié sur les champs disponibles"
            pair["differences"] = {
                name: candidate[name] - control[name] for name in ABLATION
                if name in candidate and name in control and (
                    not name.startswith("F_") or
                    candidate["proximity_intervals"].get(name, {}).get("n") ==
                    control["proximity_intervals"].get(name, {}).get("n") == 200
                )
            }
        pairs.append(pair)

    differences = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        for metric, value in pair.get("differences", {}).items():
            differences[pair["comparison"], pair["lambda_ce"]][metric].append(value)
    statistics_by_comparison = [
        {"comparison": comparison, "lambda_ce": weight,
         "statistics": {metric: _summary(values) for metric, values in metrics.items()}}
        for (comparison, weight), metrics in sorted(differences.items())
    ]
    return {"runs": rows, "pairs": pairs, "paired_statistics": statistics_by_comparison}


def plot_ablation(report, target):
    """Trace les écarts appariés par graine à partir des seules lignes vérifiées."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    usable = [pair for pair in report["pairs"] if pair.get("differences")]
    if not usable:
        raise ValueError("Aucun appariement exploitable pour la figure T89.")
    groups = sorted({(pair["comparison"], pair["lambda_ce"]) for pair in usable})
    figure = Figure(figsize=(12, 7), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)
    labels = [f"{comparison}\nλ = {weight:g}" for comparison, weight in groups]
    for axis, metric in zip(axes.flat, ABLATION, strict=True):
        for index, (comparison, weight) in enumerate(groups):
            for pair in usable:
                if (pair["comparison"], pair["lambda_ce"]) == (comparison, weight) and (
                    metric in pair["differences"]
                ):
                    axis.scatter(index, pair["differences"][metric], color="#17606b")
                    axis.annotate(str(pair["seed"]), (index, pair["differences"][metric]),
                                  xytext=(5, 3), textcoords="offset points", fontsize=8)
        axis.axhline(0, color="#555555", linewidth=0.8)
        axis.set_xticks(range(len(labels)), labels, rotation=15, fontsize=8)
        axis.set_title(metric)
    figure.suptitle("T89 — écarts appariés en validation (une observation par graine)")
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_figure(target, dpi=160)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", action="store_true", help="Régénère la figure T89 si l'ablation est disponible.")
    args = parser.parse_args(argv)
    directory = ROOT / "results"
    ablation_path = directory / "week4" / "ablation_qt.csv"
    week4 = directory / "week4"
    have_diffusion = all((week4 / file).is_file() for file in ("runs.csv", "generation_summary.csv"))
    report = {"ar": read_generation_reference(directory / "week3"),
              "diffusion": read_generation_reference(week4, diffusion=True) if have_diffusion else None,
              "t89": read_ablation(ablation_path) if ablation_path.is_file() else None}
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.figure:
        if report["t89"] is None:
            parser.error("results/week4/ablation_qt.csv est absent.")
        plot_ablation(report["t89"], directory / "week4" / "visuals" / "8_ablation_qt.png")


if __name__ == "__main__":
    main()
