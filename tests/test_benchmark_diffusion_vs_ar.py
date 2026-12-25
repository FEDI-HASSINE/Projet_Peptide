import csv

import pytest

from scripts.benchmark_diffusion_vs_ar import (
    GENERATION, ROOT, plot_ablation, read_ablation, read_generation_reference,
)


def _write(path, rows):
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_historical_ar_validation_uses_best_epoch_and_three_independent_seeds():
    report = read_generation_reference(ROOT / "results" / "week3")
    lstm = report["lstm"]
    assert sorted(lstm["runs"]) == [42, 43, 44]
    assert lstm["statistics"]["val_pp"]["mean"] == pytest.approx(15.3473, abs=1e-4)
    assert lstm["statistics"]["F_0.7"]["sd"] == pytest.approx(0.01)
    interval = lstm["runs"][42]["proximity_intervals"]["F_0.7"]
    assert interval["hits"] == 11
    assert interval["wilson_95"][0] < 11 / 200 < interval["wilson_95"][1]


def test_diffusion_summary_reports_nelbo_without_perplexity_and_checks_configuration(tmp_path):
    run = {"model": "diff", "seed": 42, "epoch": 1, "config_sha256": "a",
           "nelbo_val_per_token": 2.7}
    generated = {**dict.fromkeys(GENERATION, 0), "taux_validite_brut": 1, "model": "diff",
                 "seed": 42, "n_attempts": 1000, "n_valid": 1000, "n_prox": 200,
                 "config_sha256": "a", "split": "val", "charge_moyenne": -0.2}
    _write(tmp_path / "runs.csv", [run, {**run, "epoch": 2, "nelbo_val_per_token": 2.6}])
    _write(tmp_path / "generation_summary.csv", [generated])
    report = read_generation_reference(tmp_path, diffusion=True)["diff"]
    assert report["statistics"]["nelbo_val_per_token"] == {"n": 1, "mean": 2.6, "sd": None}
    assert report["runs"][42]["charge_moyenne"] == -0.2
    assert "val_pp" not in report["statistics"]

    _write(tmp_path / "generation_summary.csv", [{**generated, "config_sha256": "b"}])
    with pytest.raises(ValueError, match="même configuration"):
        read_generation_reference(tmp_path, diffusion=True)


def test_t89_paired_differences_and_single_seed_lambda(tmp_path):
    path = tmp_path / "ablation_qt.csv"
    common = {"T": 50, "schedule": "linear", "n_params": 10, "epochs": 2, "split": "val",
              "elapsed_s": 8, "git_commit": "abc", "n_prox": 200, "F_0.7": 0.05}
    runs = [
        {**common, "transition": kind, "seed": seed, "lambda_ce": weight, "nelbo_val_per_token": loss}
        for kind, seed, weight, loss in [
            ("absorbing", 42, 0, 1.0), ("uniform", 42, 0, 1.2),
            ("absorbing", 43, 0, 1.1), ("uniform", 43, 0, 1.5),
            ("absorbing", 42, 0.001, 0.9),
        ]
    ]
    _write(path, runs)
    report = read_ablation(path)
    stats = {r["comparison"]: r["statistics"]["nelbo_val_per_token"]
             for r in report["paired_statistics"]}
    assert stats["uniforme − absorbante"] == pytest.approx(
        {"n": 2, "mean": 0.3, "sd": 2 ** 0.5 / 10}
    )
    assert stats["λ − λ=0"]["n"] == 1
    assert stats["λ − λ=0"]["sd"] is None
    assert report["runs"][0]["proximity_intervals"]["F_0.7"]["hits"] == 10
    figure = tmp_path / "8_ablation_qt.png"
    plot_ablation(report, figure)
    assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("changes, expected", [
    ({"T": 25}, "budget ou provenance différents"),
    ({"epochs": ""}, "budget incomplet"),
    ({"seed": 43}, "contrôle apparié absent"),
    ({"split": ""}, "split de validation à confirmer"),
])
def test_t89_does_not_compare_incompatible_runs(tmp_path, changes, expected):
    path = tmp_path / "ablation_qt.csv"
    control = {"transition": "absorbing", "lambda_ce": 0.001, "seed": 42,
               "nelbo_val_per_token": 1.0, "n_params": 10, "elapsed_s": 8,
               "git_commit": "abc", "T": 50, "schedule": "linear", "epochs": 5, "split": "val"}
    _write(path, [control, {**control, "transition": "uniform", **changes}])
    uniform = next(pair for pair in read_ablation(path)["pairs"]
                   if pair["comparison"] == "uniforme − absorbante")
    assert uniform["status"] == expected
    assert "differences" not in uniform


def test_t89_rejects_non_validation_claim(tmp_path):
    path = tmp_path / "ablation_qt.csv"
    _write(path, [{"transition": "absorbing", "lambda_ce": 0.001, "seed": 42,
                   "nelbo_val_per_token": 1.0, "n_params": 10, "elapsed_s": 8,
                   "git_commit": "abc", "split": "test"}])
    with pytest.raises(ValueError, match="uniquement"):
        read_ablation(path)
