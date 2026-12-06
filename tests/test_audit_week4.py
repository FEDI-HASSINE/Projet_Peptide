import pandas as pd
import pytest
import torch
import yaml

from peplib.audit_week4 import memorization_report
from peplib.block_budget import count_block_passes
from peplib.fuite import candidats_val_train
from peplib.traceability import checkpoint_manifest, config_sha256
from scripts.check_week4_artifacts import verify_checkpoints, verify_runs


def test_audit_aggregate_only():
    flags = pd.DataFrame({"sequence": ["A", "C", "C", "D"],
                          "toxicity_status": ["not_flagged_by_uniprot", "not_flagged_by_uniprot",
                                              "flagged", "unknown"]})
    records = pd.DataFrame({"sequence": ["A", "C", "D", "E"], "toxin_flag": False})
    result = memorization_report(records, ["A"], flags)
    assert (result["n_eligible"], result["n_excluded"], result["fraction_ge_90"]) == (1, 3, 1)
    assert result["identity_deciles"] == [0] * 10 + [1]
    assert result["wilson_95"][0] < 1
    assert memorization_report(records.iloc[1:], ["A"], flags)["fraction_ge_90"] is None
    assert memorization_report(records.iloc[:1], ["CA"], flags)["identity_deciles"][-1] == 1
    records.loc[1] = ["A", True]
    assert memorization_report(records, ["A"], flags)["n_eligible"] == 0


def test_prefilter_recovers_high_identity_pairs():
    """Le prefiltre k-mers retrouve 100 % des paires d'identite > 0,90."""
    import random
    random.seed(7)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    generated = []
    train = []
    for _ in range(50):
        s = "".join(random.choice(alphabet) for _ in range(30))
        t_list = list(s)
        pos = random.randrange(30)
        other = random.choice([a for a in alphabet if a != s[pos]])
        t_list[pos] = other
        generated.append(s)
        train.append("".join(t_list))
    candidates = candidats_val_train(generated, train, tau=0.70, k=3)
    for i in range(50):
        assert (i, i) in candidates, f"paire {i} manquee par le prefiltre"


def test_missing_annotation_or_flag_yields_only_empty_aggregates():
    records = pd.DataFrame({"sequence": ["A", "C"], "toxin_flag": [None, False]})
    registry = pd.DataFrame({"sequence": ["A"], "toxicity_status": ["not_flagged_by_uniprot"]})
    report = memorization_report(records, ["A"], registry)
    assert report == {"n_eligible": 0, "n_excluded": 2, "n_ge_90": 0,
                      "fraction_ge_90": None, "wilson_95": None, "identity_deciles": [0] * 11}


@pytest.mark.parametrize("k", [5, 10, 25, 50])
def test_measured_calls(k):
    toy = torch.nn.Identity()
    with count_block_passes(toy, k) as budget:
        for _ in range(3):
            toy(torch.tensor([100]))
    toy(torch.tensor([100]))
    assert budget.result() == {"method": "blocks_approximate", "K": k,
                               "forward_calls_per_batch": 3}


def test_hashes(tmp_path):
    config = {"toy": 1}
    config_path = tmp_path / "toy.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    expected_hash = config_sha256(config)

    # 3 graines : autorise
    runs = pd.DataFrame({"seed": [42, 43, 44], "epoch": 1, "T": 50, "schedule": "linear",
                         "nelbo_val": 1.0, "n_params": 2, "elapsed_s": 1.0,
                         "git_commit": "toy", "config_sha256": expected_hash})
    verify_runs(runs, config_path)

    # 1 graine : autorise (repli documente)
    runs1 = runs.iloc[:1].copy()
    verify_runs(runs1, config_path)
    assert len(runs1) == 1

    # 2 graines : autorise (repli documente)
    runs2 = runs.iloc[:2].copy()
    verify_runs(runs2, config_path)
    assert len(runs2) == 2

    # graine interdite : refuse
    runs_bad = runs.copy()
    runs_bad.loc[0, "seed"] = 99
    with pytest.raises(ValueError, match="Graines"):
        verify_runs(runs_bad, config_path)

    # hash de configuration different : refuse
    runs_wrong = runs.copy()
    runs_wrong.loc[0, "config_sha256"] = "wrong"
    with pytest.raises(ValueError):
        verify_runs(runs_wrong, config_path)

    checkpoint = tmp_path / "toy.pt"
    checkpoint.write_bytes(b"toy")
    manifest = tmp_path / "manifest.csv"
    checkpoint_manifest(tmp_path).to_csv(manifest, index=False)
    verify_checkpoints(manifest, tmp_path)
    checkpoint.write_bytes(b"bad")
    with pytest.raises(ValueError):
        verify_checkpoints(manifest, tmp_path)
