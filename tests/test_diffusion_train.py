"""
tests/test_diffusion_train.py -- Tests de validation pour T76 & T81.

Verifie :
  1. Validation stricte de configs (cles inconnues / manquantes rejetees).
  2. Perte hybride : lambda=0 coincide avec NELBO pur a 1e-12 ;
     lambda>0 fait baisser la CE d'entrainement sans diverger le NELBO.
  3. Invariance au padding et exclusion stricte de PAD et BOS.
  4. Sur-apprentissage d'un mini-batch (NELBO -> proche de 0).
  5. Reproductibilite bit-a-bit sur CPU (2 runs identiques).
  6. Reprise (--resume) : best_epoch correctement restaure et trajectoire identique.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from peplib.config import load_diffusion_config
from peplib.diffusion import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    V_DIFF,
    build_Qbar_matrices,
    build_Qt_matrices,
    compute_weights,
    linear_schedule,
)
from peplib.diffusion_train import compute_hybrid_loss, train_diffusion
from peplib.models.bidirectional import BidirectionalTransformer
from peplib.seed import set_seed
from scripts.check_week4_artifacts import verify_runs


# ---------------------------------------------------------------------------
# 1. Configs (T81)
# ---------------------------------------------------------------------------

class TestDiffusionConfig:
    @pytest.mark.parametrize(
        "cfg_path",
        [
            "configs/diffusion_masked.yaml",
            "configs/diffusion_uniform.yaml",
            "configs/diffusion_control.yaml",
            "configs/diffusion_base.yaml",
        ],
    )
    def test_configs_valides(self, cfg_path):
        cfg = load_diffusion_config(cfg_path)
        assert cfg["model"]["type"] == "bidirectional"
        assert cfg["model"]["vocab_size"] == 24

    def test_cle_inconnue_rejetee(self, tmp_path):
        cfg = yaml.safe_load(Path("configs/diffusion_masked.yaml").read_text(encoding="utf-8"))
        cfg["diffusion"]["unknown_param"] = 99
        p = tmp_path / "bad.yaml"
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="inconnues"):
            load_diffusion_config(p)


# ---------------------------------------------------------------------------
# 2. Perte hybride, padding, exclusion PAD/BOS
# ---------------------------------------------------------------------------

class TestHybridLoss:
    def _tiny_model(self):
        set_seed(0)
        return BidirectionalTransformer(
            vocab_size=V_DIFF, embed_dim=32, n_heads=4, n_layers=2,
            ffn_dim=64, dropout=0.0, max_len=52, pad_id=PAD_ID,
        )

    def test_lambda_zero_egal_nelbo_pur_1e12(self):
        model = self._tiny_model()
        model.eval()
        T = 10
        ab = linear_schedule(T)
        w = compute_weights(T)
        x0 = torch.tensor([[0, 5, 12, EOS_ID, PAD_ID], [3, 7, 1, EOS_ID, PAD_ID]], dtype=torch.long)
        t_fix = torch.tensor([3, 7], dtype=torch.long)

        g1 = torch.Generator().manual_seed(42)
        tot0, nelbo0, _, _ = compute_hybrid_loss(
            model, x0, T, ab, w, torch.device("cpu"),
            transition="absorbing", lambda_ce=0.0, generator=g1, t_override=t_fix,
        )
        assert abs(tot0.item() - nelbo0.item()) < 1e-12

    def test_padding_invariance_et_pad_bos_exclus(self):
        model = self._tiny_model()
        model.eval()
        T = 10
        ab = linear_schedule(T)
        w = compute_weights(T)

        x_short = torch.tensor([[0, 5, 12, EOS_ID], [3, 7, EOS_ID, PAD_ID]], dtype=torch.long)
        x_long = torch.nn.functional.pad(x_short, (0, 6), value=PAD_ID)
        t_fix = torch.tensor([4, 6], dtype=torch.long)

        # Utiliser uniform ou t=T (tout masque) pour s'assurer que le tirage aleatoire
        # ne change pas de dimension avec la longueur.
        t_all = torch.tensor([T, T], dtype=torch.long)
        tot_s, nelbo_s, _, ce_s = compute_hybrid_loss(
            model, x_short, T, ab, w, torch.device("cpu"),
            transition="absorbing", lambda_ce=0.01,
            generator=torch.Generator().manual_seed(1), t_override=t_all,
        )
        tot_l, nelbo_l, _, ce_l = compute_hybrid_loss(
            model, x_long, T, ab, w, torch.device("cpu"),
            transition="absorbing", lambda_ce=0.01,
            generator=torch.Generator().manual_seed(1), t_override=t_all,
        )
        assert abs(tot_s.item() - tot_l.item()) < 1e-5
        assert abs(nelbo_s.item() - nelbo_l.item()) < 1e-5
        assert abs(ce_s.item() - ce_l.item()) < 1e-5

        # Un batch uniquement PAD/BOS -> perte nulle
        x_only_special = torch.tensor([[PAD_ID, BOS_ID, PAD_ID]], dtype=torch.long)
        tot_sp, nelbo_sp, _, ce_sp = compute_hybrid_loss(
            model, x_only_special, T, ab, w, torch.device("cpu"),
            transition="absorbing", lambda_ce=0.1, t_override=torch.tensor([5]),
        )
        assert tot_sp.item() == 0.0 and nelbo_sp.item() == 0.0 and ce_sp.item() == 0.0

    def test_uniform_hybrid_loss_fini(self):
        model = self._tiny_model()
        T = 10
        ab = linear_schedule(T)
        w = compute_weights(T)
        Qt = build_Qt_matrices(T, V=V_DIFF, kind="uniform", dtype=torch.float64)
        Qbar = build_Qbar_matrices(T, V=V_DIFF, kind="uniform", Qt=Qt, dtype=torch.float64)
        x0 = torch.tensor([[0, 5, 12, EOS_ID, PAD_ID], [3, 7, 1, EOS_ID, PAD_ID]], dtype=torch.long)
        tot, nelbo_tok, nelbo_seq, ce = compute_hybrid_loss(
            model, x0, T, ab, w, torch.device("cpu"),
            transition="uniform", lambda_ce=0.001, Qt=Qt, Qbar=Qbar,
            generator=torch.Generator().manual_seed(5),
        )
        assert torch.isfinite(tot) and tot.item() > 0
        assert torch.isfinite(nelbo_tok) and torch.isfinite(nelbo_seq) and torch.isfinite(ce)

    def test_lambda_positif_baisse_ce_et_surapprentissage_minibatch(self):
        model = self._tiny_model()
        T = 10
        ab = linear_schedule(T)
        w = compute_weights(T)
        x0 = torch.tensor(
            [
                [0, 1, 2, 3, 4, EOS_ID, PAD_ID, PAD_ID],
                [5, 6, 7, 8, 9, EOS_ID, PAD_ID, PAD_ID],
            ],
            dtype=torch.long,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        set_seed(42)
        first_nelbo, last_nelbo = None, None
        first_ce, last_ce = None, None
        for step in range(350):
            opt.zero_grad()
            loss, nelbo_tok, _, ce = compute_hybrid_loss(
                model, x0, T, ab, w, torch.device("cpu"),
                transition="absorbing", lambda_ce=0.05,
            )
            loss.backward()
            opt.step()
            if step == 0:
                first_nelbo = nelbo_tok.item()
                first_ce = ce.item()
            last_nelbo = nelbo_tok.item()
            last_ce = ce.item()

        assert last_ce < first_ce * 0.25
        assert last_nelbo < 0.35 and last_nelbo < first_nelbo


# ---------------------------------------------------------------------------
# 3. Reproductibilite bit-a-bit CPU & reprise (best_epoch)
# ---------------------------------------------------------------------------

class TestReproAndResume:
    def _write_mini_config(self, tmp_path: Path, name: str, max_epochs: int = 3) -> Path:
        train_csv = tmp_path / "train_mini.csv"
        val_csv = tmp_path / "val_mini.csv"
        seqs_train = ["ACDEFGHIKL", "MNPQRSTVWY", "AAAGGGKKKLLL", "RRRWWWVVVAAA"] * 8
        seqs_val = ["ACDEFGHIKL", "MNPQRSTVWY"] * 4
        pd.DataFrame({"sequence": seqs_train}).to_csv(train_csv, index=False)
        pd.DataFrame({"sequence": seqs_val}).to_csv(val_csv, index=False)

        cfg = {
            "model": {
                "type": "bidirectional",
                "vocab_size": 24,
                "d_model": 32,
                "n_heads": 4,
                "n_layers": 2,
                "d_ff": 64,
                "dropout": 0.0,
                "max_len": 51,
            },
            "diffusion": {
                "T": 10,
                "schedule": "linear",
                "transition": "absorbing",
                "lambda_ce": 0.001,
            },
            "train": {
                "seed": 42,
                "batch_size": 8,
                "max_epochs": max_epochs,
                "optimizer": "adamw",
                "lr": 0.001,
                "weight_decay": 0.01,
                "grad_clip": 1.0,
                "warmup_steps": 0,
                "early_stopping": {"metric": "nelbo_val", "patience": 5},
                "checkpoints_dir": str(tmp_path / f"ckpt_{name}"),
                "results_dir": str(tmp_path / f"res_{name}"),
            },
            "data": {
                "train": str(train_csv),
                "val": str(val_csv),
                "max_len": 50,
            },
        }
        p = tmp_path / f"{name}.yaml"
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return p

    def test_reproductibilite_bit_a_bit_cpu(self, tmp_path):
        cfg_a = self._write_mini_config(tmp_path, "run_a", max_epochs=2)
        cfg_b = self._write_mini_config(tmp_path, "run_b", max_epochs=2)
        # Meme hash de config dans deux dossiers separes
        res_a = train_diffusion(cfg_a, seed=42)
        res_b = train_diffusion(cfg_b, seed=42)

        assert res_a["best_epoch"] == res_b["best_epoch"]
        assert res_a["best_val_loss"] == res_b["best_val_loss"]
        for ha, hb in zip(res_a["history"], res_b["history"]):
            assert ha["train_loss"] == hb["train_loss"]
            assert ha["nelbo_val"] == hb["nelbo_val"]
            assert ha["nelbo_val_per_token"] == hb["nelbo_val_per_token"]

        # Verification stricte par check_week4_artifacts.verify_runs
        runs_df = pd.read_csv(tmp_path / "res_run_a" / "runs.csv")
        verify_runs(runs_df, cfg_a)
        assert (tmp_path / "ckpt_run_a" / "seed_42" / "config.yaml").exists()

    def test_resume_restaure_best_epoch_et_trajectoire(self, tmp_path):
        # Run continu de 4 epochs
        cfg_full = self._write_mini_config(tmp_path, "full", max_epochs=4)
        res_full = train_diffusion(cfg_full, seed=42)

        # Run interrompu apres 2 epochs puis repris jusqu'a 4 epochs
        cfg_split = self._write_mini_config(tmp_path, "split", max_epochs=2)
        res_part1 = train_diffusion(cfg_split, seed=42)
        assert res_part1["best_epoch"] >= 1

        res_part2 = train_diffusion(cfg_split, seed=42, resume=True, max_epochs_override=4)
        assert res_part2["best_epoch"] == res_full["best_epoch"]
        assert res_part2["best_val_loss"] == pytest.approx(res_full["best_val_loss"], abs=1e-6)
        # Les epochs 3 et 4 doivent correspondre a celles du run continu
        assert len(res_part2["history"]) == 2
        for h_resumed, h_full in zip(res_part2["history"], res_full["history"][2:]):
            assert h_resumed["epoch"] == h_full["epoch"]
            assert h_resumed["train_loss"] == pytest.approx(h_full["train_loss"], abs=1e-6)
            assert h_resumed["nelbo_val_per_token"] == pytest.approx(h_full["nelbo_val_per_token"], abs=1e-6)
