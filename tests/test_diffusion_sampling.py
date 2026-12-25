"""
tests/test_diffusion_sampling.py -- Tests de validation pour T78 (echantillonnage ancestral).

Verifie :
  1. Aucun MASK_ID en sortie de l'echantillonnage ancestral.
  2. PAD_ID et BOS_ID jamais tires.
  3. Regle de longueur : troncature au premier EOS_ID, absence d'EOS => invalide.
  4. Reproductibilite stricte par graine (sortie identique octet pour octet).
  5. Cas T = 1 (degenere en prediction en une passe sans MASK residuel).
  6. Compatibilite avec transition='uniform' et ablation_T.
"""
from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader

from peplib.diffusion import BOS_ID, EOS_ID, MASK_ID, PAD_ID, V_DIFF
from peplib.diffusion_sampling import (
    ablation_T,
    ablation_T_detailed,
    decode_diffusion_tokens,
    sample_diffusion,
    sample_diffusion_with_stats,
)
from peplib.models.bidirectional import BidirectionalTransformer
from peplib.seed import set_seed


@pytest.fixture
def tiny_sampling_model() -> BidirectionalTransformer:
    set_seed(7)
    m = BidirectionalTransformer(
        vocab_size=V_DIFF,
        embed_dim=32,
        n_heads=4,
        n_layers=2,
        ffn_dim=64,
        dropout=0.0,
        max_len=51,
        pad_id=PAD_ID,
    )
    m.eval()
    return m


class TestDecodeDiffusionTokens:
    def test_troncature_premier_eos(self):
        # AA 0 ('A'), AA 1 ('C'), EOS, puis n'importe quoi -> "AC"
        seq, err = decode_diffusion_tokens([0, 1, EOS_ID, 5, EOS_ID, PAD_ID])
        assert err is None
        assert seq == "AC"

    def test_sans_eos_invalide(self):
        seq, err = decode_diffusion_tokens([0, 1, 2, 3, 4])
        assert seq is None
        assert err == "no_eos"

    def test_pad_ou_mask_avant_eos_invalide(self):
        for bad in (PAD_ID, BOS_ID, MASK_ID):
            seq, err = decode_diffusion_tokens([0, bad, EOS_ID])
            assert seq is None
            assert err == "invalid_token"


class TestAncestralSampling:
    @pytest.mark.parametrize("transition", ["absorbing", "uniform"])
    def test_aucun_mask_pad_bos_en_sortie(self, tiny_sampling_model, transition):
        stats = sample_diffusion_with_stats(
            tiny_sampling_model,
            n_samples=16,
            T=10,
            max_len=51,
            seed=42,
            batch_size=8,
            transition=transition,
        )
        assert len(stats["raw_tokens"]) == 16
        for row in stats["raw_tokens"]:
            assert MASK_ID not in row
            assert PAD_ID not in row
            assert BOS_ID not in row
        assert stats["n_forward_calls"] == 2 * 10  # 2 batches * T=10

    def test_reproductibilite_stricte_par_graine(self, tiny_sampling_model):
        s1 = sample_diffusion(tiny_sampling_model, n_samples=12, T=10, max_len=51, seed=99)
        s2 = sample_diffusion(tiny_sampling_model, n_samples=12, T=10, max_len=51, seed=99)
        assert s1 == s2

        s3 = sample_diffusion(tiny_sampling_model, n_samples=12, T=10, max_len=51, seed=100)
        assert s1 != s3

    def test_t1_une_seule_passe(self, tiny_sampling_model):
        stats = sample_diffusion_with_stats(
            tiny_sampling_model,
            n_samples=8,
            T=1,
            max_len=51,
            seed=42,
            batch_size=8,
        )
        assert stats["n_forward_calls"] == 1
        for row in stats["raw_tokens"]:
            assert MASK_ID not in row

    def test_ablation_T_val_only(self, tiny_sampling_model):
        x0 = torch.tensor([[0, 1, 2, 3, EOS_ID, PAD_ID, PAD_ID]] * 4, dtype=torch.long)
        loader = DataLoader(x0, batch_size=2, shuffle=False)
        res = ablation_T(tiny_sampling_model, loader, T_values=(10, 25), seed=42)
        assert set(res.keys()) == {10, 25}
        assert all(v > 0 for v in res.values())

    def test_ablation_T_detailed_repetitions_par_T(self, tiny_sampling_model):
        x0 = torch.tensor([[0, 1, 2, 3]] * 4, dtype=torch.long)
        loader = DataLoader(x0, batch_size=2, shuffle=False)
        rows = ablation_T_detailed(
            tiny_sampling_model, loader, T_values=(10, 25), seeds=(42, 43)
        )
        assert len(rows) == 4
        par_T = {}
        for row in rows:
            par_T.setdefault(int(row["T"]), []).append(row)
        for T_val, group in par_T.items():
            assert len(group) == 2
            assert [int(r["repetition"]) for r in group] == [1, 2]
            assert [int(r["seed"]) for r in group] == [42, 43]
            assert all(r["nelbo_val_per_token"] > 0 for r in group)
