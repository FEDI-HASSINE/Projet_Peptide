"""
tests/test_diffusion.py -- Tests de validation pour peplib/diffusion.py (T73).

Proprietes verifiees :
  1. linear_schedule : valeurs aux bornes, monotone, longueur correcte.
  2. build_Qt_matrices / transition_matrix : normalisation a 1e-12 pour
     absorbing ET uniform, lignes/colonnes PAD et BOS = identite, etat
     absorbant MASK, aucune masse vers PAD/BOS/MASK en uniforme.
  3. build_Qbar_matrices : Q_bar_t egal au produit explicite Q_1 ... Q_t
     a 1e-12 pour t = 1, 2, 3.
  4. q_sample / q_forward : t = 0 renvoie x0 strictement inchange ; PAD et BOS
     jamais masques ; fraction de masquage ≈ 1 - alpha_bar[t].
  5. q_posterior_matrix / q_posterior_probs : normalisation, accord exact
     entre posterior matriciel et analytique a 1e-12 pour absorbing,
     posterior uniforme normalise et sans fuite vers PAD/BOS.
  6. compute_weights / step_weights : w_t = T/t et 1/t.
"""
from __future__ import annotations

import math

import pytest
import torch

from peplib.diffusion import (
    linear_schedule,
    transition_matrix,
    build_Qt_matrices,
    build_Qbar_matrices,
    q_sample,
    q_forward,
    q_posterior_probs,
    q_posterior_matrix,
    compute_weights,
    step_weights,
    MASK_ID,
    PAD_ID,
    BOS_ID,
    EOS_ID,
    V_DIFF,
    VALID_TRANSITIONS,
)


# ---------------------------------------------------------------------------
# 1. linear_schedule
# ---------------------------------------------------------------------------

class TestLinearSchedule:
    def test_shape(self):
        ab = linear_schedule(50)
        assert ab.shape == (51,)

    def test_bornes(self):
        ab = linear_schedule(50)
        assert abs(ab[0].item() - 1.0) < 1e-6
        assert abs(ab[50].item() - 0.0) < 1e-6

    def test_monotone_decroissant(self):
        ab = linear_schedule(50)
        diffs = ab[1:] - ab[:-1]
        assert (diffs <= 0).all()

    def test_lineaire(self):
        T = 10
        ab = linear_schedule(T)
        for t in range(T + 1):
            assert abs(ab[t].item() - (1.0 - t / T)) < 1e-5

    def test_T_invalide(self):
        with pytest.raises(ValueError):
            linear_schedule(0)


# ---------------------------------------------------------------------------
# 2. transition_matrix & build_Qt_matrices (absorbing et uniform, 1e-12)
# ---------------------------------------------------------------------------

class TestQtMatrices:
    @pytest.mark.parametrize("kind", VALID_TRANSITIONS)
    def test_shape_et_normalisation_1e12(self, kind):
        Qt = build_Qt_matrices(T=20, V=V_DIFF, kind=kind, dtype=torch.float64)
        assert Qt.shape == (20, V_DIFF, V_DIFF)
        row_sums = Qt.sum(dim=2)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-12, rtol=0.0)
        assert (Qt >= 0.0).all()
        assert (Qt <= 1.0).all()

    @pytest.mark.parametrize("kind", VALID_TRANSITIONS)
    def test_pad_et_bos_identite_lignes_et_colonnes(self, kind):
        Qt = build_Qt_matrices(T=20, V=V_DIFF, kind=kind, dtype=torch.float64)
        eye = torch.eye(V_DIFF, dtype=torch.float64)
        for pid in (PAD_ID, BOS_ID):
            assert torch.allclose(Qt[:, pid, :], eye[pid].unsqueeze(0).expand(20, -1), atol=1e-12)
            assert torch.allclose(Qt[:, :, pid], eye[:, pid].unsqueeze(0).expand(20, -1), atol=1e-12)

    def test_etat_absorbant_mask(self):
        Qt = build_Qt_matrices(T=20, V=V_DIFF, kind="absorbing", dtype=torch.float64)
        assert torch.allclose(Qt[:, MASK_ID, MASK_ID], torch.ones(20, dtype=torch.float64), atol=1e-12)
        for j in range(V_DIFF):
            if j != MASK_ID:
                assert torch.allclose(Qt[:, MASK_ID, j], torch.zeros(20, dtype=torch.float64), atol=1e-12)

    def test_tokens_non_mask_absorbing(self):
        Qt = build_Qt_matrices(T=10, V=V_DIFF, kind="absorbing", dtype=torch.float64)
        for i in range(V_DIFF):
            if i in (MASK_ID, PAD_ID, BOS_ID):
                continue
            diag_plus_mask = Qt[:, i, i] + Qt[:, i, MASK_ID]
            assert torch.allclose(diag_plus_mask, torch.ones(10, dtype=torch.float64), atol=1e-12)
            for j in range(V_DIFF):
                if j != i and j != MASK_ID:
                    assert torch.allclose(Qt[:, i, j], torch.zeros(10, dtype=torch.float64), atol=1e-12)

    def test_uniform_aucune_masse_vers_pad_bos_mask(self):
        Qt = build_Qt_matrices(T=10, V=V_DIFF, kind="uniform", dtype=torch.float64)
        maskable = [i for i in range(V_DIFF) if i not in (PAD_ID, BOS_ID, MASK_ID)]
        assert len(maskable) == 21
        for i in maskable:
            assert torch.allclose(Qt[:, i, PAD_ID], torch.zeros(10, dtype=torch.float64), atol=1e-12)
            assert torch.allclose(Qt[:, i, BOS_ID], torch.zeros(10, dtype=torch.float64), atol=1e-12)
            assert torch.allclose(Qt[:, i, MASK_ID], torch.zeros(10, dtype=torch.float64), atol=1e-12)
            off_probs = torch.stack([Qt[:, i, j] for j in maskable if j != i], dim=-1)
            # Tous les autres tokens masquables recoivent exactement la meme masse
            assert torch.allclose(off_probs, off_probs[:, :1].expand_as(off_probs), atol=1e-12)

    def test_transition_matrix_erreurs(self):
        with pytest.raises(ValueError):
            transition_matrix("gaussian", 0.5)
        with pytest.raises(ValueError):
            transition_matrix("absorbing", 1.5)


# ---------------------------------------------------------------------------
# 3. build_Qbar_matrices
# ---------------------------------------------------------------------------

class TestQbarMatrices:
    @pytest.mark.parametrize("kind", VALID_TRANSITIONS)
    def test_produit_explicite_t123(self, kind):
        T = 10
        Qt = build_Qt_matrices(T=T, V=V_DIFF, kind=kind, dtype=torch.float64)
        Qbar = build_Qbar_matrices(T=T, V=V_DIFF, kind=kind, Qt=Qt, dtype=torch.float64)
        assert Qbar.shape == (T + 1, V_DIFF, V_DIFF)
        assert torch.allclose(Qbar[0], torch.eye(V_DIFF, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(Qbar[1], Qt[0], atol=1e-12)
        assert torch.allclose(Qbar[2], Qt[0] @ Qt[1], atol=1e-12)
        assert torch.allclose(Qbar[3], Qt[0] @ Qt[1] @ Qt[2], atol=1e-12)

    @pytest.mark.parametrize("kind", VALID_TRANSITIONS)
    def test_qbar_T_stationnaire(self, kind):
        T = 20
        Qbar = build_Qbar_matrices(T=T, V=V_DIFF, kind=kind, dtype=torch.float64)
        maskable = [i for i in range(V_DIFF) if i not in (PAD_ID, BOS_ID, MASK_ID)]
        if kind == "absorbing":
            for i in maskable:
                assert abs(Qbar[T, i, MASK_ID].item() - 1.0) < 1e-12
        else:
            for i in maskable:
                for j in maskable:
                    assert abs(Qbar[T, i, j].item() - 1.0 / len(maskable)) < 1e-12


# ---------------------------------------------------------------------------
# 4. q_sample & q_forward
# ---------------------------------------------------------------------------

class TestQForward:
    @pytest.mark.parametrize("kind", VALID_TRANSITIONS)
    def test_q_sample_t0_inchange_strict(self, kind):
        x0 = torch.tensor([[0, 5, 12, EOS_ID, PAD_ID], [BOS_ID, 3, 7, EOS_ID, PAD_ID]], dtype=torch.long)
        x_t = q_sample(x0, 0, kind=kind, T=50)
        assert torch.equal(x_t, x0)

    @pytest.mark.parametrize("kind", VALID_TRANSITIONS)
    def test_q_sample_pad_bos_proteges(self, kind):
        x0 = torch.tensor([[PAD_ID, BOS_ID, 5, EOS_ID]] * 100, dtype=torch.long)
        x_t = q_sample(x0, 50, kind=kind, T=50, generator=torch.Generator().manual_seed(0))
        assert (x_t[:, 0] == PAD_ID).all()
        assert (x_t[:, 1] == BOS_ID).all()
        if kind == "uniform":
            assert not (x_t == MASK_ID).any()

    def test_pad_jamais_masque(self):
        B, L, T = 200, 10, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.full((B, L), PAD_ID, dtype=torch.long)
        t = torch.full((B,), 25, dtype=torch.long)
        x_t = q_forward(x0, t, alpha_bar)
        assert (x_t == PAD_ID).all()

    def test_bos_jamais_masque(self):
        B, L, T = 200, 10, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.full((B, L), BOS_ID, dtype=torch.long)
        t = torch.full((B,), 25, dtype=torch.long)
        x_t = q_forward(x0, t, alpha_bar)
        assert (x_t == BOS_ID).all()

    def test_fraction_masquage_approx(self):
        torch.manual_seed(0)
        B, L, T = 1000, 100, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.full((B, L), 5, dtype=torch.long)

        for t_val in [1, 10, 25, 40, 49]:
            t = torch.full((B,), t_val, dtype=torch.long)
            x_t = q_forward(x0, t, alpha_bar)
            frac_masked = (x_t == MASK_ID).float().mean().item()
            expected = 1.0 - alpha_bar[t_val].item()
            assert abs(frac_masked - expected) < 0.02

    def test_t_max_tout_masque(self):
        B, L, T = 500, 10, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.full((B, L), 5, dtype=torch.long)
        t = torch.full((B,), T, dtype=torch.long)
        x_t = q_forward(x0, t, alpha_bar)
        assert (x_t == MASK_ID).all()

    def test_t0_rien_masque(self):
        B, L, T = 200, 10, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.full((B, L), 5, dtype=torch.long)
        t = torch.zeros((B,), dtype=torch.long)
        x_t = q_forward(x0, t, alpha_bar)
        assert torch.equal(x_t, x0)


# ---------------------------------------------------------------------------
# 5. q_posterior_probs & q_posterior_matrix
# ---------------------------------------------------------------------------

class TestQPosterior:
    def test_normalisation_absorbing(self):
        B, L, T = 4, 8, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.randint(0, 20, (B, L))
        t = torch.randint(1, T, (B,))
        x_t = q_forward(x0, t, alpha_bar)
        probs = q_posterior_probs(x_t, x0, t, alpha_bar)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(B, L), atol=1e-5)

    def test_accord_matriciel_et_scalaire_1e12(self):
        T = 20
        alpha_bar = linear_schedule(T, dtype=torch.float64)
        Qt = build_Qt_matrices(T=T, V=V_DIFF, kind="absorbing", dtype=torch.float64)
        Qbar = build_Qbar_matrices(T=T, V=V_DIFF, kind="absorbing", Qt=Qt, dtype=torch.float64)

        x0 = torch.tensor([[0, 5, 19, EOS_ID, PAD_ID], [3, 12, 8, EOS_ID, PAD_ID]], dtype=torch.long)
        t = torch.tensor([5, 17], dtype=torch.long)
        x_t = q_sample(x0, t, kind="absorbing", T=T, Qbar=Qbar, generator=torch.Generator().manual_seed(9))

        p_mat = q_posterior_matrix(x_t, x0, t, Qt, Qbar)
        p_ana = q_posterior_probs(x_t, x0, t, alpha_bar)
        assert torch.allclose(p_mat, p_ana, atol=1e-12, rtol=0.0)

    def test_posterior_uniform_normalise_et_protege(self):
        T = 20
        Qt = build_Qt_matrices(T=T, V=V_DIFF, kind="uniform", dtype=torch.float64)
        Qbar = build_Qbar_matrices(T=T, V=V_DIFF, kind="uniform", Qt=Qt, dtype=torch.float64)

        x0 = torch.tensor([[0, 5, 19, EOS_ID, PAD_ID, BOS_ID]], dtype=torch.long)
        t = torch.tensor([7], dtype=torch.long)
        x_t = q_sample(x0, t, kind="uniform", T=T, Qbar=Qbar, generator=torch.Generator().manual_seed(3))
        p_mat = q_posterior_matrix(x_t, x0, t, Qt, Qbar)

        assert torch.allclose(p_mat.sum(dim=-1), torch.ones((1, 6), dtype=torch.float64), atol=1e-12)
        assert abs(p_mat[0, 4, PAD_ID].item() - 1.0) < 1e-12
        assert abs(p_mat[0, 5, BOS_ID].item() - 1.0) < 1e-12
        # Aucune probabilite vers PAD/BOS/MASK depuis positions masquables
        assert torch.allclose(p_mat[0, :4, PAD_ID], torch.zeros(4, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(p_mat[0, :4, BOS_ID], torch.zeros(4, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(p_mat[0, :4, MASK_ID], torch.zeros(4, dtype=torch.float64), atol=1e-12)

    def test_positions_visibles_one_hot(self):
        B, L, T = 2, 6, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.randint(0, 10, (B, L))
        x_t = x0.clone()
        t = torch.ones(B, dtype=torch.long)
        probs = q_posterior_probs(x_t, x0, t, alpha_bar)
        expected = torch.zeros(B, L, V_DIFF)
        expected.scatter_(2, x0.unsqueeze(-1), 1.0)
        assert torch.allclose(probs, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. compute_weights & step_weights
# ---------------------------------------------------------------------------

class TestComputeWeights:
    def test_shape(self):
        assert compute_weights(50).shape == (50,)
        assert step_weights(50).shape == (50,)

    def test_positifs_et_decroissant(self):
        w = compute_weights(50)
        assert (w > 0).all()
        assert (w[1:] - w[:-1] <= 0).all()

    def test_valeur_analytique(self):
        T = 50
        w = compute_weights(T)
        sw = step_weights(T)
        for t in range(1, T + 1):
            assert abs(w[t - 1].item() - T / t) < 1e-4
            assert abs(sw[t - 1].item() - 1.0 / t) < 1e-5

    def test_estimateur_mc_absorbant_predicteur_constant(self):
        """Verrouille l'esperance de l'estimateur MC a un seul t ~ U{1..T}.

        Predicteur constant uniforme sur V = 24 (ce = ln 24), T = 4, absorbant :
        P(x_t masque | x_0) = t/T. La NELBO exacte par token vaut ce. Avec le
        poids MC w_t = T/t, son esperance sur t ~ U{1..T} vaut ce ; avec le
        poids de la somme exhaustive w_t = 1/t, elle vaut ce/T.
        """
        T = 4
        ce = math.log(V_DIFF)
        exact = sum((1.0 / t) * (t / T) * ce for t in range(1, T + 1))
        w_mc = compute_weights(T, dtype=torch.float64)
        w_somme = step_weights(T, dtype=torch.float64)
        estimation_mc = sum(
            (1.0 / T) * w_mc[t - 1].item() * (t / T) * ce for t in range(1, T + 1)
        )
        estimation_somme = sum(
            (1.0 / T) * w_somme[t - 1].item() * (t / T) * ce for t in range(1, T + 1)
        )
        assert abs(exact - ce) < 1e-12
        assert abs(estimation_mc - exact) < 1e-12
        assert abs(estimation_somme - exact / T) < 1e-12
        assert abs(estimation_mc - estimation_somme) > 1.0
