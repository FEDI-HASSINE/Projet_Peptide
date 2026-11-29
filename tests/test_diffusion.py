"""
tests/test_diffusion.py -- Tests de validation pour peplib/diffusion.py (T73).

Proprietes verifiees :
  1. linear_schedule : valeurs aux bornes, monotone, longueur correcte.
  2. build_Qt_matrices : chaque ligne somme a 1 (matrice stochastique).
  3. build_Qt_matrices : etat absorbant MASK preserve.
  4. q_forward : fraction de masquage ≈ 1 - alpha_bar[t] (loi des grands nombres).
  5. q_forward : PAD et BOS ne sont jamais masques.
  6. q_posterior_probs : distributions bien normalisees (somme = 1).
  7. q_posterior_probs : positions non masquees -> one-hot sur x0.
  8. compute_weights : tous positifs, coherents avec le schedule.
"""
from __future__ import annotations

import pytest
import torch

from peplib.diffusion import (
    linear_schedule,
    build_Qt_matrices,
    q_forward,
    q_posterior_probs,
    compute_weights,
    MASK_ID,
    PAD_ID,
    BOS_ID,
    V_DIFF,
)


# ---------------------------------------------------------------------------
# 1. linear_schedule
# ---------------------------------------------------------------------------

class TestLinearSchedule:
    def test_shape(self):
        ab = linear_schedule(50)
        assert ab.shape == (51,), "shape doit etre (T+1,)"

    def test_bornes(self):
        ab = linear_schedule(50)
        assert abs(ab[0].item() - 1.0) < 1e-6, "alpha_bar[0] doit etre 1"
        assert abs(ab[50].item() - 0.0) < 1e-6, "alpha_bar[T] doit etre 0"

    def test_monotone_decroissant(self):
        ab = linear_schedule(50)
        diffs = ab[1:] - ab[:-1]
        assert (diffs <= 0).all(), "alpha_bar doit etre monotone decroissant"

    def test_lineaire(self):
        T = 10
        ab = linear_schedule(T)
        for t in range(T + 1):
            expected = 1.0 - t / T
            assert abs(ab[t].item() - expected) < 1e-5, f"alpha_bar[{t}] incorrect"

    def test_T_invalide(self):
        with pytest.raises(ValueError):
            linear_schedule(0)


# ---------------------------------------------------------------------------
# 2. build_Qt_matrices : stochasticite
# ---------------------------------------------------------------------------

class TestQtMatrices:
    def test_shape(self):
        Qt = build_Qt_matrices(T=10, V=V_DIFF)
        assert Qt.shape == (10, V_DIFF, V_DIFF), f"shape attendu (10, {V_DIFF}, {V_DIFF})"

    def test_lignes_somme_a_1(self):
        Qt = build_Qt_matrices(T=20, V=V_DIFF)
        row_sums = Qt.sum(dim=2)   # (T, V)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5), \
            "Chaque ligne de Qt doit sommer a 1 (matrice stochastique)"

    def test_valeurs_positives(self):
        Qt = build_Qt_matrices(T=20, V=V_DIFF)
        assert (Qt >= 0).all(), "Qt ne doit pas avoir de valeurs negatives"

    def test_etat_absorbant_mask(self):
        Qt = build_Qt_matrices(T=20, V=V_DIFF)
        # Qt[:, MASK_ID, MASK_ID] doit etre 1
        assert torch.allclose(
            Qt[:, MASK_ID, MASK_ID],
            torch.ones(20),
            atol=1e-6,
        ), "MASK est un etat absorbant : Qt[:, MASK_ID, MASK_ID] = 1"
        # Qt[:, MASK_ID, j] pour j != MASK_ID doit etre 0
        for j in range(V_DIFF):
            if j != MASK_ID:
                assert torch.allclose(
                    Qt[:, MASK_ID, j],
                    torch.zeros(20),
                    atol=1e-6,
                ), f"Qt[:, MASK_ID, {j}] doit etre 0 (etat absorbant)"

    def test_tokens_non_mask_diagonal_et_mask(self):
        """Pour i != MASK_ID : Qt[t, i, i] + Qt[t, i, MASK_ID] = 1 et les autres = 0."""
        Qt = build_Qt_matrices(T=10, V=V_DIFF)
        for i in range(V_DIFF):
            if i == MASK_ID:
                continue
            # Diagonale + colonne MASK = 1
            diag_plus_mask = Qt[:, i, i] + Qt[:, i, MASK_ID]
            assert torch.allclose(diag_plus_mask, torch.ones(10), atol=1e-6), \
                f"Qt[t, {i}, {i}] + Qt[t, {i}, MASK_ID] doit etre 1"
            # Toutes les autres colonnes = 0
            for j in range(V_DIFF):
                if j != i and j != MASK_ID:
                    assert torch.allclose(Qt[:, i, j], torch.zeros(10), atol=1e-6), \
                        f"Qt[t, {i}, {j}] doit etre 0"


# ---------------------------------------------------------------------------
# 3. q_forward : fraction de masquage
# ---------------------------------------------------------------------------

class TestQForward:
    def _make_x0(self, B: int, L: int) -> torch.Tensor:
        """Cree un batch de sequences simples (BOS + AA + EOS + PAD)."""
        # Token 5 (un AA) sur toutes les positions entre BOS et EOS
        x0 = torch.full((B, L), 5, dtype=torch.long)
        x0[:, 0] = BOS_ID
        x0[:, L - 1] = PAD_ID  # derniere position = PAD
        return x0

    def test_pad_jamais_masque(self):
        """PAD (id 0) ne doit jamais etre remplace par MASK."""
        B, L, T = 200, 10, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.full((B, L), PAD_ID, dtype=torch.long)
        t  = torch.full((B,), 25, dtype=torch.long)  # t = T/2
        x_t = q_forward(x0, t, alpha_bar)
        assert (x_t == PAD_ID).all(), "PAD ne doit jamais etre masque"

    def test_bos_jamais_masque(self):
        """BOS (id 1) ne doit jamais etre remplace par MASK."""
        B, L, T = 200, 10, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.full((B, L), BOS_ID, dtype=torch.long)
        t  = torch.full((B,), 25, dtype=torch.long)
        x_t = q_forward(x0, t, alpha_bar)
        assert (x_t == BOS_ID).all(), "BOS ne doit jamais etre masque"

    def test_fraction_masquage_approx(self):
        """P(masque) ≈ 1 - alpha_bar[t] (100 000 tirages, ecart < 2%)."""
        torch.manual_seed(0)
        B, L, T = 1000, 100, 50
        alpha_bar = linear_schedule(T)
        # Token 5 (AA quelconque, ni PAD ni BOS)
        x0 = torch.full((B, L), 5, dtype=torch.long)

        for t_val in [1, 10, 25, 40, 49]:
            t  = torch.full((B,), t_val, dtype=torch.long)
            x_t = q_forward(x0, t, alpha_bar)
            frac_masked = (x_t == MASK_ID).float().mean().item()
            expected    = 1.0 - alpha_bar[t_val].item()
            assert abs(frac_masked - expected) < 0.02, (
                f"t={t_val}: fraction masquee {frac_masked:.4f} "
                f"trop loin de 1-alpha_bar[t]={expected:.4f}"
            )

    def test_t_max_tout_masque(self):
        """A t=T, tous les tokens (sauf PAD/BOS) doivent etre masques."""
        torch.manual_seed(1)
        B, L, T = 500, 10, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.full((B, L), 5, dtype=torch.long)
        t  = torch.full((B,), T, dtype=torch.long)
        x_t = q_forward(x0, t, alpha_bar)
        assert (x_t == MASK_ID).all(), "A t=T, tout doit etre masque (sauf PAD/BOS)"

    def test_t0_rien_masque(self):
        """A t=0, aucun token ne doit etre masque (alpha_bar[0]=1)."""
        torch.manual_seed(2)
        B, L, T = 200, 10, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.full((B, L), 5, dtype=torch.long)
        # Note : t=0 signifie "distribution originale" mais q_forward attend t in {1..T}
        # On utilise un t tres petit -> fraction masquee tres faible
        t = torch.full((B,), 1, dtype=torch.long)
        x_t = q_forward(x0, t, alpha_bar)
        frac = (x_t == MASK_ID).float().mean().item()
        # alpha_bar[1] = 1 - 1/T ~ 0.98, donc fraction ~ 0.02
        assert frac < 0.05, f"t=1 : fraction masquee trop elevee ({frac:.4f})"


# ---------------------------------------------------------------------------
# 4. q_posterior_probs
# ---------------------------------------------------------------------------

class TestQPosterior:
    def test_normalisation(self):
        """Les distributions posterieures doivent sommer a 1."""
        B, L, T = 4, 8, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.randint(3, 23, (B, L))
        t  = torch.randint(1, T, (B,))
        x_t = q_forward(x0, t, alpha_bar)
        probs = q_posterior_probs(x_t, x0, t, alpha_bar)
        row_sums = probs.sum(dim=-1)   # (B, L)
        assert torch.allclose(row_sums, torch.ones(B, L), atol=1e-5), \
            "q_posterior doit sommer a 1 en chaque position"

    def test_positions_visibles_one_hot(self):
        """Les positions non masquees -> probabilite 1 sur x0, 0 ailleurs."""
        B, L, T = 2, 6, 50
        alpha_bar = linear_schedule(T)
        # Creer x_t = x0 (rien masque) en mettant t=1 et en forcant x_t=x0
        x0 = torch.randint(3, 10, (B, L))
        x_t = x0.clone()   # aucune position masquee
        t   = torch.ones(B, dtype=torch.long)
        probs = q_posterior_probs(x_t, x0, t, alpha_bar)
        for b in range(B):
            for l in range(L):
                # Proba sur x0[b,l] doit etre 1
                assert abs(probs[b, l, x0[b, l].item()].item() - 1.0) < 1e-5, \
                    f"Position visible [b={b}, l={l}] : proba sur x0 doit etre 1"
                # Proba sur les autres doit etre 0
                for v in range(V_DIFF):
                    if v != x0[b, l].item():
                        assert abs(probs[b, l, v].item()) < 1e-5, \
                            f"Position visible [b={b}, l={l}] : proba sur {v} doit etre 0"

    def test_positions_masquees_deux_issues(self):
        """Les positions masquees ont exactement deux issues : x0 et MASK."""
        B, L, T = 2, 6, 50
        alpha_bar = linear_schedule(T)
        x0 = torch.full((B, L), 5, dtype=torch.long)
        x_t = torch.full((B, L), MASK_ID, dtype=torch.long)  # tout masque
        t   = torch.full((B,), T // 2, dtype=torch.long)
        probs = q_posterior_probs(x_t, x0, t, alpha_bar)
        for b in range(B):
            for l in range(L):
                for v in range(V_DIFF):
                    if v != 5 and v != MASK_ID:
                        assert abs(probs[b, l, v].item()) < 1e-5, \
                            f"Position masquee : seules x0 et MASK ont une proba non nulle"


# ---------------------------------------------------------------------------
# 5. compute_weights
# ---------------------------------------------------------------------------

class TestComputeWeights:
    def test_shape(self):
        w = compute_weights(50)
        assert w.shape == (50,), "compute_weights(T) doit retourner un tenseur (T,)"

    def test_positifs(self):
        w = compute_weights(50)
        assert (w > 0).all(), "Tous les poids w_t doivent etre positifs"

    def test_decroissant(self):
        """w_t = T/t est decroissant : w_1 > w_2 > ... > w_T."""
        w = compute_weights(50)
        diffs = w[1:] - w[:-1]
        assert (diffs <= 0).all(), "w_t doit etre monotone decroissant (w_t = T/t)"

    def test_valeur_analytique(self):
        """Verifier w_t = T/t pour le schedule lineaire."""
        T = 50
        w = compute_weights(T)
        for t in range(1, T + 1):
            expected = T / t
            assert abs(w[t - 1].item() - expected) < 0.01, \
                f"w_{t} = {w[t-1].item():.4f}, attendu {expected:.4f}"
