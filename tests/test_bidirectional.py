"""
tests/test_bidirectional.py -- Tests de validation pour peplib/models/bidirectional.py (T75).

Proprietes verifiees :
  1. Bidirectionnalite : la representation du token i depend des tokens j > i
     (contrairement a un modele causal ou ce serait impossible).
  2. Embedding temporel : deux entrees differentes en t donnent des sorties differentes.
  3. Pas de fuite causale : le modele traite tous les tokens symetriquement.
  4. Shape de sortie correcte.
  5. Parametre count_parameters() coherent.
  6. Pas de NaN/Inf dans la sortie pour des entrees normales.
"""
from __future__ import annotations

import pytest
import torch

from peplib.models.bidirectional import BidirectionalTransformer, sinusoidal_time_embedding
from peplib.diffusion import MASK_ID, PAD_ID, BOS_ID, EOS_ID, V_DIFF


# ---------------------------------------------------------------------------
# Fixture : modele de test (petit pour rapidite)
# ---------------------------------------------------------------------------

@pytest.fixture
def small_model() -> BidirectionalTransformer:
    """Modele bidirectionnel minimal pour les tests."""
    return BidirectionalTransformer(
        vocab_size=V_DIFF,
        embed_dim=32,
        n_heads=4,
        n_layers=2,
        ffn_dim=64,
        dropout=0.0,
        max_len=52,
    )


# ---------------------------------------------------------------------------
# 1. Shape de sortie
# ---------------------------------------------------------------------------

class TestOutputShape:
    def test_shape_normale(self, small_model):
        B, L = 3, 10
        x = torch.randint(0, V_DIFF, (B, L))
        t = torch.randint(1, 50, (B,))
        out = small_model(x, t)
        assert out.shape == (B, L, V_DIFF), \
            f"Shape attendue ({B}, {L}, {V_DIFF}), obtenue {out.shape}"

    def test_shape_longueur_1(self, small_model):
        B, L = 2, 1
        x = torch.randint(0, V_DIFF, (B, L))
        t = torch.full((B,), 25, dtype=torch.long)
        out = small_model(x, t)
        assert out.shape == (B, L, V_DIFF)

    def test_pas_nan_inf(self, small_model):
        torch.manual_seed(42)
        B, L = 4, 20
        x = torch.randint(0, V_DIFF, (B, L))
        t = torch.randint(1, 50, (B,))
        out = small_model(x, t)
        assert not torch.isnan(out).any(),  "NaN detecte dans la sortie"
        assert not torch.isinf(out).any(),  "Inf detecte dans la sortie"


# ---------------------------------------------------------------------------
# 2. Bidirectionnalite
# ---------------------------------------------------------------------------

class TestBidirectionality:
    def test_token_futur_influence_representation(self, small_model):
        """Test fondamental : changer le token j > i doit changer logits[i].

        Dans un modele causal, changer un token futur ne devrait pas affecter
        les representations passees. Dans un modele bidirectionnel, si.
        """
        small_model.eval()
        B, L = 1, 8
        torch.manual_seed(0)

        # Sequence de base : tokens AA (ids 3..22)
        x_base = torch.randint(3, 15, (B, L))
        t = torch.full((B,), 25, dtype=torch.long)

        # Sequence modifiee : on change le DERNIER token
        x_modified = x_base.clone()
        x_modified[0, -1] = (x_base[0, -1].item() % 19) + 3  # token different

        with torch.no_grad():
            out_base     = small_model(x_base,     t)
            out_modified = small_model(x_modified, t)

        # La representation du PREMIER token doit changer quand le dernier change
        # (ce qui ne serait PAS le cas avec un masque causal)
        diff = (out_base[0, 0] - out_modified[0, 0]).abs().max().item()
        assert diff > 1e-6, (
            f"Le modele semble causal : changer le token {L-1} n'a pas affecte "
            f"les logits a la position 0 (diff={diff:.2e}). "
            "Verifier l'absence de masque causal."
        )

    def test_token_passe_influence_futur(self, small_model):
        """Changer un token passe doit changer les representations futures."""
        small_model.eval()
        B, L = 1, 8
        torch.manual_seed(1)

        x_base = torch.randint(3, 15, (B, L))
        t = torch.full((B,), 25, dtype=torch.long)

        x_modified = x_base.clone()
        x_modified[0, 0] = (x_base[0, 0].item() % 19) + 3  # changer le PREMIER token

        with torch.no_grad():
            out_base     = small_model(x_base,     t)
            out_modified = small_model(x_modified, t)

        diff = (out_base[0, -1] - out_modified[0, -1]).abs().max().item()
        assert diff > 1e-6, (
            "Changer le token 0 n'a pas affecte les logits a la position L-1."
        )

    def test_symetrie_approximative(self, small_model):
        """Test de symetrie : inverser la sequence doit produire des logits inverses.

        Note : ce test verifie la bidirectionnalite globale, pas une symetrie exacte
        (les positional embeddings rompent la symetrie stricte). On verifie seulement
        que les deux sequences produisent des sorties differentes ET que chaque position
        est influencee par les autres.
        """
        small_model.eval()
        B, L = 1, 6
        torch.manual_seed(2)

        x = torch.randint(3, 15, (B, L))
        t = torch.full((B,), 25, dtype=torch.long)

        with torch.no_grad():
            out_forward = small_model(x, t)
            out_reversed = small_model(x.flip(dims=[1]), t)

        # Les deux sorties ne doivent pas etre identiques (bidirectionnalite != symetrie)
        assert not torch.allclose(out_forward, out_reversed, atol=1e-4), \
            "Sequence et sequence inversee donnent exactement les memes logits (suspicieux)"


# ---------------------------------------------------------------------------
# 3. Embedding temporel
# ---------------------------------------------------------------------------

class TestTimeEmbedding:
    def test_sinusoidal_shape(self):
        B, D = 4, 32
        t = torch.arange(B)
        emb = sinusoidal_time_embedding(t, D)
        assert emb.shape == (B, D), f"Shape attendue ({B}, {D}), obtenue {emb.shape}"

    def test_sinusoidal_varie_avec_t(self):
        """Deux pas de temps differents -> embeddings differents."""
        D = 32
        t1 = torch.tensor([5])
        t2 = torch.tensor([25])
        emb1 = sinusoidal_time_embedding(t1, D)
        emb2 = sinusoidal_time_embedding(t2, D)
        assert not torch.allclose(emb1, emb2, atol=1e-5), \
            "L'embedding de t=5 et t=25 ne doivent pas etre identiques"

    def test_meme_t_meme_embedding(self):
        """Meme valeur de t -> meme embedding (deterministe)."""
        D = 32
        t = torch.tensor([10])
        emb1 = sinusoidal_time_embedding(t, D)
        emb2 = sinusoidal_time_embedding(t, D)
        assert torch.allclose(emb1, emb2), "sinusoidal_time_embedding doit etre deterministe"

    def test_modele_sensible_a_t(self, small_model):
        """Meme sequence x_t, t different -> logits differents."""
        small_model.eval()
        B, L = 2, 8
        x = torch.randint(3, 15, (B, L))

        t1 = torch.full((B,), 5,  dtype=torch.long)
        t2 = torch.full((B,), 45, dtype=torch.long)

        with torch.no_grad():
            out1 = small_model(x, t1)
            out2 = small_model(x, t2)

        assert not torch.allclose(out1, out2, atol=1e-5), \
            "Le modele doit produire des logits differents pour t=5 et t=45"


# ---------------------------------------------------------------------------
# 4. Parametres
# ---------------------------------------------------------------------------

class TestParameters:
    def test_count_parameters_positif(self, small_model):
        n = small_model.count_parameters()
        assert n > 0, "Le modele doit avoir des parametres entrainables"

    def test_count_parameters_coherent(self, small_model):
        n1 = small_model.count_parameters()
        n2 = sum(p.numel() for p in small_model.parameters() if p.requires_grad)
        assert n1 == n2, "count_parameters() doit correspondre au decompte manuel"

    def test_config_non_divisible_leve_erreur(self):
        """embed_dim non divisible par n_heads doit lever ValueError."""
        with pytest.raises(ValueError):
            BidirectionalTransformer(embed_dim=10, n_heads=3)


# ---------------------------------------------------------------------------
# 5. Gradient flow
# ---------------------------------------------------------------------------

class TestGradient:
    def test_gradient_coule_jusqu_aux_poids(self, small_model):
        """La perte doit propager des gradients jusqu'aux parametres du modele."""
        B, L = 2, 8
        x = torch.randint(3, 15, (B, L))
        t = torch.full((B,), 25, dtype=torch.long)
        logits = small_model(x, t)      # (B, L, V)
        loss   = logits.mean()
        loss.backward()

        for name, param in small_model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Gradient absent pour {name}"
                assert not torch.isnan(param.grad).any(), f"NaN dans grad de {name}"


# ---------------------------------------------------------------------------
# 6. Invariance au padding et budget parametres
# ---------------------------------------------------------------------------

class TestPaddingAndBudget:
    def test_invariance_au_padding_droite(self, small_model):
        """Ajouter du padding a droite ne modifie pas les logits des positions valides."""
        small_model.eval()
        x_short = torch.tensor([[0, 5, 12, EOS_ID], [3, 7, EOS_ID, PAD_ID]], dtype=torch.long)
        x_long = torch.nn.functional.pad(x_short, (0, 6), value=PAD_ID)
        t = torch.tensor([10, 25], dtype=torch.long)
        with torch.no_grad():
            out_short = small_model(x_short, t)
            out_long = small_model(x_long, t)
        assert torch.allclose(out_short, out_long[:, :4], atol=1e-5)

    def test_equite_parametres_vs_ar_transformer(self):
        """Budget parametres <= 5% par rapport au CausalTransformer S3."""
        from peplib.models.transformer import CausalTransformer
        ar = CausalTransformer(vocab_size=23, embed_dim=128, n_heads=4, n_layers=4, ffn_dim=512, max_len=52)
        diff = BidirectionalTransformer(vocab_size=V_DIFF, embed_dim=128, n_heads=4, n_layers=4, ffn_dim=512, max_len=51)
        rel_diff = abs(diff.count_parameters() - ar.count_parameters()) / ar.count_parameters()
        assert rel_diff <= 0.05, f"Ecart de parametres {rel_diff:.2%} > 5%"
