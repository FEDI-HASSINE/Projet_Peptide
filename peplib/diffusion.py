"""
peplib/diffusion.py -- Schedule lineaire, matrices Q_t, processus forward/posterior,
poids w_t pour la diffusion masquee (T73).

Vocabulaire de diffusion : V_DIFF = 24 tokens.
  IDs 0..22 : identiques au tokenizer AR (PAD=0, BOS=1, EOS=2, 20 AA = 3..22)
  ID 23      : MASK_ID -- etat absorbant de la diffusion

Propriete fondamentale : MASK est un etat absorbant.
  q(x_t = MASK | x_{t-1} = MASK) = 1

Schedule lineaire :
  alpha_bar[t] = 1 - t/T    (alpha_bar[0] = 1, alpha_bar[T] = 0)

Forward :
  q(x_t = MASK | x_0 = v) = 1 - alpha_bar[t]   (v != MASK)
  q(x_t = v    | x_0 = v) = alpha_bar[t]

Posterior (analytique, pour le NELBO) :
  q(x_{t-1} | x_t, x_0) est tractable.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constantes du vocabulaire de diffusion
# (importees depuis tokenizer_diffusion si disponible, sinon valeurs de
# reference conformes au protocole T71 / S4)
# ---------------------------------------------------------------------------

try:
    from peplib.tokenizer_diffusion import (  # type: ignore[import]
        V_DIFF, MASK_ID,
        PAD_ID as _PAD_ID,
        BOS_ID as _BOS_ID,
        EOS_ID as _EOS_ID,
    )
    _PAD_ID_DIFF = _PAD_ID
    _BOS_ID_DIFF = _BOS_ID
    _EOS_ID_DIFF = _EOS_ID
except ImportError:
    # Fallback -- valeurs de reference du protocole S4
    V_DIFF  = 24
    MASK_ID = 23
    _PAD_ID_DIFF = 0
    _BOS_ID_DIFF = 1
    _EOS_ID_DIFF = 2

PAD_ID = _PAD_ID_DIFF
BOS_ID = _BOS_ID_DIFF
EOS_ID = _EOS_ID_DIFF

# Positions jamais masquees (protocole T72)
_NEVER_MASK = {PAD_ID, BOS_ID}


# ---------------------------------------------------------------------------
# Schedule lineaire
# ---------------------------------------------------------------------------

def linear_schedule(T: int) -> torch.Tensor:
    """Retourne alpha_bar: FloatTensor[T+1].

    alpha_bar[t] = 1 - t/T
      alpha_bar[0] = 1.0  (aucun masquage, distribution originale)
      alpha_bar[T] = 0.0  (tout masque)

    Parameters
    ----------
    T : int -- nombre de pas de diffusion (protocole : T = 50)

    Returns
    -------
    alpha_bar : Tensor[T+1], dtype=float32
    """
    if T <= 0:
        raise ValueError(f"T doit etre > 0, recu T={T}")
    t = torch.arange(T + 1, dtype=torch.float32)
    return 1.0 - t / T


# ---------------------------------------------------------------------------
# Matrices de transition Q_t (V_DIFF x V_DIFF)
# ---------------------------------------------------------------------------

def build_Qt_matrices(T: int, V: int = V_DIFF) -> torch.Tensor:
    """Retourne Qt: FloatTensor[T, V, V] -- matrices de transition a un pas.

    Qt[s, i, j] = P(x_t = j | x_{t-1} = i),  s = t-1 (indexation 0-based, t de 1 a T).

    Pour i != MASK_ID :
        Qt[s, i, i]       = alpha_t[t]       (token reste inchange)
        Qt[s, i, MASK_ID] = 1 - alpha_t[t]   (token se masque)

    Pour i == MASK_ID (etat absorbant) :
        Qt[s, MASK_ID, MASK_ID] = 1

    alpha_t[t] = alpha_bar[t] / alpha_bar[t-1]  (ratio des cumulatifs)

    Parameters
    ----------
    T : int -- nombre de pas
    V : int -- taille du vocabulaire de diffusion (default V_DIFF=24)

    Returns
    -------
    Qt : Tensor[T, V, V], dtype=float32
         Chaque ligne somme a 1 (matrice stochastique).
    """
    alpha_bar = linear_schedule(T)                      # (T+1,)
    # alpha_t = alpha_bar[t] / alpha_bar[t-1], t=1..T
    # alpha_bar[0] = 1, donc alpha_t[1] = alpha_bar[1]
    alpha_t = alpha_bar[1:] / alpha_bar[:-1].clamp(min=1e-10)  # (T,)

    Qt = torch.zeros(T, V, V)

    non_mask_ids = [i for i in range(V) if i != MASK_ID]

    for i in non_mask_ids:
        Qt[:, i, i]       = alpha_t            # reste soi-meme
        Qt[:, i, MASK_ID] = 1.0 - alpha_t     # se masque

    Qt[:, MASK_ID, MASK_ID] = 1.0             # etat absorbant

    return Qt  # (T, V, V)


# ---------------------------------------------------------------------------
# Processus forward q(x_t | x_0)
# ---------------------------------------------------------------------------

def q_forward(
    x0: torch.Tensor,
    t: torch.Tensor,
    alpha_bar: torch.Tensor,
) -> torch.Tensor:
    """Applique le processus forward : masque les tokens avec proba 1 - alpha_bar[t].

    Chaque token (sauf PAD et BOS, qui ne sont jamais masques) est remplace par
    MASK_ID avec probabilite 1 - alpha_bar[t_i], independamment.

    Parameters
    ----------
    x0        : LongTensor (B, L)   -- sequences originales (tokenizer diffusion)
    t         : LongTensor (B,)     -- pas de temps par element du batch, t in {1..T}
    alpha_bar : FloatTensor (T+1,)  -- schedule (retourne par linear_schedule)

    Returns
    -------
    x_t : LongTensor (B, L) -- sequences corrompues
    """
    B, L = x0.shape
    device = x0.device

    # Probabilites de conserver chaque token : alpha_bar[t_i] par element
    keep_prob = alpha_bar[t].to(device)      # (B,)

    # Tirage uniforme pour le masquage
    u = torch.rand(B, L, device=device)                       # (B, L)
    should_mask = u >= keep_prob.unsqueeze(1)                 # (B, L)

    # Ne jamais masquer PAD ni BOS
    never_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
    for special_id in _NEVER_MASK:
        never_mask |= (x0 == special_id)
    should_mask = should_mask & ~never_mask

    x_t = x0.clone()
    x_t[should_mask] = MASK_ID
    return x_t


# ---------------------------------------------------------------------------
# Posterior analytique q(x_{t-1} | x_t, x_0)
# ---------------------------------------------------------------------------

def q_posterior_probs(
    x_t: torch.Tensor,
    x0: torch.Tensor,
    t: torch.Tensor,
    alpha_bar: torch.Tensor,
) -> torch.Tensor:
    """Calcule q(x_{t-1} | x_t, x_0) pour chaque position.

    Derivation (diffusion masquee, etat absorbant MASK) :

    Cas x_t[i] = x0[i]  (token visible) :
        q(x_{t-1}[i] = x0[i] | x_t[i], x0[i]) = 1    (token revelé, ne change pas)

    Cas x_t[i] = MASK  (token masque) :
        q(x_{t-1}[i] = x0[i] | x_t=MASK, x0) = (ab[t-1] - ab[t]) / (1 - ab[t])
        q(x_{t-1}[i] = MASK  | x_t=MASK, x0) = (1 - ab[t-1]) / (1 - ab[t])

    Parameters
    ----------
    x_t       : LongTensor (B, L)
    x0        : LongTensor (B, L)
    t         : LongTensor (B,)   -- valeurs in {1..T}
    alpha_bar : FloatTensor (T+1,)

    Returns
    -------
    probs : FloatTensor (B, L, V_DIFF) -- distribution q(x_{t-1} | x_t, x_0)
    """
    B, L = x_t.shape
    V = V_DIFF
    device = x_t.device

    ab_t   = alpha_bar[t].to(device)       # (B,)
    ab_tm1 = alpha_bar[(t - 1).clamp(min=0)].to(device)  # (B,) -- alpha_bar[t-1]

    # Denominateur : 1 - alpha_bar[t]
    denom = (1.0 - ab_t).clamp(min=1e-10)  # (B,)

    # Proba de reveler x0[i] quand x_t[i] = MASK
    p_reveal = ((ab_tm1 - ab_t) / denom).clamp(min=0.0)   # (B,)
    # Proba de rester MASK quand x_t[i] = MASK
    p_stay   = ((1.0 - ab_tm1) / denom).clamp(min=0.0)    # (B,)

    probs = torch.zeros(B, L, V, device=device)

    # Cas 1 : x_t == x0  (token visible) → x_{t-1} = x0 avec probabilite 1
    visible = (x_t != MASK_ID)                             # (B, L)
    # one-hot sur x0
    probs[visible] = 0.0
    x0_valid = x0.clamp(0, V - 1)
    probs.scatter_(2, x0_valid.unsqueeze(2), 1.0)
    # Les positions non-visibles seront ecrasees ci-dessous

    # Cas 2 : x_t == MASK → distribution mixte (reveal vs stay)
    masked_pos = (x_t == MASK_ID)                          # (B, L)
    if masked_pos.any():
        # p_reveal et p_stay sont par element de batch (B,), broadcast sur L
        pr = p_reveal.unsqueeze(1).expand(B, L)            # (B, L)
        ps = p_stay.unsqueeze(1).expand(B, L)              # (B, L)

        # Reinitialiser les positions masquees
        probs[masked_pos] = 0.0

        # Probabilite de reveler x0
        # On doit deposer pr[b,l] sur la dimension V a l'index x0[b,l]
        # Pour les positions masquees uniquement
        b_idx, l_idx = masked_pos.nonzero(as_tuple=True)
        x0_at_masked = x0[b_idx, l_idx].clamp(0, V - 1)   # ids x0 aux positions masquees
        probs[b_idx, l_idx, x0_at_masked] = pr[b_idx, l_idx]
        probs[b_idx, l_idx, MASK_ID]      = ps[b_idx, l_idx]

    return probs  # (B, L, V_DIFF)


# ---------------------------------------------------------------------------
# Poids w_t pour la perte NELBO
# ---------------------------------------------------------------------------

def compute_weights(T: int) -> torch.Tensor:
    """Retourne w_t: FloatTensor[T] -- poids de la perte NELBO pour t = 1..T.

    Formule MDLM (Masked Diffusion Language Model) :
        w_t = T * (alpha_bar[t-1] - alpha_bar[t]) / (1 - alpha_bar[t])

    Avec le schedule lineaire :
        alpha_bar[t] = 1 - t/T
        alpha_bar[t-1] - alpha_bar[t] = 1/T  (constant)
        1 - alpha_bar[t] = t/T
        => w_t = T * (1/T) / (t/T) = T/t

    Ainsi w_t = T/t :  poids eleve pour les petits t (peu de masquage)
                       poids faible pour les grands t (beaucoup de masquage).

    Returns
    -------
    w : FloatTensor[T] -- w[0] = w_1, ..., w[T-1] = w_T
    """
    alpha_bar = linear_schedule(T)              # (T+1,)
    ab_t   = alpha_bar[1:]                      # alpha_bar[1..T]
    ab_tm1 = alpha_bar[:-1]                     # alpha_bar[0..T-1]
    denom  = (1.0 - ab_t).clamp(min=1e-10)
    w = T * (ab_tm1 - ab_t) / denom            # (T,)
    return w                                    # w[i] correspond a t = i+1
