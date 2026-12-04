"""
peplib/diffusion.py -- Schedule lineaire, matrices Q_t D3PM (absorbante et uniforme),
Q_bar_t, processus forward, posterior matriciel et analytique, poids w_t (T73).

Cadre de reference : Austin et al., Structured Denoising Diffusion Models in
Discrete State-Spaces (D3PM), NeurIPS 2021.

Vocabulaire de diffusion : V_DIFF = 24 tokens (peplib/tokenizer_diffusion.py).
  IDs 0..19 : 20 acides amines canoniques
  ID 20     : PAD_ID (jamais masque, ligne/colonne identite dans Q_t)
  ID 21     : BOS_ID (jamais masque, ligne/colonne identite dans Q_t)
  ID 22     : EOS_ID (masquable)
  ID 23     : MASK_ID (etat absorbant dans la variante absorbing)

Schedule lineaire :
  alpha_bar[t] = 1 - t/T    (alpha_bar[0] = 1, alpha_bar[T] = 0)

Variantes de transition Q_t :
  - absorbing : Q_t = alpha_t I + (1 - alpha_t) * 1 * e_MASK^T
  - uniform   : Q_t = alpha_t I + (1 - alpha_t) * (1 / V_mask) * 1 * 1_mask^T
                (masse repartie uniquement sur les 21 tokens masquables : 20 AA + EOS)
  Dans les deux cas, PAD et BOS restent l'identite (lignes et colonnes).
"""
from __future__ import annotations

import argparse

import torch

try:
    from peplib.tokenizer_diffusion import (  # type: ignore[import]
        V_DIFF,
        MASK_ID,
        PAD_ID as _PAD_ID,
        BOS_ID as _BOS_ID,
        EOS_ID as _EOS_ID,
    )
    _PAD_ID_DIFF = _PAD_ID
    _BOS_ID_DIFF = _BOS_ID
    _EOS_ID_DIFF = _EOS_ID
except ImportError:
    V_DIFF = 24
    MASK_ID = 23
    _PAD_ID_DIFF = 20
    _BOS_ID_DIFF = 21
    _EOS_ID_DIFF = 22

PAD_ID = _PAD_ID_DIFF
BOS_ID = _BOS_ID_DIFF
EOS_ID = _EOS_ID_DIFF

# Positions jamais masquees (protocole T70 / T72)
_NEVER_MASK = (PAD_ID, BOS_ID)
VALID_TRANSITIONS = ("absorbing", "uniform")


# ---------------------------------------------------------------------------
# Schedule lineaire
# ---------------------------------------------------------------------------

def linear_schedule(T: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Retourne alpha_bar: Tensor[T+1] avec alpha_bar[t] = 1 - t/T.

    alpha_bar[0] = 1.0  (aucun masquage, distribution originale)
    alpha_bar[T] = 0.0  (corruption maximale)
    """
    if T <= 0:
        raise ValueError(f"T doit etre > 0, recu T={T}")
    t = torch.arange(T + 1, dtype=dtype)
    return 1.0 - t / T


# ---------------------------------------------------------------------------
# Matrices de transition Q_t et Q_bar_t (D3PM)
# ---------------------------------------------------------------------------

def _maskable_ids(
    V: int,
    mask_id: int = MASK_ID,
    protected_ids: tuple[int, ...] = _NEVER_MASK,
) -> list[int]:
    """Liste des identifiants eligibles a la corruption (20 AA + EOS par defaut)."""
    excluded = set(protected_ids) | {mask_id}
    return [i for i in range(V) if i not in excluded]


def transition_matrix(
    kind: str,
    alpha_t: float,
    V: int = V_DIFF,
    mask_id: int = MASK_ID,
    protected_ids: tuple[int, ...] = _NEVER_MASK,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Construit une matrice de transition stochastique Q_t (V x V).

    Parameters
    ----------
    kind          : 'absorbing' ou 'uniform'.
    alpha_t       : probabilite de maintien sur le pas t (dans [0, 1]).
    V             : taille du vocabulaire (defaut V_DIFF=24).
    mask_id       : identifiant du token MASK.
    protected_ids : tokens dont ligne et colonne restent l'identite (PAD, BOS).
    dtype         : precision (float64 recommande pour tests a 1e-12).
    """
    if kind not in VALID_TRANSITIONS:
        raise ValueError(f"kind invalide {kind!r}, attendu dans {VALID_TRANSITIONS}")
    if not (0.0 <= alpha_t <= 1.0):
        raise ValueError(f"alpha_t doit etre dans [0, 1], recu {alpha_t}")

    Q = torch.zeros((V, V), dtype=dtype)
    maskable = _maskable_ids(V, mask_id=mask_id, protected_ids=protected_ids)

    # Lignes et colonnes PAD / BOS = identite
    for pid in protected_ids:
        if 0 <= pid < V:
            Q[pid, pid] = 1.0

    # Etat MASK : absorbant (1 sur la diagonale) ; inerte en uniforme
    if 0 <= mask_id < V:
        Q[mask_id, mask_id] = 1.0

    if kind == "absorbing":
        for i in maskable:
            Q[i, i] = alpha_t
            Q[i, mask_id] = 1.0 - alpha_t
    else:  # uniform
        v_mask = len(maskable)
        if v_mask == 0:
            raise ValueError("Aucun token masquable pour la transition uniforme")
        off_diag = (1.0 - alpha_t) / v_mask
        for i in maskable:
            for j in maskable:
                Q[i, j] = off_diag
            Q[i, i] += alpha_t

    return Q


def build_Qt_matrices(
    T: int,
    V: int = V_DIFF,
    kind: str = "absorbing",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Retourne Qt: Tensor[T, V, V] -- matrices de transition a un pas.

    Qt[s, i, j] = P(x_t = j | x_{t-1} = i), s = t-1 (t de 1 a T).
    Chaque ligne somme a 1. Les lignes et colonnes PAD et BOS sont l'identite.
    """
    alpha_bar = linear_schedule(T, dtype=torch.float64)
    # alpha_t[t] = alpha_bar[t] / alpha_bar[t-1] pour t=1..T
    alpha_step = alpha_bar[1:] / alpha_bar[:-1].clamp(min=1e-15)

    mats = [
        transition_matrix(kind=kind, alpha_t=float(alpha_step[s].item()), V=V, dtype=dtype)
        for s in range(T)
    ]
    return torch.stack(mats, dim=0)


def build_Qbar_matrices(
    T: int,
    V: int = V_DIFF,
    kind: str = "absorbing",
    Qt: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Retourne Qbar: Tensor[T+1, V, V] avec Qbar[0] = I et Qbar[t] = Q_1 ... Q_t."""
    if Qt is None:
        Qt = build_Qt_matrices(T=T, V=V, kind=kind, dtype=dtype)
    else:
        dtype = Qt.dtype
        V = Qt.shape[-1]
        T = Qt.shape[0]

    qbar = torch.empty((T + 1, V, V), dtype=dtype, device=Qt.device)
    qbar[0] = torch.eye(V, dtype=dtype, device=Qt.device)
    for t in range(1, T + 1):
        qbar[t] = qbar[t - 1] @ Qt[t - 1]
    return qbar


# ---------------------------------------------------------------------------
# Processus forward q(x_t | x_0) via Q_bar_t et raccourci absorbant
# ---------------------------------------------------------------------------

def q_sample(
    x0: torch.Tensor,
    t: torch.Tensor | int,
    kind: str = "absorbing",
    T: int = 50,
    Qbar: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Echantillonne x_t ~ q(x_t | x_0) a partir de la matrice cumulee Q_bar_t.

    A t = 0, renvoie x0 strictement inchange.
    PAD et BOS ne sont jamais modifies.
    """
    if kind not in VALID_TRANSITIONS:
        raise ValueError(f"kind invalide {kind!r}, attendu dans {VALID_TRANSITIONS}")

    B, L = x0.shape
    device = x0.device
    if isinstance(t, int):
        t_tensor = torch.full((B,), t, dtype=torch.long, device=device)
    else:
        t_tensor = t.to(device=device, dtype=torch.long)

    if ((t_tensor < 0) | (t_tensor > T)).any():
        raise ValueError(f"t doit etre dans [0, {T}]")

    if (t_tensor == 0).all():
        return x0.clone()

    if Qbar is None:
        Qbar = build_Qbar_matrices(T=T, V=V_DIFF, kind=kind, dtype=torch.float64).to(device)
    else:
        Qbar = Qbar.to(device)

    # Lecture des probabilites q(x_t | x_0) directement depuis Qbar[t, x0]
    t_exp = t_tensor.unsqueeze(1).expand(B, L)
    probs = Qbar[t_exp, x0].reshape(-1, Qbar.shape[-1]).float().clamp(min=0.0)
    drawn = torch.multinomial(probs, num_samples=1, generator=generator).reshape(B, L)

    # Garantir t=0 strictement inchange et PAD/BOS jamais modifies
    x_t = drawn.clone()
    zero_mask = (t_tensor == 0).unsqueeze(1).expand(B, L)
    x_t[zero_mask] = x0[zero_mask]
    for special_id in _NEVER_MASK:
        special = (x0 == special_id)
        x_t[special] = x0[special]
    return x_t


def q_forward(
    x0: torch.Tensor,
    t: torch.Tensor,
    alpha_bar: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Processus forward absorbant : masque chaque token masquable avec proba 1 - alpha_bar[t].

    PAD et BOS ne sont jamais masques. A t = 0 (alpha_bar[0] = 1), x0 est inchange.
    """
    B, L = x0.shape
    device = x0.device

    keep_prob = alpha_bar[t].to(device)
    u = torch.rand(B, L, device=device, generator=generator)
    should_mask = (u >= keep_prob.unsqueeze(1)) & (t.to(device) > 0).unsqueeze(1)

    never_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
    for special_id in _NEVER_MASK:
        never_mask |= (x0 == special_id)
    should_mask = should_mask & ~never_mask

    x_t = x0.clone()
    x_t[should_mask] = MASK_ID
    return x_t


# ---------------------------------------------------------------------------
# Posterior analytique et matriciel q(x_{t-1} | x_t, x_0)
# ---------------------------------------------------------------------------

def q_posterior_matrix(
    x_t: torch.Tensor,
    x0: torch.Tensor,
    t: torch.Tensor,
    Qt: torch.Tensor,
    Qbar: torch.Tensor,
) -> torch.Tensor:
    """Posterior matriciel D3PM q(x_{t-1} | x_t, x_0) pour toute matrice Q_t.

    Formule (Austin et al., 2021) :
      q(x_{t-1} = k | x_t = j, x_0 = i) = Q_t[k, j] * Q_bar_{t-1}[i, k] / Q_bar_t[i, j]

    Parameters
    ----------
    x_t  : LongTensor (B, L)
    x0   : LongTensor (B, L)
    t    : LongTensor (B,) dans {1..T}
    Qt   : Tensor (T, V, V)
    Qbar : Tensor (T+1, V, V)

    Returns
    -------
    probs : Tensor (B, L, V), meme dtype que Qt
    """
    if (t < 1).any() or (t > Qt.shape[0]).any():
        raise ValueError(f"t doit etre dans [1, {Qt.shape[0]}]")

    B, L = x_t.shape
    V = Qt.shape[-1]
    device = x_t.device
    Qt_d = Qt.to(device)
    Qbar_d = Qbar.to(device)

    t_exp = t.to(device).unsqueeze(1).expand(B, L)  # (B, L)
    # Q_t[:, x_t] : probabilite de passer de k a x_t
    # Qt_d[t-1] a shape (B, L, V, V) si indexe -> utilisons l'indexation directe par element
    qt_col = Qt_d[t_exp - 1, :, x_t]      # (B, L, V) -> dim V est k
    qbar_prev = Qbar_d[t_exp - 1, x0, :]  # (B, L, V) -> dim V est k

    unnorm = qt_col * qbar_prev           # (B, L, V)
    denom = unnorm.sum(dim=-1, keepdim=True)

    # Si etat inatteignable (denom == 0), repli deterministe sur x0
    valid = denom > 0
    probs = torch.where(valid, unnorm / denom.clamp(min=1e-30), torch.zeros_like(unnorm))
    if not valid.all():
        fallback = torch.zeros_like(unnorm)
        fallback.scatter_(2, x0.clamp(0, V - 1).unsqueeze(-1), 1.0)
        probs = torch.where(valid, probs, fallback)
    return probs


def q_posterior_probs(
    x_t: torch.Tensor,
    x0: torch.Tensor,
    t: torch.Tensor,
    alpha_bar: torch.Tensor,
) -> torch.Tensor:
    """Raccourci analytique du posterior q(x_{t-1} | x_t, x_0) pour l'etat absorbant MASK.

    Equivalence stricte avec q_posterior_matrix(..., kind='absorbing') verifiee par test.
    """
    B, L = x_t.shape
    V = V_DIFF
    device = x_t.device

    ab_t = alpha_bar[t].to(device)
    ab_tm1 = alpha_bar[(t - 1).clamp(min=0)].to(device)
    denom = (1.0 - ab_t).clamp(min=1e-12)

    p_reveal = ((ab_tm1 - ab_t) / denom).clamp(min=0.0)
    p_stay = ((1.0 - ab_tm1) / denom).clamp(min=0.0)

    probs = torch.zeros(B, L, V, dtype=alpha_bar.dtype, device=device)
    x0_valid = x0.clamp(0, V - 1)
    probs.scatter_(2, x0_valid.unsqueeze(2), 1.0)

    masked_pos = (x_t == MASK_ID)
    if masked_pos.any():
        pr = p_reveal.unsqueeze(1).expand(B, L)
        ps = p_stay.unsqueeze(1).expand(B, L)
        probs[masked_pos] = 0.0
        b_idx, l_idx = masked_pos.nonzero(as_tuple=True)
        x0_at_masked = x0[b_idx, l_idx].clamp(0, V - 1)
        probs[b_idx, l_idx, x0_at_masked] = pr[b_idx, l_idx]
        probs[b_idx, l_idx, MASK_ID] = ps[b_idx, l_idx]

    return probs


# ---------------------------------------------------------------------------
# Poids w_t pour la perte NELBO
# ---------------------------------------------------------------------------

def step_weights(T: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Poids par pas (alpha_{t-1} - alpha_t) / (1 - alpha_t) = 1/t pour t=1..T."""
    alpha_bar = linear_schedule(T, dtype=torch.float64)
    ab_t = alpha_bar[1:]
    ab_tm1 = alpha_bar[:-1]
    denom = (1.0 - ab_t).clamp(min=1e-15)
    return ((ab_tm1 - ab_t) / denom).to(dtype)


def compute_weights(T: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Poids w_t pour l'estimateur Monte Carlo du NELBO sur t ~ U{1..T}.

    w_t = T * (alpha_bar[t-1] - alpha_bar[t]) / (1 - alpha_bar[t]) = T / t.
    Le facteur T compense le tirage uniforme d'un seul pas t parmi T, afin que
    E_{t ~ U{1..T}}[w_t * sum_masked(-log p)] soit une borne superieure de NLL.
    """
    return T * step_weights(T, dtype=dtype)


# ---------------------------------------------------------------------------
# Self-test CLI (Section 11 du guide S4)
# ---------------------------------------------------------------------------

def _self_test() -> None:
    T = 50
    for kind in VALID_TRANSITIONS:
        Qt = build_Qt_matrices(T=T, V=V_DIFF, kind=kind, dtype=torch.float64)
        Qbar = build_Qbar_matrices(T=T, V=V_DIFF, kind=kind, Qt=Qt, dtype=torch.float64)
        row_err = (Qt.sum(dim=-1) - 1.0).abs().max().item()
        assert row_err < 1e-12, f"{kind}: erreur de normalisation {row_err}"
        for pid in _NEVER_MASK:
            assert torch.allclose(Qt[:, pid, pid], torch.ones(T, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(Qbar[3], Qt[0] @ Qt[1] @ Qt[2], atol=1e-12)

    x0 = torch.tensor([[0, 1, 2, EOS_ID, PAD_ID]], dtype=torch.long)
    assert torch.equal(q_sample(x0, 0, kind="absorbing", T=T), x0)
    assert torch.equal(q_sample(x0, 0, kind="uniform", T=T), x0)
    print(f"[diffusion] self-test OK (T={T}, V_DIFF={V_DIFF}, absorbing + uniform, tol=1e-12)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Processus de diffusion D3PM (T73).")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
