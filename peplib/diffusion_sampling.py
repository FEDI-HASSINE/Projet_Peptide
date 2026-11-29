"""
peplib/diffusion_sampling.py -- Echantillonnage ancestral exact (T78).

Algorithme
----------
1. x_T = sequence entierement masquee (toutes positions = MASK_ID,
         sauf PAD et BOS qui ne sont jamais masques).
2. Pour t = T, T-1, ..., 1 :
   a. Predire x_0 = model(x_t, t)              -> logits (B, L, V)
   b. Calculer p_theta(x_{t-1} | x_t) via le posterior analytique
      q(x_{t-1} | x_t, x_0) en substituant x_0 par l'espece predite.
   c. Tirer x_{t-1} ~ p_theta(x_{t-1} | x_t)

3. x_0 = x_1 apres la derniere etape.

Reproductibilite : torch.Generator seede par graine.

Reference
---------
Regles de revelation r_t de la diffusion masquee absorbante :
  - Si x_t[i] = v != MASK : x_{t-1}[i] = v  (token deja revele, inchange)
  - Si x_t[i] = MASK      : tirer x_{t-1}[i] selon le posterior :
        p(reveal = x_0[i]) = (ab[t-1] - ab[t]) / (1 - ab[t])
        p(stay MASK)        = (1 - ab[t-1])  / (1 - ab[t])
    ou ab[t] = alpha_bar[t] et x_0 est predit par le modele.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

from peplib.diffusion import (
    linear_schedule,
    MASK_ID,
    PAD_ID,
    BOS_ID,
    EOS_ID,
    V_DIFF,
)
from peplib.tokenizer import decode as ar_decode, PAD_ID as AR_PAD, BOS_ID as AR_BOS


# ---------------------------------------------------------------------------
# Regles de revelation r_t (coeur de l'echantillonnage ancestral)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _reveal_step(
    x_t: torch.Tensor,
    logits_x0: torch.Tensor,
    t_val: int,
    alpha_bar: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Applique la regle de revelation a un seul pas de temps t.

    Parameters
    ----------
    x_t        : LongTensor (B, L)   -- sequences a l'etape t
    logits_x0  : FloatTensor (B, L, V) -- logits de prediction de x_0 par le modele
    t_val      : int                 -- pas de temps courant (t), t >= 1
    alpha_bar  : FloatTensor (T+1,)
    generator  : torch.Generator seede

    Returns
    -------
    x_tm1 : LongTensor (B, L) -- sequences a l'etape t-1
    """
    B, L = x_t.shape
    device = x_t.device

    ab_t   = alpha_bar[t_val].item()
    ab_tm1 = alpha_bar[t_val - 1].item() if t_val > 0 else 1.0
    denom  = max(1.0 - ab_t, 1e-10)

    p_reveal = max((ab_tm1 - ab_t) / denom, 0.0)
    p_stay   = max((1.0 - ab_tm1)  / denom, 0.0)

    # Predire x0 par echantillonnage depuis les logits (argmax ou sampling)
    x0_pred = logits_x0.argmax(dim=-1)   # (B, L) -- argmax deterministe

    x_tm1 = x_t.clone()

    masked_pos = (x_t == MASK_ID)   # (B, L)
    if not masked_pos.any():
        return x_tm1

    # Pour chaque position masquee : tirer Bernoulli(p_reveal)
    # Si revele : x_{t-1} = x0_pred
    # Sinon      : x_{t-1} = MASK
    u = torch.rand(B, L, device=device, generator=generator)
    reveal = masked_pos & (u < p_reveal)
    x_tm1[reveal] = x0_pred[reveal]
    # Les positions masked & ~reveal restent MASK (deja le cas car x_tm1 = x_t.clone())

    return x_tm1


# ---------------------------------------------------------------------------
# Echantillonnage ancestral complet
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_diffusion(
    model: torch.nn.Module,
    n_samples: int,
    T: int,
    max_len: int = 52,
    seed: int = 42,
    device: torch.device | None = None,
    batch_size: int = 64,
    temperature: float = 1.0,
) -> list[str]:
    """Genere n_samples sequences par echantillonnage ancestral exact.

    Parameters
    ----------
    model     : BidirectionalTransformer entraine
    n_samples : nombre de sequences a generer
    T         : nombre de pas de diffusion (doit correspondre au modele entraine)
    max_len   : longueur de la sequence (BOS + AA + EOS + PAD = 52 par defaut)
    seed      : graine pour la reproductibilite
    device    : device PyTorch (CPU si None)
    batch_size: taille du batch pour l'inference
    temperature: temperature pour le sampling de x0 (1.0 = echantillonnage standard)

    Returns
    -------
    sequences : list[str] -- sequences generees (sans BOS/EOS/PAD, AA seulement)
                             Les sequences invalides sont retournees comme '' .
    """
    if device is None:
        device = torch.device("cpu")

    model = model.to(device)
    model.eval()

    alpha_bar = linear_schedule(T)   # (T+1,)

    # Generateur seede (reproductibilite bit-a-bit)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    all_sequences: list[str] = []

    for start in range(0, n_samples, batch_size):
        B = min(batch_size, n_samples - start)

        # ----- Etape 1 : x_T entierement masque -----
        x_t = torch.full((B, max_len), MASK_ID, dtype=torch.long, device=device)

        # BOS et PAD ne sont jamais masques
        x_t[:, 0] = BOS_ID     # position 0 = BOS
        # Les positions PAD restent PAD (elles seront fixees a la fin)
        # Ici on ne connait pas les longueurs ; on laisse tout masque sauf BOS.

        # ----- Etape 2 : boucle de demasquage t = T..1 -----
        for t_val in range(T, 0, -1):
            t_tensor = torch.full((B,), t_val, dtype=torch.long, device=device)

            # Prediction de x0 par le modele
            logits = model(x_t, t_tensor)   # (B, L, V)

            # Appliquer temperature
            if temperature != 1.0:
                logits = logits / temperature

            # Regle de revelation
            x_t = _reveal_step(x_t, logits, t_val, alpha_bar, gen)

        # x_t est maintenant x_0 (apres toutes les etapes)
        x_final = x_t   # (B, max_len)

        # ----- Etape 3 : decoder les sequences -----
        for b in range(B):
            ids = x_final[b].cpu().tolist()
            try:
                seq = ar_decode(ids)
                all_sequences.append(seq)
            except (ValueError, Exception):
                all_sequences.append("")

    return all_sequences


# ---------------------------------------------------------------------------
# Utilitaire : charger modele depuis checkpoint et generer
# ---------------------------------------------------------------------------

def sample_from_checkpoint(
    checkpoint_path: str | Path,
    n_samples: int = 1000,
    seed: int = 42,
    temperature: float = 1.0,
    device: str = "cpu",
) -> list[str]:
    """Charge un checkpoint et genere n_samples sequences.

    Parameters
    ----------
    checkpoint_path : chemin vers best.pt
    n_samples       : nombre de sequences
    seed            : graine
    temperature     : temperature d'echantillonnage
    device          : 'cpu' ou 'cuda'

    Returns
    -------
    sequences : list[str]
    """
    from peplib.models.bidirectional import BidirectionalTransformer

    dev = torch.device(device)
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    cfg  = ckpt.get("config", {})

    def _cfg(c, *keys, default=None):
        obj = c
        for k in keys:
            if not isinstance(obj, dict) or k not in obj:
                return default
            obj = obj[k]
        return obj

    T = _cfg(cfg, "diffusion", "T", default=50)

    model = BidirectionalTransformer(
        vocab_size=_cfg(cfg, "model", "vocab_size", default=24),
        embed_dim =_cfg(cfg, "model", "d_model",    default=128),
        n_heads   =_cfg(cfg, "model", "n_heads",    default=4),
        n_layers  =_cfg(cfg, "model", "n_layers",   default=4),
        ffn_dim   =_cfg(cfg, "model", "d_ff",       default=512),
        dropout   =0.0,                               # desactiver dropout en inference
        max_len   =_cfg(cfg, "model", "max_len",    default=52),
    ).to(dev)

    model.load_state_dict(ckpt["model_state"])

    return sample_diffusion(
        model, n_samples=n_samples, T=T, seed=seed,
        temperature=temperature, device=dev,
    )


# ---------------------------------------------------------------------------
# Ablation sur T (Dimanche matin)
# ---------------------------------------------------------------------------

def ablation_T(
    model: torch.nn.Module,
    val_loader,
    T_values: Sequence[int] = (10, 25, 100),
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[int, float]:
    """Evalue le NELBO de validation pour differentes valeurs de T.

    Utilise les poids w_t et le schedule lineaire de chaque T.
    Le modele est FIGE (pas de re-entrainement).

    Parameters
    ----------
    model      : BidirectionalTransformer entraine
    val_loader : DataLoader de validation (retourne {'x0': ...})
    T_values   : liste des valeurs de T a tester
    seed       : graine pour la reproductibilite du tirage de t
    device     : device PyTorch

    Returns
    -------
    results : dict {T_val -> nelbo_val_moyen}
    """
    from peplib.diffusion import compute_weights

    if device is None:
        device = torch.device("cpu")

    model = model.to(device)
    model.eval()

    results = {}
    for T_val in T_values:
        alpha_bar = linear_schedule(T_val)
        weights   = compute_weights(T_val)

        total_loss, n_batches = 0.0, 0
        torch.manual_seed(seed)   # reproductibilite

        with torch.no_grad():
            for batch in val_loader:
                x0 = batch["x0"].to(device)
                B  = x0.shape[0]

                # Tirer t ~ Uniform{1..T_val}
                t = torch.randint(1, T_val + 1, (B,), device=device)

                # Corrompre x0 -> x_t
                from peplib.diffusion import q_forward
                x_t = q_forward(x0, t, alpha_bar.to(device))

                # Prediction du modele (utilise T_val pour l'embedding temporel)
                logits = model(x_t, t)

                # Loss sur positions masquees
                from peplib.diffusion import MASK_ID, PAD_ID
                masked_pos  = (x_t == MASK_ID)
                non_pad_pos = (x0 != PAD_ID)
                active      = masked_pos & non_pad_pos

                if not active.any():
                    continue

                import torch.nn.functional as F
                logits_flat = logits[active]
                target_flat = x0[active]
                ce = F.cross_entropy(logits_flat, target_flat, reduction="none")
                w  = weights[t - 1].to(device)
                b_idx = active.nonzero(as_tuple=True)[0]
                loss = (ce * w[b_idx]).mean()
                total_loss += loss.item()
                n_batches  += 1

        results[T_val] = total_loss / max(n_batches, 1)
        print(f"[ablation_T] T={T_val:>4} -> nelbo_val = {results[T_val]:.4f}")

    return results
