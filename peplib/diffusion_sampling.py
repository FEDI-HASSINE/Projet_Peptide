"""
peplib/diffusion_sampling.py -- Echantillonnage ancestral exact D3PM (T78) et ablation T.

Algorithme (variante absorbante, protocole T70) :
  1. x_T = [MASK_ID] * 51 (50 residus + EOS masques, sans BOS).
  2. Pour t = T, T-1, ..., 1 :
     a. logits = model(x_t, t)
     b. Interdire PAD_ID, BOS_ID, MASK_ID dans le tirage de x0_hat.
     c. Tirer x0_hat ~ softmax(logits / temperature) avec torch.Generator seede.
     d. Pour chaque position encore masquee : reveler x0_hat avec proba
        r_t = (alpha_bar[t-1] - alpha_bar[t]) / (1 - alpha_bar[t]) (r_1 = 1).
        Une position revelee n'est jamais re-masquee.
  3. Tronquer au premier EOS_ID predit ; une sequence sans EOS est invalide.

Supporte aussi la variante transition='uniform' via le posterior matriciel D3PM.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from peplib.diffusion import (
    BOS_ID,
    EOS_ID,
    MASK_ID,
    PAD_ID,
    V_DIFF,
    VALID_TRANSITIONS,
    build_Qbar_matrices,
    build_Qt_matrices,
    compute_weights,
    linear_schedule,
    q_forward,
    q_sample,
)
from peplib.diffusion_train import _extract_x0, compute_hybrid_loss
from peplib.filters import REJECTION_CAUSES, classify_sequence
from peplib.models.bidirectional import BidirectionalTransformer
from peplib.tokenizer_diffusion import AA_LIST, MAX_RESIDUES

FORBIDDEN_DIFF_IDS = (PAD_ID, BOS_ID, MASK_ID)


def _mask_forbidden_logits(logits: torch.Tensor) -> torch.Tensor:
    """Force PAD, BOS et MASK a -inf avant l'echantillonnage de x_0."""
    masked = logits.clone()
    for fid in FORBIDDEN_DIFF_IDS:
        if 0 <= fid < masked.shape[-1]:
            masked[..., fid] = float("-inf")
    return masked


def _sample_categorical(probs: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Tire un indice par position dans probs (B, L, V) avec torch.Generator."""
    B, L, V = probs.shape
    flat = probs.reshape(B * L, V).clamp(min=0.0)
    row_sums = flat.sum(dim=-1, keepdim=True)
    # Repli uniforme sur tokens valides si ligne degeneree
    flat = torch.where(row_sums > 0, flat / row_sums.clamp(min=1e-12), flat)
    drawn = torch.multinomial(flat, num_samples=1, generator=generator)
    return drawn.reshape(B, L)


# ---------------------------------------------------------------------------
# Pas de revelation (absorbing et uniform)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _reveal_step(
    x_t: torch.Tensor,
    logits_x0: torch.Tensor,
    t_val: int,
    alpha_bar: torch.Tensor,
    generator: torch.Generator,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Applique la regle de revelation r_t sur les positions masquees."""
    B, L = x_t.shape
    device = x_t.device

    masked_pos = (x_t == MASK_ID)
    if not masked_pos.any():
        return x_t.clone()

    safe_logits = _mask_forbidden_logits(logits_x0)
    if temperature <= 0:
        raise ValueError(f"temperature doit etre > 0, recu {temperature}")
    probs_x0 = F.softmax(safe_logits / temperature, dim=-1)
    x0_hat = _sample_categorical(probs_x0, generator)

    x_tm1 = x_t.clone()
    if t_val <= 1:
        x_tm1[masked_pos] = x0_hat[masked_pos]
        return x_tm1

    ab_t = float(alpha_bar[t_val].item())
    ab_tm1 = float(alpha_bar[t_val - 1].item())
    denom = max(1.0 - ab_t, 1e-12)
    r_t = max(min((ab_tm1 - ab_t) / denom, 1.0), 0.0)

    u = torch.rand(B, L, device=device, generator=generator)
    reveal = masked_pos & (u < r_t)
    x_tm1[reveal] = x0_hat[reveal]
    return x_tm1


@torch.no_grad()
def _uniform_reverse_step(
    x_t: torch.Tensor,
    logits_x0: torch.Tensor,
    t_val: int,
    Qt: torch.Tensor,
    Qbar: torch.Tensor,
    generator: torch.Generator,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Pas inverse D3PM pour transition='uniform'."""
    if temperature <= 0:
        raise ValueError(f"temperature doit etre > 0, recu {temperature}")
    safe_logits = _mask_forbidden_logits(logits_x0)
    p_x0 = F.softmax(safe_logits.float() / temperature, dim=-1)

    if t_val <= 1:
        return _sample_categorical(p_x0, generator)

    B, L = x_t.shape
    Qt_d = Qt.to(device=x_t.device, dtype=torch.float32)
    Qbar_d = Qbar.to(device=x_t.device, dtype=torch.float32)

    qbar_t_col = Qbar_d[t_val, :, x_t].permute(1, 2, 0).clamp(min=1e-12)  # Wait: index carefully
    # Qbar_d[t_val] is (V, V) -> indexing [:, x_t] produces (V, B, L)
    qbar_t_col = Qbar_d[t_val][:, x_t].permute(1, 2, 0).clamp(min=1e-12)  # (B, L, V_i)
    qbar_prev = Qbar_d[t_val - 1]                                         # (V_i, V_k)
    qt_col = Qt_d[t_val - 1][:, x_t].permute(1, 2, 0)                     # (B, L, V_k)

    weighted_prev = torch.einsum("bli,ik->blk", p_x0 / qbar_t_col, qbar_prev)
    p_post = qt_col * weighted_prev
    for fid in FORBIDDEN_DIFF_IDS:
        p_post[..., fid] = 0.0
    p_post = p_post / p_post.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return _sample_categorical(p_post, generator)


# ---------------------------------------------------------------------------
# Decodage avec regle de longueur gelee (T70)
# ---------------------------------------------------------------------------

def decode_diffusion_tokens(ids: Sequence[int]) -> tuple[str | None, str | None]:
    """Decode une sequence generee : tronque au premier EOS_ID.

    Une sequence sans EOS_ID ou contenant PAD/BOS/MASK avant EOS est invalide.
    """
    seq_ids = list(ids)
    if EOS_ID not in seq_ids:
        return None, "no_eos"
    eos_idx = seq_ids.index(EOS_ID)
    prefix = seq_ids[:eos_idx]
    if any(tok not in range(len(AA_LIST)) for tok in prefix):
        return None, "invalid_token"
    return "".join(AA_LIST[tok] for tok in prefix), None


# ---------------------------------------------------------------------------
# Echantillonnage ancestral complet
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_diffusion_with_stats(
    model: torch.nn.Module,
    n_samples: int,
    T: int,
    max_len: int = MAX_RESIDUES + 1,
    seed: int = 42,
    device: torch.device | None = None,
    batch_size: int = 64,
    temperature: float = 1.0,
    transition: str = "absorbing",
) -> dict[str, Any]:
    """Genere n_samples sequences par echantillonnage ancestral et retourne les statistiques."""
    if transition not in VALID_TRANSITIONS:
        raise ValueError(f"transition invalide {transition!r}")
    if device is None:
        device = torch.device("cpu")

    model = model.to(device)
    model.eval()

    alpha_bar = linear_schedule(T)
    Qt = build_Qt_matrices(T=T, V=V_DIFF, kind="uniform", dtype=torch.float64) if transition == "uniform" else None
    Qbar = build_Qbar_matrices(T=T, V=V_DIFF, kind="uniform", Qt=Qt, dtype=torch.float64) if transition == "uniform" else None

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Compteur reel d'appels au reseau (T84)
    call_counter = {"n": 0}

    def _hook(_mod, _inp):
        call_counter["n"] += 1

    hook = model.register_forward_pre_hook(_hook)

    all_decoded: list[str] = []
    valid_sequences: list[str] = []
    raw_tokens: list[list[int]] = []
    rejets: dict[str, int] = {"no_eos": 0, "invalid_token": 0, **{c: 0 for c in REJECTION_CAUSES}}

    maskable_ids = torch.tensor(
        [i for i in range(V_DIFF) if i not in FORBIDDEN_DIFF_IDS],
        dtype=torch.long,
        device=device,
    )

    try:
        for start in range(0, n_samples, batch_size):
            B = min(batch_size, n_samples - start)

            if transition == "absorbing":
                x_t = torch.full((B, max_len), MASK_ID, dtype=torch.long, device=device)
            else:
                idx = torch.randint(0, len(maskable_ids), (B, max_len), device=device, generator=gen)
                x_t = maskable_ids[idx]

            for t_val in range(T, 0, -1):
                t_tensor = torch.full((B,), t_val, dtype=torch.long, device=device)
                logits = model(x_t, t_tensor)
                if transition == "absorbing":
                    x_t = _reveal_step(x_t, logits, t_val, alpha_bar, gen, temperature=temperature)
                else:
                    assert Qt is not None and Qbar is not None
                    x_t = _uniform_reverse_step(x_t, logits, t_val, Qt, Qbar, gen, temperature=temperature)

            for b in range(B):
                row_ids = x_t[b].cpu().tolist()
                raw_tokens.append(row_ids)
                seq, dec_err = decode_diffusion_tokens(row_ids)
                if dec_err is not None or seq is None:
                    rejets[dec_err or "invalid_token"] += 1
                    all_decoded.append("")
                    continue
                all_decoded.append(seq)
                cause = classify_sequence(seq)
                if cause is None:
                    valid_sequences.append(seq)
                else:
                    rejets[cause] = rejets.get(cause, 0) + 1
    finally:
        hook.remove()

    return {
        "sequences": valid_sequences,
        "all_decoded": all_decoded,
        "raw_tokens": raw_tokens,
        "n_requested": n_samples,
        "n_valid": len(valid_sequences),
        "taux_validite_brut": len(valid_sequences) / max(n_samples, 1),
        "rejets": rejets,
        "n_forward_calls": call_counter["n"],
        "passes_per_seq": T,
    }


@torch.no_grad()
def sample_diffusion(
    model: torch.nn.Module,
    n_samples: int,
    T: int,
    max_len: int = MAX_RESIDUES + 1,
    seed: int = 42,
    device: torch.device | None = None,
    batch_size: int = 64,
    temperature: float = 1.0,
    transition: str = "absorbing",
) -> list[str]:
    """Genere n_samples sequences decodees (chaine vide '' si sans EOS ou invalide)."""
    stats = sample_diffusion_with_stats(
        model=model,
        n_samples=n_samples,
        T=T,
        max_len=max_len,
        seed=seed,
        device=device,
        batch_size=batch_size,
        temperature=temperature,
        transition=transition,
    )
    return stats["all_decoded"]


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[BidirectionalTransformer, dict[str, Any]]:
    """Charge un BidirectionalTransformer et sa configuration depuis un checkpoint."""
    dev = torch.device(device)
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    cfg = ckpt.get("config", {})

    def _get(c: dict, *keys: str, default: Any = None) -> Any:
        obj: Any = c
        for k in keys:
            if not isinstance(obj, dict) or k not in obj:
                return default
            obj = obj[k]
        return obj

    model = BidirectionalTransformer(
        vocab_size=_get(cfg, "model", "vocab_size", default=V_DIFF),
        embed_dim=_get(cfg, "model", "d_model", default=128),
        n_heads=_get(cfg, "model", "n_heads", default=4),
        n_layers=_get(cfg, "model", "n_layers", default=4),
        ffn_dim=_get(cfg, "model", "d_ff", default=512),
        dropout=0.0,
        max_len=_get(cfg, "model", "max_len", default=MAX_RESIDUES + 1),
        pad_id=PAD_ID,
    ).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, cfg


def sample_from_checkpoint(
    checkpoint_path: str | Path,
    n_samples: int = 1000,
    seed: int = 42,
    temperature: float = 1.0,
    device: str = "cpu",
) -> list[str]:
    """Charge un checkpoint et genere n_samples sequences."""
    model, cfg = load_model_from_checkpoint(checkpoint_path, device=device)
    diff_cfg = cfg.get("diffusion", {})
    T = int(diff_cfg.get("T", 50))
    transition = str(diff_cfg.get("transition", "absorbing"))
    max_len = int(cfg.get("model", {}).get("max_len", MAX_RESIDUES + 1))

    return sample_diffusion(
        model,
        n_samples=n_samples,
        T=T,
        max_len=max_len,
        seed=seed,
        temperature=temperature,
        device=torch.device(device),
        transition=transition,
    )


# ---------------------------------------------------------------------------
# Ablation sur T (validation uniquement, avec budget consigne)
# ---------------------------------------------------------------------------

@torch.no_grad()
def ablation_T_detailed(
    model: torch.nn.Module,
    val_loader: Any,
    T_values: Sequence[int] = (10, 25, 50, 100),
    seed: int = 42,
    device: torch.device | None = None,
    transition: str = "absorbing",
    seeds: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Evalue NELBO val et budget pour plusieurs valeurs de T (modele fige).

    Un tirage Monte-Carlo par valeur de T ne suffit pas : chaque valeur de T est
    repetee sur seeds (par defaut (seed,)). La colonne ``repetition`` numerote
    les tirages 1..len(seeds) et la colonne ``seed`` donne la graine du tirage.
    """
    if device is None:
        device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    seed_values = tuple(int(s) for s in seeds) if seeds is not None else (int(seed),)
    if not seed_values:
        raise ValueError("seeds doit contenir au moins une graine")

    rows: list[dict[str, Any]] = []
    for T_val in T_values:
        for repetition, seed_val in enumerate(seed_values, start=1):
            t0 = time.perf_counter()
            alpha_bar = linear_schedule(T_val)
            weights = compute_weights(T_val)
            Qt = build_Qt_matrices(T_val, V=V_DIFF, kind=transition, dtype=torch.float64) if transition == "uniform" else None
            Qbar = build_Qbar_matrices(T_val, V=V_DIFF, kind=transition, Qt=Qt, dtype=torch.float64) if transition == "uniform" else None

            gen = torch.Generator(device=device)
            gen.manual_seed(seed_val)

            calls = {"n": 0}
            hook = model.register_forward_pre_hook(lambda _m, _i: calls.__setitem__("n", calls["n"] + 1))

            sum_tok, sum_seq, n_batches = 0.0, 0.0, 0
            try:
                for batch in val_loader:
                    x0 = _extract_x0(batch).to(device)
                    _, nelbo_tok, nelbo_seq, _ = compute_hybrid_loss(
                        model=model,
                        x0=x0,
                        T=T_val,
                        alpha_bar=alpha_bar,
                        weights=weights,
                        device=device,
                        transition=transition,
                        lambda_ce=0.0,
                        Qt=Qt,
                        Qbar=Qbar,
                        generator=gen,
                    )
                    sum_tok += nelbo_tok.item()
                    sum_seq += nelbo_seq.item()
                    n_batches += 1
            finally:
                hook.remove()

            elapsed = time.perf_counter() - t0
            nelbo_tok_avg = sum_tok / max(n_batches, 1)
            nelbo_seq_avg = sum_seq / max(n_batches, 1)
            rows.append({
                "T": T_val,
                "transition": transition,
                "repetition": repetition,
                "seed": seed_val,
                "nelbo_val": round(nelbo_seq_avg, 6),
                "nelbo_val_per_token": round(nelbo_tok_avg, 6),
                "n_forward_calls_eval": calls["n"],
                "sampling_calls_per_seq": T_val,
                "elapsed_s": round(elapsed, 3),
            })
            print(
                f"[ablation_T] T={T_val:>4} rep={repetition} seed={seed_val} -> "
                f"nelbo_val_per_token={nelbo_tok_avg:.4f} | calls_per_seq={T_val} | {elapsed:.2f}s"
            )
    return rows


def ablation_T(
    model: torch.nn.Module,
    val_loader: Any,
    T_values: Sequence[int] = (10, 25, 100),
    seed: int = 42,
    device: torch.device | None = None,
    transition: str = "absorbing",
) -> dict[int, float]:
    """Retourne {T_val -> nelbo_val_per_token} sur validation."""
    rows = ablation_T_detailed(
        model=model,
        val_loader=val_loader,
        T_values=T_values,
        seed=seed,
        device=device,
        transition=transition,
    )
    return {int(r["T"]): float(r["nelbo_val_per_token"]) for r in rows}
