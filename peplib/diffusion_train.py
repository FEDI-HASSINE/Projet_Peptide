"""
peplib/diffusion_train.py -- Boucle d'entrainement pour la diffusion masquee (T76).

Differences par rapport a peplib/train.py (AR) :
  - Modele bidirectionnel (BidirectionalTransformer) au lieu de CausalTransformer.
  - Perte NELBO ponderee par w_t au lieu de NLL next-token.
  - Le dataset renvoie x0 complet (non decale) : chaque batch corrompt x0 -> x_t.
  - Schema runs.csv etendu : colonnes T, schedule, nelbo_val, n_params, elapsed_s.
  - CORRECTION S3 : en reprise (resume), best_epoch est RESTAURE depuis le checkpoint
    (defaut S3 ou best_epoch restait a 0 apres reprise).

Usage
-----
    python -m peplib.diffusion_train --config configs/diffusion_base.yaml --seed 42
    python -m peplib.diffusion_train --config configs/diffusion_base.yaml --seed 42 --resume
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

from peplib.seed import set_seed
from peplib.datasets import PeptideDataset
from peplib.tokenizer import MAX_LEN
from peplib.traceability import REPO_ROOT, run_metadata
from peplib.diffusion import (
    linear_schedule,
    compute_weights,
    q_forward,
    MASK_ID,
    PAD_ID,
    BOS_ID,
)


# -----------------------------------------------------------------------
# Dataset adapte a la diffusion (renvoie x0 complet, non decale)
# -----------------------------------------------------------------------

class DiffusionPeptideDataset(Dataset):
    """Dataset pour la diffusion masquee.

    Contrairement a PeptideDataset (causal LM), renvoie la sequence x0
    complete (BOS + AA + EOS + PAD) sans decalage. La corruption
    x0 -> x_t est effectuee dynamiquement dans la boucle d'entrainement.

    Parameters
    ----------
    csv_path : str | Path  -- CSV contenant une colonne 'sequence'
    pad_to   : int         -- longueur de remplissage (tokens)
    """

    def __init__(self, csv_path: str | Path, pad_to: int = MAX_LEN) -> None:
        from peplib.tokenizer import encode, pad as tok_pad

        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Split introuvable : {csv_path}")

        import pandas as pd
        df = pd.read_csv(csv_path, dtype=str)
        sequences = df["sequence"].dropna().astype(str).tolist()

        self._pad_to = pad_to
        self._ids: list[list[int]] = []
        skipped = 0
        for seq in sequences:
            try:
                ids = encode(seq)         # BOS + AA + EOS (tokenizer AR, V=23)
                ids = tok_pad(ids, pad_to)
                self._ids.append(ids)
            except ValueError:
                skipped += 1

        if skipped:
            import warnings
            warnings.warn(f"{skipped} sequence(s) ignoree(s) dans {csv_path.name}.")
        if not self._ids:
            raise ValueError(f"Aucune sequence valide dans {csv_path}")

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # x0 : sequence complete (BOS + AA + EOS + PAD), LongTensor (L,)
        return {"x0": torch.tensor(self._ids[idx], dtype=torch.long)}


# -----------------------------------------------------------------------
# Chargement de la config
# -----------------------------------------------------------------------

def _load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _cfg(cfg: dict, *keys, default=None):
    """Acces securise a une cle imbriquee."""
    obj = cfg
    for k in keys:
        if not isinstance(obj, dict) or k not in obj:
            return default
        obj = obj[k]
    return obj


# -----------------------------------------------------------------------
# Construction du modele bidirectionnel
# -----------------------------------------------------------------------

def _build_model(cfg: dict) -> nn.Module:
    from peplib.models.bidirectional import BidirectionalTransformer
    return BidirectionalTransformer(
        vocab_size=_cfg(cfg, "model", "vocab_size", default=24),
        embed_dim =_cfg(cfg, "model", "d_model",    default=128),
        n_heads   =_cfg(cfg, "model", "n_heads",    default=4),
        n_layers  =_cfg(cfg, "model", "n_layers",   default=4),
        ffn_dim   =_cfg(cfg, "model", "d_ff",       default=512),
        dropout   =_cfg(cfg, "model", "dropout",    default=0.1),
        max_len   =_cfg(cfg, "model", "max_len",    default=52),
    )


# -----------------------------------------------------------------------
# DataLoaders
# -----------------------------------------------------------------------

def _make_loaders(cfg: dict, seed: int) -> tuple[DataLoader, DataLoader]:
    train_path = Path(_cfg(cfg, "data", "train", default="data/splits/train_v02.csv"))
    val_path   = Path(_cfg(cfg, "data", "val",   default="data/splits/val_v02.csv"))
    max_len    = _cfg(cfg, "data", "max_len", default=50) + 2  # +BOS+EOS
    batch_size = _cfg(cfg, "train", "batch_size", default=128)

    if not train_path.exists():
        raise FileNotFoundError(f"Split train introuvable : {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Split val introuvable : {val_path}")

    train_ds = DiffusionPeptideDataset(train_path, pad_to=max_len)
    val_ds   = DiffusionPeptideDataset(val_path,   pad_to=max_len)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, drop_last=False, generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, drop_last=False,
    )
    return train_loader, val_loader


# -----------------------------------------------------------------------
# Perte NELBO (une etape)
# -----------------------------------------------------------------------

def _nelbo_step(
    model: nn.Module,
    x0: torch.Tensor,
    T: int,
    alpha_bar: torch.Tensor,
    weights: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Calcule la perte NELBO ponderee pour un batch.

    Pour chaque sequence du batch :
      1. Tire t ~ Uniform{1..T}
      2. Corrompt x0 -> x_t via q_forward
      3. Predit x0_pred = model(x_t, t)
      4. Loss = w_t * CE(x0_pred, x0) sur les positions masquees uniquement

    Parameters
    ----------
    model     : BidirectionalTransformer
    x0        : LongTensor (B, L) -- sequences originales
    T         : int -- nombre de pas de diffusion
    alpha_bar : FloatTensor (T+1,) -- schedule
    weights   : FloatTensor (T,)   -- w_t pour t=1..T
    device    : torch.device

    Returns
    -------
    loss : FloatTensor scalar -- NELBO moyenne sur le batch et les positions masquees
    """
    B, L = x0.shape

    # 1. Tirer t ~ Uniform{1..T} pour chaque element du batch
    t = torch.randint(1, T + 1, (B,), device=device)   # (B,), valeurs dans {1..T}

    # 2. Corrompre x0 -> x_t
    x_t = q_forward(x0, t, alpha_bar.to(device))       # (B, L)

    # 3. Prediction de x0 par le modele
    logits = model(x_t, t)                              # (B, L, V_diff)

    # 4. Perte CE uniquement sur les positions masquees
    # Ignorer PAD dans x0 et les positions non-masquees dans x_t
    masked_pos  = (x_t == MASK_ID)                     # (B, L)
    non_pad_pos = (x0 != PAD_ID)                       # (B, L)
    active      = masked_pos & non_pad_pos              # (B, L)

    if not active.any():
        # Cas degenere (aucune position masquee) : pas de loss
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Flatten pour CrossEntropyLoss
    V = logits.shape[2]
    logits_flat = logits[active]       # (N_masked, V)
    target_flat = x0[active]           # (N_masked,)

    ce = F.cross_entropy(logits_flat, target_flat, reduction="none")  # (N_masked,)

    # Poids w_t : un poids par element du batch, broadcast sur les positions masquees
    # active.sum(dim=1) = nombre de positions masquees par sequence
    w_per_elem = weights[t - 1].to(device)  # (B,), t-1 car weights[i] = w_{i+1}

    # Associer chaque position masquee a son poids w_t
    b_idx = active.nonzero(as_tuple=True)[0]  # indices de batch des positions actives
    ce_weighted = ce * w_per_elem[b_idx]       # (N_masked,)

    return ce_weighted.mean()


# -----------------------------------------------------------------------
# Epoch train / eval
# -----------------------------------------------------------------------

def _run_epoch_train(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    T: int,
    alpha_bar: torch.Tensor,
    weights: torch.Tensor,
    grad_clip: float,
    scheduler: Any | None,
    device: torch.device,
) -> float:
    model.train()
    total_loss, n_batches = 0.0, 0

    for batch in loader:
        x0 = batch["x0"].to(device)   # (B, L)
        optimizer.zero_grad()
        loss = _nelbo_step(model, x0, T, alpha_bar, weights, device)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def _run_epoch_val(
    model: nn.Module,
    loader: DataLoader,
    T: int,
    alpha_bar: torch.Tensor,
    weights: torch.Tensor,
    device: torch.device,
) -> float:
    model.eval()
    total_loss, n_batches = 0.0, 0

    for batch in loader:
        x0 = batch["x0"].to(device)
        loss = _nelbo_step(model, x0, T, alpha_bar, weights, device)
        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


# -----------------------------------------------------------------------
# Checkpoint
# -----------------------------------------------------------------------

def _save_ckpt(path: Path, model, optimizer, epoch, val_loss, cfg, seed, best_epoch):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":           epoch,
        "best_epoch":      best_epoch,    # CORRECTION S3 : sauvegarde explicite
        "model_state":     model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "val_loss":        val_loss,
        "config":          cfg,
        "seed":            seed,
    }, path)


def _load_ckpt(path: Path, model, optimizer, device) -> tuple[int, float, int]:
    """Charge un checkpoint et retourne (start_epoch, best_val_loss, best_epoch).

    CORRECTION S3 : best_epoch est maintenant restaure depuis le checkpoint.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    start_epoch   = ckpt["epoch"] + 1
    best_val_loss = ckpt["val_loss"]
    # CORRECTION : best_epoch sauvegarde explicitement depuis T76
    best_epoch    = ckpt.get("best_epoch", ckpt["epoch"] + 1)
    return start_epoch, best_val_loss, best_epoch


# -----------------------------------------------------------------------
# Log CSV (schema etendu S4)
# -----------------------------------------------------------------------

def _append_log(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(row.keys())
    write_header = not csv_path.exists()

    if not write_header:
        with open(csv_path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != fields:
            stamp  = time.strftime("%Y%m%d-%H%M%S")
            legacy = csv_path.with_name(f"{csv_path.stem}_legacy_{stamp}.csv")
            csv_path.replace(legacy)
            write_header = True
            print(f"[diffusion_train] Schema runs.csv different -> archive : {legacy.name}")

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# -----------------------------------------------------------------------
# Warmup
# -----------------------------------------------------------------------

def _warmup_lambda(step: int, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return 1.0
    return min(1.0, step / warmup_steps)


# -----------------------------------------------------------------------
# Point d'entree principal
# -----------------------------------------------------------------------

def train_diffusion(
    config_path: str | Path,
    seed: int = 42,
    resume: bool = False,
) -> dict:
    """Entraine le modele de diffusion masquee.

    Parameters
    ----------
    config_path : chemin du YAML de configuration.
    seed        : graine pour la reproductibilite.
    resume      : si True et best.pt existe, reprend l'entrainement.

    Returns
    -------
    dict : model, seed, best_val_loss, best_epoch, n_params, ...
    """
    cfg = _load_config(Path(config_path))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Parametres de diffusion ---
    T        = _cfg(cfg, "diffusion", "T",        default=50)
    schedule = _cfg(cfg, "diffusion", "schedule", default="linear")

    alpha_bar = linear_schedule(T)   # (T+1,)
    weights   = compute_weights(T)   # (T,) -- w_t pour t=1..T

    # --- Splits ---
    train_loader, val_loader = _make_loaders(cfg, seed)

    # --- Modele ---
    model    = _build_model(cfg).to(device)
    n_params = model.count_parameters()
    print(
        f"\n[diffusion_train] BidirectionalTransformer | seed={seed} | "
        f"T={T} | schedule={schedule} | params={n_params:,} | device={device.type.upper()}"
    )
    print(f"[diffusion_train] train={len(train_loader.dataset):,} | val={len(val_loader.dataset):,}")

    # --- Optimiseur ---
    lr           = _cfg(cfg, "train", "lr",           default=1e-3)
    weight_decay = _cfg(cfg, "train", "weight_decay", default=0.01)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Warmup lineaire optionnel
    warmup_steps = _cfg(cfg, "train", "warmup_steps", default=0)
    scheduler    = None
    if warmup_steps > 0:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda s: _warmup_lambda(s, warmup_steps),
        )

    # --- Chemins ---
    ckpt_base   = Path(_cfg(cfg, "train", "checkpoints_dir", default="checkpoints/diffusion"))
    ckpt_dir    = ckpt_base / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt   = ckpt_dir / "best.pt"
    results_dir = Path(_cfg(cfg, "train", "results_dir", default="results/week4"))
    runs_csv    = results_dir / "runs.csv"

    # --- Parametres d'entrainement ---
    max_epochs  = _cfg(cfg, "train", "max_epochs",         default=30)
    grad_clip   = _cfg(cfg, "train", "grad_clip",           default=1.0)
    patience    = _cfg(cfg, "train", "early_stopping", "patience", default=5)

    start_epoch   = 0
    best_val_loss = math.inf
    best_epoch    = 0
    no_improve    = 0

    # --- Reprise depuis checkpoint ---
    if resume and best_ckpt.exists():
        start_epoch, best_val_loss, best_epoch = _load_ckpt(
            best_ckpt, model, optimizer, device
        )
        print(
            f"[diffusion_train] Reprise depuis epoch {start_epoch} | "
            f"best_val_loss={best_val_loss:.4f} | best_epoch={best_epoch}"
        )

    # Metadonnees de tracabilite
    meta = run_metadata(cfg, seed, device.type, REPO_ROOT)

    first_epoch_time: float | None = None

    # --- Boucle d'entrainement ---
    for epoch in range(start_epoch, max_epochs):
        t0 = time.perf_counter()

        train_nelbo = _run_epoch_train(
            model, train_loader, optimizer,
            T, alpha_bar, weights, grad_clip, scheduler, device,
        )
        val_nelbo = _run_epoch_val(
            model, val_loader, T, alpha_bar, weights, device,
        )
        elapsed = time.perf_counter() - t0

        if epoch == start_epoch:
            first_epoch_time = elapsed
            print(f"[diffusion_train] Epoch 0 : {elapsed:.1f}s -- {device.type.upper()}")

        print(
            f"[diffusion_train] Epoch {epoch+1:>3}/{max_epochs} | "
            f"train_nelbo={train_nelbo:.4f} | nelbo_val={val_nelbo:.4f} | {elapsed:.1f}s"
        )

        # --- Log CSV (schema etendu S4) ---
        _append_log(runs_csv, {
            **meta,
            "model":       "bidirectional",
            "T":           T,
            "schedule":    schedule,
            "n_params":    n_params,
            "epoch":       epoch + 1,
            "train_nelbo": round(train_nelbo, 6),
            "nelbo_val":   round(val_nelbo,   6),
            "elapsed_s":   round(elapsed,     2),
        })

        # --- Checkpoint par epoch ---
        _save_ckpt(
            ckpt_dir / f"epoch_{epoch+1:03d}.pt",
            model, optimizer, epoch, val_nelbo, cfg, seed, best_epoch,
        )

        # --- Meilleur modele ---
        if val_nelbo < best_val_loss:
            best_val_loss = val_nelbo
            best_epoch    = epoch + 1
            no_improve    = 0
            _save_ckpt(best_ckpt, model, optimizer, epoch, val_nelbo, cfg, seed, best_epoch)
            print(f"[diffusion_train]   >> best model sauve (nelbo_val={val_nelbo:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[diffusion_train] Early stopping -- {patience} epochs sans amelioration.")
                break

    print(
        f"\n[diffusion_train] DONE | seed={seed} | "
        f"best_epoch={best_epoch} | best_nelbo_val={best_val_loss:.4f}"
    )
    return {
        "model":          "bidirectional",
        "seed":           seed,
        "T":              T,
        "schedule":       schedule,
        "n_params":       n_params,
        "best_val_loss":  best_val_loss,
        "best_epoch":     best_epoch,
        "first_epoch_s":  first_epoch_time,
        "device":         str(device),
    }


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraine le modele de diffusion masquee.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = train_diffusion(args.config, args.seed, args.resume)
    print("Resultat :", result)
