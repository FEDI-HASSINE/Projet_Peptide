"""
peplib/diffusion_train.py -- Boucle d'entrainement D3PM hybride (T76 / T81 / T89).

Reutilise peplib/train.py (_cfg, _warmup_lambda, _append_log) et
peplib/tokenizer_diffusion.py (V_DIFF=24, PAD=20, BOS=21, EOS=22, MASK=23,
longueur fixe 51 = 50 residus + EOS, sans BOS).

Perte hybride D3PM (Austin et al., 2021) :
  L = L_NELBO + lambda_ce * L_CE
  - L_NELBO : borne superieure par token valide (absorbing avec poids w_t = T/t,
              ou D3PM matriciel pour transition='uniform')
  - L_CE    : entropie croisee sur toutes les positions valides (residus + EOS)
  - PAD et BOS sont exclus des deux termes.

Correction S3 : best_epoch, no_improve et l'etat RNG sont sauvegardes et
restaures a la reprise (--resume).
"""
from __future__ import annotations

import argparse
import math
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from peplib.config import load_diffusion_config
from peplib.diffusion import (
    BOS_ID,
    MASK_ID,
    PAD_ID,
    V_DIFF,
    build_Qbar_matrices,
    build_Qt_matrices,
    compute_weights,
    linear_schedule,
    q_forward,
    q_posterior_matrix,
    q_sample,
)
from peplib.models.bidirectional import BidirectionalTransformer
from peplib.seed import set_seed
from peplib.tokenizer_diffusion import MAX_RESIDUES, encode as diff_encode
from peplib.traceability import REPO_ROOT, run_metadata
from peplib.train import _append_log, _cfg, _warmup_lambda


# -----------------------------------------------------------------------
# Dataset adapte a la diffusion (tokenizer_diffusion, sans BOS, long. 51)
# -----------------------------------------------------------------------

class DiffusionPeptideDataset(Dataset):
    """Charge un split CSV avec tokenizer_diffusion (residus + EOS + PAD)."""

    def __init__(
        self,
        csv_path: str | Path,
        pad_to: int = MAX_RESIDUES + 1,
        max_rows: int | None = None,
    ) -> None:
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Split introuvable : {csv_path}")

        df = pd.read_csv(csv_path, dtype=str)
        if "sequence" not in df.columns:
            raise ValueError(f"Colonne 'sequence' absente de {csv_path}")
        sequences = df["sequence"].dropna().astype(str).tolist()
        if max_rows is not None:
            sequences = sequences[:max_rows]

        rows: list[list[int]] = []
        skipped = 0
        for seq in sequences:
            try:
                ids = diff_encode(seq)
                if len(ids) > pad_to:
                    raise ValueError("Sequence plus longue que pad_to")
                rows.append(ids + [PAD_ID] * (pad_to - len(ids)))
            except ValueError:
                skipped += 1

        if skipped:
            import warnings
            warnings.warn(f"{skipped} sequence(s) ignoree(s) dans {csv_path.name}.")
        if not rows:
            raise ValueError(f"Aucune sequence valide dans {csv_path}")

        self._ids = torch.tensor(rows, dtype=torch.long)

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"x0": self._ids[idx]}


def _extract_x0(batch: Any) -> torch.Tensor:
    if isinstance(batch, dict):
        return batch["x0"]
    return batch


def _build_model(cfg: dict) -> BidirectionalTransformer:
    return BidirectionalTransformer(
        vocab_size=_cfg(cfg, "model", "vocab_size", default=V_DIFF),
        embed_dim=_cfg(cfg, "model", "d_model", default=128),
        n_heads=_cfg(cfg, "model", "n_heads", default=4),
        n_layers=_cfg(cfg, "model", "n_layers", default=4),
        ffn_dim=_cfg(cfg, "model", "d_ff", default=512),
        dropout=_cfg(cfg, "model", "dropout", default=0.1),
        max_len=_cfg(cfg, "model", "max_len", default=MAX_RESIDUES + 1),
        pad_id=PAD_ID,
    )


def _make_loaders(
    cfg: dict,
    seed: int,
    max_rows: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    train_path = Path(_cfg(cfg, "data", "train", default="data/splits/train_v02.csv"))
    val_path = Path(_cfg(cfg, "data", "val", default="data/splits/val_v02.csv"))
    pad_to = _cfg(cfg, "model", "max_len", default=MAX_RESIDUES + 1)
    batch_size = _cfg(cfg, "train", "batch_size", default=128)

    train_ds = DiffusionPeptideDataset(train_path, pad_to=pad_to, max_rows=max_rows)
    val_ds = DiffusionPeptideDataset(val_path, pad_to=pad_to, max_rows=max_rows)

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
# Perte hybride D3PM : L = L_NELBO + lambda_ce * L_CE
# -----------------------------------------------------------------------

def compute_hybrid_loss(
    model: nn.Module,
    x0: torch.Tensor,
    T: int,
    alpha_bar: torch.Tensor,
    weights: torch.Tensor,
    device: torch.device,
    transition: str = "absorbing",
    lambda_ce: float = 0.0,
    Qt: torch.Tensor | None = None,
    Qbar: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    t_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calcule la perte hybride D3PM sur un batch.

    Returns
    -------
    (total_loss, nelbo_per_token, nelbo_per_seq, ce_loss)
    """
    B, L = x0.shape
    valid = (x0 != PAD_ID) & (x0 != BOS_ID)
    n_valid = int(valid.sum().item())

    if t_override is not None:
        t = t_override.to(device=device, dtype=torch.long)
    else:
        t = torch.randint(1, T + 1, (B,), device=device, generator=generator)

    if transition == "absorbing":
        x_t = q_forward(x0, t, alpha_bar.to(device), generator=generator)
        logits = model(x_t, t)

        active = (x_t == MASK_ID) & valid
        if active.any():
            ce_masked = F.cross_entropy(logits[active], x0[active], reduction="none")
            w_per_elem = weights.to(device)[t - 1]
            b_idx = active.nonzero(as_tuple=True)[0]
            nelbo_sum = (ce_masked * w_per_elem[b_idx]).sum()
        else:
            nelbo_sum = logits.sum() * 0.0

    elif transition == "uniform":
        if Qt is None:
            Qt = build_Qt_matrices(T=T, V=V_DIFF, kind="uniform", dtype=torch.float64)
        if Qbar is None:
            Qbar = build_Qbar_matrices(T=T, V=V_DIFF, kind="uniform", Qt=Qt, dtype=torch.float64)
        Qt_d = Qt.to(device=device, dtype=torch.float64)
        Qbar_d = Qbar.to(device=device, dtype=torch.float64)

        x_t = q_sample(x0, t, kind="uniform", T=T, Qbar=Qbar_d, generator=generator)
        logits = model(x_t, t)
        p_x0 = F.softmax(logits.double(), dim=-1)

        q_post = q_posterior_matrix(x_t, x0, t, Qt_d, Qbar_d)

        t_exp = t.unsqueeze(1).expand(B, L)
        qbar_t_col = Qbar_d[t_exp, :, x_t].clamp(min=1e-12)         # (B, L, V)
        qbar_prev = Qbar_d[t_exp - 1]                               # (B, L, V, V)
        qt_col = Qt_d[t_exp - 1, :, x_t]                            # (B, L, V)

        weighted_prev = torch.einsum("bli,blik->blk", p_x0 / qbar_t_col, qbar_prev)
        p_post_unnorm = qt_col * weighted_prev
        p_post = p_post_unnorm / p_post_unnorm.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        kl_pos = (
            q_post * (torch.log(q_post.clamp(min=1e-12)) - torch.log(p_post.clamp(min=1e-12)))
        ).sum(dim=-1)  # (B, L)

        # Pour t == 1 : terme d'emission exact -log p_theta(x_0 | x_1)
        nll_t1 = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            x0.reshape(-1),
            reduction="none",
        ).reshape(B, L)
        is_t1 = (t == 1).unsqueeze(1).expand(B, L)
        vlb_pos = torch.where(is_t1, nll_t1, kl_pos)
        vlb_pos = torch.where(valid, vlb_pos, torch.zeros_like(vlb_pos))
        nelbo_sum = T * vlb_pos.sum()
    else:
        raise ValueError(f"Transition inconnue : {transition!r}")

    nelbo_per_token = nelbo_sum / max(n_valid, 1)
    nelbo_per_seq = nelbo_sum / max(B, 1)

    if valid.any():
        ce_loss = F.cross_entropy(logits[valid], x0[valid], reduction="mean")
    else:
        ce_loss = logits.sum() * 0.0

    if lambda_ce == 0.0:
        total_loss = nelbo_per_token
    else:
        total_loss = nelbo_per_token + lambda_ce * ce_loss

    return total_loss, nelbo_per_token, nelbo_per_seq, ce_loss


# -----------------------------------------------------------------------
# Boucles train / val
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
    transition: str,
    lambda_ce: float,
    Qt: torch.Tensor | None,
    Qbar: torch.Tensor | None,
) -> tuple[float, float, float]:
    model.train()
    sum_loss, sum_nelbo, sum_ce, n_batches = 0.0, 0.0, 0.0, 0

    for batch in loader:
        x0 = _extract_x0(batch).to(device)
        optimizer.zero_grad()
        total_loss, nelbo_tok, _, ce_loss = compute_hybrid_loss(
            model=model,
            x0=x0,
            T=T,
            alpha_bar=alpha_bar,
            weights=weights,
            device=device,
            transition=transition,
            lambda_ce=lambda_ce,
            Qt=Qt,
            Qbar=Qbar,
        )
        total_loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        sum_loss += total_loss.item()
        sum_nelbo += nelbo_tok.item()
        sum_ce += ce_loss.item()
        n_batches += 1

    denom = max(n_batches, 1)
    return sum_loss / denom, sum_nelbo / denom, sum_ce / denom


@torch.no_grad()
def _run_epoch_val(
    model: nn.Module,
    loader: DataLoader,
    T: int,
    alpha_bar: torch.Tensor,
    weights: torch.Tensor,
    device: torch.device,
    transition: str,
    lambda_ce: float,
    Qt: torch.Tensor | None,
    Qbar: torch.Tensor | None,
    val_seed: int = 12345,
) -> tuple[float, float, float]:
    model.eval()
    sum_nelbo_seq, sum_nelbo_tok, sum_ce, n_batches = 0.0, 0.0, 0.0, 0
    val_gen = torch.Generator(device=device)
    val_gen.manual_seed(val_seed)

    for batch in loader:
        x0 = _extract_x0(batch).to(device)
        _, nelbo_tok, nelbo_seq, ce_loss = compute_hybrid_loss(
            model=model,
            x0=x0,
            T=T,
            alpha_bar=alpha_bar,
            weights=weights,
            device=device,
            transition=transition,
            lambda_ce=lambda_ce,
            Qt=Qt,
            Qbar=Qbar,
            generator=val_gen,
        )
        sum_nelbo_seq += nelbo_seq.item()
        sum_nelbo_tok += nelbo_tok.item()
        sum_ce += ce_loss.item()
        n_batches += 1

    denom = max(n_batches, 1)
    return sum_nelbo_seq / denom, sum_nelbo_tok / denom, sum_ce / denom


# -----------------------------------------------------------------------
# Checkpoints (avec restauration complete de best_epoch, no_improve et RNG)
# -----------------------------------------------------------------------

def _save_ckpt(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    epoch: int,
    val_loss: float,
    cfg: dict,
    seed: int,
    best_epoch: int,
    no_improve: int,
    loader_gen: torch.Generator | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "best_epoch": best_epoch,
        "no_improve": no_improve,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "val_loss": val_loss,
        "config": cfg,
        "seed": seed,
        "cpu_rng_state": torch.get_rng_state(),
        "loader_rng_state": loader_gen.get_state() if loader_gen is not None else None,
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(payload, path)


def _load_ckpt(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    device: torch.device,
    restore_rng: bool = True,
    loader_gen: torch.Generator | None = None,
) -> tuple[int, float, int, int]:
    """Charge un checkpoint et retourne (start_epoch, best_val_loss, best_epoch, no_improve)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if restore_rng and "cpu_rng_state" in ckpt:
        torch.set_rng_state(ckpt["cpu_rng_state"].cpu())
    if restore_rng and loader_gen is not None and ckpt.get("loader_rng_state") is not None:
        loader_gen.set_state(ckpt["loader_rng_state"].cpu())
    if restore_rng and torch.cuda.is_available() and "cuda_rng_state" in ckpt:
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])

    start_epoch = int(ckpt["epoch"]) + 1
    best_val_loss = float(ckpt["val_loss"])
    best_epoch = int(ckpt.get("best_epoch", ckpt["epoch"] + 1))
    no_improve = int(ckpt.get("no_improve", 0))
    return start_epoch, best_val_loss, best_epoch, no_improve


# -----------------------------------------------------------------------
# Point d'entree principal
# -----------------------------------------------------------------------

def train_diffusion(
    config_path: str | Path,
    seed: int = 42,
    resume: bool = False,
    max_epochs_override: int | None = None,
    max_rows_override: int | None = None,
    results_dir_override: str | Path | None = None,
    checkpoints_dir_override: str | Path | None = None,
) -> dict:
    """Entraine le modele de diffusion D3PM selon une configuration validee."""
    config_path = Path(config_path)
    cfg = load_diffusion_config(config_path)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    T = int(_cfg(cfg, "diffusion", "T", default=50))
    schedule = str(_cfg(cfg, "diffusion", "schedule", default="linear"))
    transition = str(_cfg(cfg, "diffusion", "transition", default="absorbing"))
    lambda_ce = float(_cfg(cfg, "diffusion", "lambda_ce", default=0.001))

    alpha_bar = linear_schedule(T)
    weights = compute_weights(T)
    Qt = build_Qt_matrices(T=T, V=V_DIFF, kind=transition, dtype=torch.float64) if transition == "uniform" else None
    Qbar = build_Qbar_matrices(T=T, V=V_DIFF, kind=transition, Qt=Qt, dtype=torch.float64) if transition == "uniform" else None

    train_loader, val_loader = _make_loaders(cfg, seed, max_rows=max_rows_override)

    model = _build_model(cfg).to(device)
    n_params = model.count_parameters()

    lr = float(_cfg(cfg, "train", "lr", default=1e-3))
    weight_decay = float(_cfg(cfg, "train", "weight_decay", default=0.01))
    batch_size = int(_cfg(cfg, "train", "batch_size", default=128))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    warmup_steps = int(_cfg(cfg, "train", "warmup_steps", default=0))
    scheduler = None
    if warmup_steps > 0:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda s: _warmup_lambda(s, warmup_steps),
        )

    ckpt_base = Path(checkpoints_dir_override or _cfg(cfg, "train", "checkpoints_dir", default="checkpoints/diffusion"))
    ckpt_dir = ckpt_base / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, ckpt_dir / "config.yaml")

    best_ckpt = ckpt_dir / "best.pt"
    last_ckpt = ckpt_dir / "last.pt"
    results_dir = Path(results_dir_override or _cfg(cfg, "train", "results_dir", default="results/week4"))
    runs_csv = results_dir / "runs.csv"

    max_epochs = int(max_epochs_override or _cfg(cfg, "train", "max_epochs", default=30))
    grad_clip = float(_cfg(cfg, "train", "grad_clip", default=1.0))
    patience = int(_cfg(cfg, "train", "early_stopping", "patience", default=5))

    start_epoch = 0
    best_val_loss = math.inf
    best_epoch = 0
    no_improve = 0

    if resume:
        ckpt_to_load = last_ckpt if last_ckpt.exists() else (best_ckpt if best_ckpt.exists() else None)
        if ckpt_to_load is not None:
            start_epoch, loaded_val_loss, best_epoch, no_improve = _load_ckpt(
                ckpt_to_load, model, optimizer, scheduler, device,
                restore_rng=True, loader_gen=train_loader.generator,
            )
            if best_ckpt.exists():
                best_payload = torch.load(best_ckpt, map_location=device, weights_only=False)
                best_val_loss = float(best_payload["val_loss"])
                best_epoch = int(best_payload.get("best_epoch", best_epoch))
            else:
                best_val_loss = loaded_val_loss

    print(
        f"\n[diffusion_train] BidirectionalTransformer | seed={seed} | "
        f"T={T} | transition={transition} | lambda_ce={lambda_ce} | "
        f"params={n_params:,} | device={device.type.upper()}"
    )
    print(f"[diffusion_train] train={len(train_loader.dataset):,} | val={len(val_loader.dataset):,}")

    meta = run_metadata(cfg, seed, device.type, REPO_ROOT)
    run_id = f"diff_{transition}_T{T}_s{seed}"
    history: list[dict[str, Any]] = []
    first_epoch_time: float | None = None

    for epoch in range(start_epoch, max_epochs):
        t0 = time.perf_counter()

        train_loss, train_nelbo, train_ce = _run_epoch_train(
            model, train_loader, optimizer, T, alpha_bar, weights,
            grad_clip, scheduler, device, transition, lambda_ce, Qt, Qbar,
        )
        val_nelbo_seq, val_nelbo_tok, val_ce = _run_epoch_val(
            model, val_loader, T, alpha_bar, weights, device,
            transition, lambda_ce, Qt, Qbar,
        )
        elapsed = time.perf_counter() - t0

        if first_epoch_time is None:
            first_epoch_time = elapsed

        print(
            f"[diffusion_train] Epoch {epoch + 1:>3}/{max_epochs} | "
            f"train_loss={train_loss:.4f} | nelbo_tok={val_nelbo_tok:.4f} | "
            f"nelbo_seq={val_nelbo_seq:.4f} | val_ce={val_ce:.4f} | {elapsed:.1f}s"
        )

        row = {
            "run_id": run_id,
            "model": "bidirectional",
            "seed": seed,
            "epoch": epoch + 1,
            "T": T,
            "schedule": schedule,
            "transition": transition,
            "lambda_ce": lambda_ce,
            "nelbo_val": round(val_nelbo_seq, 6),
            "nelbo_val_per_token": round(val_nelbo_tok, 6),
            "train_loss": round(train_loss, 6),
            "train_nelbo": round(train_nelbo, 6),
            "train_ce": round(train_ce, 6),
            "val_ce": round(val_ce, 6),
            "n_params": n_params,
            "batch_size": batch_size,
            "lr": lr,
            "elapsed_s": round(elapsed, 2),
            "git_commit": meta["git_sha"],
            "git_sha": meta["git_sha"],
            "git_dirty": meta["git_dirty"],
            "config_sha256": meta["config_sha256"],
            "device": meta["device"],
            "torch_version": meta["torch_version"],
            "python_version": meta["python_version"],
            "gpu_name": meta["gpu_name"],
            "utc_time": meta["timestamp_utc"],
        }
        _append_log(runs_csv, row)
        history.append(row)

        if val_nelbo_tok < best_val_loss:
            best_val_loss = val_nelbo_tok
            best_epoch = epoch + 1
            no_improve = 0
            _save_ckpt(
                best_ckpt, model, optimizer, scheduler,
                epoch, best_val_loss, cfg, seed, best_epoch, no_improve,
                loader_gen=train_loader.generator,
            )
            print(f"[diffusion_train]   >> best model sauve (nelbo_val_per_token={val_nelbo_tok:.4f})")
        else:
            no_improve += 1

        _save_ckpt(
            ckpt_dir / f"epoch_{epoch + 1:03d}.pt",
            model, optimizer, scheduler, epoch, val_nelbo_tok, cfg, seed, best_epoch, no_improve,
            loader_gen=train_loader.generator,
        )
        _save_ckpt(
            last_ckpt,
            model, optimizer, scheduler, epoch, val_nelbo_tok, cfg, seed, best_epoch, no_improve,
            loader_gen=train_loader.generator,
        )

        if no_improve >= patience:
            print(f"[diffusion_train] Early stopping -- {patience} epochs sans amelioration.")
            break

    # Restaurer le meilleur checkpoint en fin d'entrainement (T76)
    if best_ckpt.exists():
        best_payload = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(best_payload["model_state"])

    print(
        f"\n[diffusion_train] DONE | seed={seed} | "
        f"best_epoch={best_epoch} | best_nelbo_val_per_token={best_val_loss:.4f}"
    )
    return {
        "model": "bidirectional",
        "seed": seed,
        "T": T,
        "schedule": schedule,
        "transition": transition,
        "lambda_ce": lambda_ce,
        "n_params": n_params,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "first_epoch_s": first_epoch_time,
        "device": str(device),
        "history": history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraine le modele de diffusion D3PM (T76).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()
    result = train_diffusion(
        args.config,
        seed=args.seed,
        resume=args.resume,
        max_epochs_override=args.max_epochs,
        max_rows_override=args.max_rows,
    )
    print("Resultat :", {k: v for k, v in result.items() if k != "history"})
