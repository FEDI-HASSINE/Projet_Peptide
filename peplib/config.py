"""Chargement et validation stricte des configurations S3."""
from dataclasses import dataclass
from pathlib import Path
import yaml

MODEL_KEYS = {
    "lstm": {"type", "vocab_size", "d_embed", "d_hidden", "n_layers", "dropout", "tie_weights"},
    "transformer": {"type", "vocab_size", "d_model", "n_heads", "n_layers", "d_ff", "dropout"},
}
TRAIN_KEYS = {
    "seed", "batch_size", "max_epochs", "optimizer", "lr",
    "weight_decay", "grad_clip", "early_stopping",
    "checkpoints_dir", "results_dir",
}
DATA_KEYS = {"train", "val", "max_len"}
SAMPLING_KEYS = {"temperature", "top_k", "top_p"}


@dataclass(frozen=True)
class ExperimentConfig:
    model: dict
    train: dict
    data: dict
    sampling_grid: dict


def _check_keys(section, value, expected):
    if not isinstance(value, dict):
        raise ValueError(f"{section} doit etre un dictionnaire")
    missing = expected - value.keys()
    unknown = value.keys() - expected
    if missing or unknown:
        raise ValueError(
            f"{section}: cles manquantes={sorted(missing)}, "
            f"cles inconnues={sorted(unknown)}"
        )


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as f:
        raw = yaml.safe_load(f)

    _check_keys(
        "racine", raw, {"model", "train", "data", "sampling_grid"}
    )

    model = raw["model"]
    if not isinstance(model, dict):
        raise ValueError("model doit etre un dictionnaire")

    model_type = model.get("type")
    if model_type not in MODEL_KEYS:
        raise ValueError(f"Type de modele inconnu: {model_type}")

    _check_keys("model", model, MODEL_KEYS[model_type])
    # Validation train : cles requises + optionnelles (warmup_steps)
    train_keys = raw["train"]
    missing = TRAIN_KEYS - train_keys.keys()
    if missing:
        raise ValueError(f"train: cles manquantes={sorted(missing)}")
    unknown = train_keys.keys() - (TRAIN_KEYS | {"warmup_steps"})
    if unknown:
        raise ValueError(f"train: cles inconnues={sorted(unknown)}")
    _check_keys("data", raw["data"], DATA_KEYS)
    _check_keys("sampling_grid", raw["sampling_grid"], SAMPLING_KEYS)
    _check_keys(
        "train.early_stopping",
        raw["train"]["early_stopping"],
        {"metric", "patience"},
    )

    if model["vocab_size"] != 23:
        raise ValueError("vocab_size doit etre 23")
    if raw["data"]["max_len"] != 50:
        raise ValueError("max_len doit etre 50")
    if model["n_layers"] < 1:
        raise ValueError("n_layers doit etre >= 1")
    if not 0 <= model["dropout"] < 1:
        raise ValueError("dropout doit etre entre 0 et 1")
    if raw["train"]["batch_size"] < 1:
        raise ValueError("batch_size doit etre positif")
    if raw["train"]["max_epochs"] < 1:
        raise ValueError("max_epochs doit etre positif")
    if raw["train"]["lr"] <= 0:
        raise ValueError("lr doit etre positif")
    if raw["train"]["early_stopping"]["patience"] < 1:
        raise ValueError("patience doit etre positif")
    if model_type == "transformer":
        if model["d_model"] % model["n_heads"] != 0:
            raise ValueError("d_model doit etre divisible par n_heads")
        # warmup_steps est optionnel mais si present doit etre >= 0
        ws = raw["train"].get("warmup_steps", 0)
        if not isinstance(ws, int) or ws < 0:
            raise ValueError("warmup_steps doit etre un entier >= 0")

    return ExperimentConfig(**raw)


# -----------------------------------------------------------------------
# Validation stricte des configurations de diffusion (S4, T81)
# -----------------------------------------------------------------------

DIFFUSION_MODEL_KEYS = {
    "type", "vocab_size", "d_model", "n_heads", "n_layers", "d_ff", "dropout", "max_len",
}
DIFFUSION_SECTION_KEYS = {"T", "schedule", "transition", "lambda_ce"}
DIFFUSION_TRAIN_REQUIRED = {
    "seed", "batch_size", "max_epochs", "optimizer", "lr",
    "weight_decay", "grad_clip", "early_stopping",
    "checkpoints_dir", "results_dir",
}
DIFFUSION_TRAIN_OPTIONAL = {"warmup_steps"}


def load_diffusion_config(path: str | Path) -> dict:
    """Charge et valide strictement une configuration YAML de diffusion (T81).

    Toute cle inconnue ou manquante leve ValueError.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as f:
        raw = yaml.safe_load(f)

    _check_keys("racine", raw, {"model", "diffusion", "train", "data"})
    _check_keys("model", raw["model"], DIFFUSION_MODEL_KEYS)
    _check_keys("diffusion", raw["diffusion"], DIFFUSION_SECTION_KEYS)
    _check_keys("data", raw["data"], DATA_KEYS)

    train_cfg = raw["train"]
    if not isinstance(train_cfg, dict):
        raise ValueError("train doit etre un dictionnaire")
    missing = DIFFUSION_TRAIN_REQUIRED - train_cfg.keys()
    unknown = train_cfg.keys() - (DIFFUSION_TRAIN_REQUIRED | DIFFUSION_TRAIN_OPTIONAL)
    if missing or unknown:
        raise ValueError(
            f"train: cles manquantes={sorted(missing)}, cles inconnues={sorted(unknown)}"
        )
    _check_keys("train.early_stopping", train_cfg["early_stopping"], {"metric", "patience"})

    model = raw["model"]
    if model["type"] != "bidirectional":
        raise ValueError(f"model.type attendu 'bidirectional', recu {model['type']!r}")
    if model["vocab_size"] != 24:
        raise ValueError("model.vocab_size doit etre 24 (V_DIFF)")
    if model["d_model"] % model["n_heads"] != 0:
        raise ValueError("d_model doit etre divisible par n_heads")
    if model["n_layers"] < 1 or model["max_len"] < 51:
        raise ValueError("n_layers >= 1 et max_len >= 51 requis")
    if not 0 <= model["dropout"] < 1:
        raise ValueError("dropout doit etre dans [0, 1)")

    diff = raw["diffusion"]
    if not isinstance(diff["T"], int) or diff["T"] < 1:
        raise ValueError("diffusion.T doit etre un entier >= 1")
    if diff["schedule"] not in ("linear",):
        raise ValueError(f"diffusion.schedule inconnu: {diff['schedule']!r}")
    if diff["transition"] not in ("absorbing", "uniform"):
        raise ValueError(f"diffusion.transition inconnu: {diff['transition']!r}")
    if diff["lambda_ce"] < 0:
        raise ValueError("diffusion.lambda_ce doit etre >= 0")

    if raw["data"]["max_len"] != 50:
        raise ValueError("data.max_len doit etre 50")
    if train_cfg["batch_size"] < 1 or train_cfg["max_epochs"] < 1 or train_cfg["lr"] <= 0:
        raise ValueError("Parametres train invalides (batch_size/max_epochs/lr)")
    if train_cfg["early_stopping"]["patience"] < 1:
        raise ValueError("patience doit etre >= 1")

    return raw
