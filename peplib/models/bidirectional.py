"""
peplib/models/bidirectional.py -- Transformer bidirectionnel avec embedding de temps t (T75).

Architecture
------------
  TokenEmbedding : Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
  PosEmbedding   : Embedding(max_len, embed_dim)   -- positions apprises
  TimeEmbedding  : embedding sinusoidal du pas de diffusion t -> (B, embed_dim),
                   ajoute a chaque position sous forme de biais (B, 1, embed_dim)
  Dropout
  N x TransformerEncoderLayer(embed_dim, n_heads, ffn_dim, dropout, batch_first=True)
       SANS masque causal (attention bidirectionnelle complete)
  LayerNorm(embed_dim)
  Linear(embed_dim, vocab_size)   -- predit x_0 depuis x_t

Entree  : (B, L) LongTensor d'ids, (B,) LongTensor de pas de temps t
Sortie  : (B, L, vocab_size) FloatTensor de logits (pred de x_0)

Verification de bidirectionnalite :
  Sans masque causal, la representation du token i depend de tous les tokens
  0..L-1 (y compris ceux situes APRES i). Ce module ne doit JAMAIS recevoir
  un masque causal ; la bidirectionnalite est testee dans tests/test_bidirectional.py.

Aucun poids pre-entraine. Initialisation Xavier/Kaiming par defaut.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

# Essai d'import depuis tokenizer_diffusion (T71 Yassine).
# Fallback sur les constantes de reference du protocole S4 si non disponible.
try:
    from peplib.tokenizer_diffusion import (  # type: ignore[import]
        V_DIFF as _V_DIFF,
        PAD_ID as _PAD_ID,
    )
except ImportError:
    _V_DIFF = 24
    _PAD_ID = 0

V_DIFF_DEFAULT = _V_DIFF
PAD_ID_DEFAULT = _PAD_ID


# ---------------------------------------------------------------------------
# Embedding sinusoidal du pas de temps t
# ---------------------------------------------------------------------------

def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Embedding sinusoidal du pas de diffusion t.

    Meme formule que les positional encodings de Vaswani et al. (2017),
    appliquee au pas de temps scalaire t plutot qu'aux positions de sequence.

    Parameters
    ----------
    t   : LongTensor (B,)   -- pas de temps, t in {0..T}
    dim : int               -- dimension de sortie (= embed_dim du modele)

    Returns
    -------
    emb : FloatTensor (B, dim)
    """
    half = dim // 2
    # Frequences: exp(-log(10000) * k / half), k = 0..half-1
    freqs = torch.exp(
        -math.log(10_000) * torch.arange(half, dtype=torch.float32, device=t.device)
        / max(half - 1, 1)
    )  # (half,)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)  # (B, half)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)  # (B, dim)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros(t.shape[0], 1, device=t.device)], dim=1)
    return emb  # (B, dim)


# ---------------------------------------------------------------------------
# BidirectionalTransformer
# ---------------------------------------------------------------------------

class BidirectionalTransformer(nn.Module):
    """Transformer bidirectionnel pour la diffusion masquee (T75).

    Predit x_0 depuis la sequence corrompue x_t et le pas de temps t.
    Bidirectionnel : AUCUN masque causal. Chaque token peut attendre
    l'information de tous les autres tokens dans la sequence.

    Parameters
    ----------
    vocab_size : int
        Taille du vocabulaire de diffusion (default V_DIFF=24).
    embed_dim : int
        Dimension des embeddings (d_model).
    n_heads : int
        Nombre de tetes d'attention (embed_dim % n_heads == 0).
    n_layers : int
        Nombre de couches TransformerEncoderLayer.
    ffn_dim : int
        Dimension de la couche feed-forward interne.
    dropout : float
        Taux de dropout.
    max_len : int
        Longueur maximale de sequence pour les positional embeddings.
    pad_id : int
        ID du token de padding (jamais attendu par l'attention).
    """

    def __init__(
        self,
        vocab_size: int = V_DIFF_DEFAULT,
        embed_dim: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ffn_dim: int = 512,
        dropout: float = 0.1,
        max_len: int = 52,
        pad_id: int = PAD_ID_DEFAULT,
    ) -> None:
        super().__init__()

        if embed_dim % n_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) doit etre divisible par n_heads ({n_heads})."
            )

        self.vocab_size = vocab_size
        self.embed_dim  = embed_dim
        self.n_heads    = n_heads
        self.n_layers   = n_layers
        self.ffn_dim    = ffn_dim
        self.dropout_p  = dropout
        self.max_len    = max_len
        self.pad_id     = pad_id

        # --- Embeddings de tokens et de positions ---
        self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.pos_emb   = nn.Embedding(max_len, embed_dim)
        self.drop      = nn.Dropout(dropout)

        # --- Projection de l'embedding temporel -> embed_dim ---
        # L'embedding sinusoidal produit un vecteur (B, embed_dim) ;
        # une projection lineaire le met a l'echelle et l'adapte au modele.
        self.time_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # --- Couches Transformer SANS masque causal ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(embed_dim),
            enable_nested_tensor=False,
        )

        # --- Tete de prediction : logits sur x_0 ---
        self.head = nn.Linear(embed_dim, vocab_size)

        self._init_weights()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Initialisation Xavier pour les couches lineaires."""
        nn.init.normal_(self.token_emb.weight, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[self.pad_id].fill_(0.0)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        input_ids : LongTensor (B, L)   -- sequence x_t (corrompue)
        t         : LongTensor (B,)     -- pas de temps, t in {1..T}

        Returns
        -------
        logits : FloatTensor (B, L, vocab_size) -- logits pour predire x_0
        """
        B, L = input_ids.shape
        device = input_ids.device

        # --- Embeddings de tokens + positions ---
        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)  # (B, L)
        x = self.token_emb(input_ids) + self.pos_emb(positions)                # (B, L, D)

        # --- Embedding du pas de temps ---
        t_emb = sinusoidal_time_embedding(t, self.embed_dim)   # (B, D)
        t_emb = self.time_proj(t_emb)                          # (B, D)
        x = x + t_emb.unsqueeze(1)                             # (B, L, D) + (B, 1, D)

        x = self.drop(x)

        # --- Masque de padding (True = ignorer) ---
        pad_mask = (input_ids == self.pad_id)  # (B, L) bool

        # --- Transformer bidirectionnel (AUCUN masque causal) ---
        out = self.transformer(x, src_key_padding_mask=pad_mask)  # (B, L, D)

        logits = self.head(out)  # (B, L, vocab_size)
        return logits

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def count_parameters(self) -> int:
        """Nombre de parametres entrainables."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"BidirectionalTransformer("
            f"vocab={self.vocab_size}, "
            f"embed={self.embed_dim}, "
            f"heads={self.n_heads}, "
            f"layers={self.n_layers}, "
            f"ffn={self.ffn_dim}, "
            f"dropout={self.dropout_p}, "
            f"params={self.count_parameters():,})"
        )
