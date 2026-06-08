"""
FT-Transformer (Feature Tokenizer + Transformer) for tabular fraud detection.
Based on: Gorishniy et al. "Revisiting Deep Learning Models for Tabular Data" (NeurIPS 2021).
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class FeatureTokenizer(nn.Module):
    """Projects each feature (numerical or categorical) into a d_token-dim embedding."""

    def __init__(self, n_num: int, cat_cardinalities: list, d_token: int):
        super().__init__()
        self.n_num = n_num
        self.d_token = d_token

        # Numerical: each feature gets a weight vector + bias
        if n_num > 0:
            self.num_weight = nn.Parameter(torch.empty(n_num, d_token))
            self.num_bias   = nn.Parameter(torch.zeros(n_num, d_token))
            nn.init.kaiming_uniform_(self.num_weight, a=math.sqrt(5))

        # Categorical: embedding tables
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(c + 1, d_token) for c in cat_cardinalities]
        )

        # CLS token (prepended)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        tokens = []
        if self.n_num > 0:
            # (B, n_num, d_token)
            num_tok = x_num.unsqueeze(-1) * self.num_weight + self.num_bias
            tokens.append(num_tok)
        for i, emb in enumerate(self.cat_embeddings):
            tokens.append(emb(x_cat[:, i]).unsqueeze(1))
        tokens = torch.cat(tokens, dim=1)                        # (B, n_feat, d_token)
        cls = self.cls_token.expand(x_num.shape[0], -1, -1)      # (B, 1, d_token)
        return torch.cat([cls, tokens], dim=1)                    # (B, n_feat+1, d_token)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_token: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_token % n_heads == 0
        self.attn = nn.MultiheadAttention(d_token, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_token)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out, _ = self.attn(x, x, x)
        return self.norm(x + self.drop(out))


class FFN(nn.Module):
    def __init__(self, d_token: int, d_ffn: int, dropout: float = 0.1):
        super().__init__()
        self.fc1  = nn.Linear(d_token, d_ffn)
        self.fc2  = nn.Linear(d_ffn, d_token)
        self.norm = nn.LayerNorm(d_token)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.fc2(self.drop(F.gelu(self.fc1(x))))
        return self.norm(x + self.drop(out))


class TransformerBlock(nn.Module):
    def __init__(self, d_token: int, n_heads: int, d_ffn: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_token, n_heads, dropout)
        self.ffn  = FFN(d_token, d_ffn, dropout)

    def forward(self, x):
        return self.ffn(self.attn(x))


class FTTransformer(nn.Module):
    """Full FT-Transformer for binary classification."""

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list,
        d_token: int = 64,
        n_heads: int = 8,
        n_layers: int = 3,
        d_ffn_factor: float = 4/3,
        dropout: float = 0.1,
    ):
        super().__init__()
        d_ffn = max(1, int(d_token * d_ffn_factor))
        self.tokenizer = FeatureTokenizer(n_num, cat_cardinalities, d_token)
        self.layers = nn.Sequential(
            *[TransformerBlock(d_token, n_heads, d_ffn, dropout) for _ in range(n_layers)]
        )
        self.head = nn.Linear(d_token, 1)

    def forward(self, x_num, x_cat):
        x = self.tokenizer(x_num, x_cat)
        x = self.layers(x)
        return self.head(x[:, 0]).squeeze(-1)   # use CLS token

    def predict_proba(self, x_num, x_cat):
        with torch.no_grad():
            logits = self.forward(x_num, x_cat)
        return torch.sigmoid(logits).cpu().numpy()


# ─── Training helpers ────────────────────────────────────────────────────────

def build_loaders(X_num, X_cat, y, batch_size: int = 512, shuffle: bool = True):
    ds = TensorDataset(
        torch.tensor(X_num, dtype=torch.float32),
        torch.tensor(X_cat, dtype=torch.long),
        torch.tensor(y,     dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for x_num, x_cat, y_batch in loader:
        x_num, x_cat, y_batch = x_num.to(device), x_cat.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(x_num, x_cat)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, all_probs, all_labels = 0.0, [], []
    for x_num, x_cat, y_batch in loader:
        x_num, x_cat, y_batch = x_num.to(device), x_cat.to(device), y_batch.to(device)
        logits = model(x_num, x_cat)
        total_loss += criterion(logits, y_batch).item() * len(y_batch)
        all_probs.extend(torch.sigmoid(logits).cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())
    return total_loss / len(loader.dataset), np.array(all_probs), np.array(all_labels)


def train_ft_transformer(
    model, train_loader, val_loader,
    epochs: int = 30, lr: float = 1e-3,
    pos_weight: float = 1.0, device: str = 'cpu',
    patience: int = 5
):
    model.to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32).to(device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss, no_improve, best_state = float('inf'), 0, None
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_probs, val_labels = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})

        if val_loss < best_val_loss:
            best_val_loss, no_improve = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

    if best_state:
        model.load_state_dict(best_state)
    return model, history
