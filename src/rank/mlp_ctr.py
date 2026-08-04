"""
Rank stage: PyTorch MLP for CTR (click-through-rate) prediction.

STATUS: work in progress. The model architecture, dataset construction and
a basic training loop are implemented and runnable end-to-end, but this
stage is NOT production-ready yet. See the TODO list at the bottom of this
file for what's still missing before it can be considered "done".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset


class CTRDataset(Dataset):
    """Builds (user_id, item_id, label) samples from implicit-feedback data.

    Observed interactions are treated as positive (label=1). For every
    positive we sample ``n_negatives`` items the user has NOT interacted
    with as negatives (label=0), using uniform random sampling.

    NOTE: uniform random negative sampling is a known weak point (see TODOs)
    — it tends to be too easy, since it mostly samples unpopular items.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        n_users: int,
        n_items: int,
        n_negatives: int = 4,
        seed: int = 42,
    ):
        self.n_users = n_users
        self.n_items = n_items
        rng = np.random.default_rng(seed)

        user_positive_items: dict[int, set[int]] = {}
        for u, i in zip(df["user_id"], df["item_id"]):
            user_positive_items.setdefault(int(u), set()).add(int(i))

        users, items, labels = [], [], []
        for u, pos_items in user_positive_items.items():
            for i in pos_items:
                users.append(u)
                items.append(i)
                labels.append(1.0)

                negs_sampled = 0
                attempts = 0
                while negs_sampled < n_negatives and attempts < n_negatives * 20:
                    attempts += 1
                    neg_item = int(rng.integers(0, n_items))
                    if neg_item in pos_items:
                        continue
                    users.append(u)
                    items.append(neg_item)
                    labels.append(0.0)
                    negs_sampled += 1

        self.users = torch.tensor(users, dtype=torch.long)
        self.items = torch.tensor(items, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.users[idx], self.items[idx], self.labels[idx]


class MLPRanker(nn.Module):
    """User/item embeddings concatenated and fed through an MLP that
    outputs a click probability.

    NOTE: currently ID-embedding only — no side features (e.g. item
    category, user demographics, contextual features) are used yet. See
    TODOs.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 32,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

        layers = []
        input_dim = embedding_dim * 2
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        u = self.user_embedding(user_ids)
        i = self.item_embedding(item_ids)
        x = torch.cat([u, i], dim=-1)
        logits = self.mlp(x).squeeze(-1)
        return logits  # raw logits; apply sigmoid outside (BCEWithLogitsLoss)


def train_epoch(
    model: MLPRanker,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one training epoch, return average loss."""
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    total_loss, n_batches = 0.0, 0

    for users, items, labels in loader:
        users, items, labels = users.to(device), items.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(users, items)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def predict_scores(
    model: MLPRanker, user_id: int, item_ids: list[int], device: torch.device
) -> np.ndarray:
    """Score a list of candidate items for one user (used to re-rank the
    recall stage's output).
    """
    model.eval()
    users = torch.full((len(item_ids),), user_id, dtype=torch.long, device=device)
    items = torch.tensor(item_ids, dtype=torch.long, device=device)
    logits = model(users, items)
    return torch.sigmoid(logits).cpu().numpy()


# ---------------------------------------------------------------------------
# TODO (ranking stage — in progress, tracked here instead of an issue tracker
# since this is a solo learning project):
#   - [ ] Replace uniform random negative sampling with a harder negative
#         sampling strategy (e.g. popularity-based or in-batch negatives).
#   - [ ] Add proper offline evaluation: AUC / GAUC on the held-out test set
#         (currently only training loss is tracked, no validation metric).
#   - [ ] Add early stopping + a validation split instead of a fixed epoch
#         count.
#   - [ ] Bring in side features beyond raw user/item IDs (e.g. item genre,
#         recency, user activity level) — currently pure ID-embedding MLP,
#         which limits generalization to cold-start users/items.
#   - [ ] Hyperparameter search (embedding dim, hidden layer sizes, dropout,
#         learning rate) — current defaults are untuned guesses.
#   - [ ] Model checkpointing / reloading for the pipeline script.
# ---------------------------------------------------------------------------
