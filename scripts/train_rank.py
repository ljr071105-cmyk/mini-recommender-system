"""
Train the ranking stage (PyTorch MLP for CTR prediction).

STATUS: work in progress — see src/rank/mlp_ctr.py TODOs. This script runs
end-to-end and will save a checkpoint, but there's no validation metric or
early stopping yet, so treat the resulting model as a rough baseline, not a
finished ranker.

Usage:
    python -m scripts.train_rank
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from src.data import ensure_data, train_test_split
from src.rank.mlp_ctr import CTRDataset, MLPRanker, train_epoch

CHECKPOINT_PATH = "models/mlp_ranker.pt"


def main():
    df = ensure_data()
    dataset = train_test_split(df, test_ratio=0.2)

    train_dataset = CTRDataset(
        dataset.train, dataset.n_users, dataset.n_items, n_negatives=4
    )
    loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLPRanker(n_users=dataset.n_users, n_items=dataset.n_items).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    n_epochs = 5
    print(f"[train_rank] training on {len(train_dataset)} samples, device={device}")
    for epoch in range(1, n_epochs + 1):
        avg_loss = train_epoch(model, loader, optimizer, device)
        print(f"[train_rank] epoch {epoch}/{n_epochs}  loss={avg_loss:.4f}")

    Path("models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"[train_rank] saved checkpoint to {CHECKPOINT_PATH}")
    print(
        "[train_rank] NOTE: no held-out AUC/GAUC evaluation yet — "
        "this is a training-loss-only baseline. See TODOs in "
        "src/rank/mlp_ctr.py."
    )


if __name__ == "__main__":
    main()
