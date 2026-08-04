import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from src.data import generate_synthetic_data, train_test_split
from src.rank.mlp_ctr import CTRDataset, MLPRanker, predict_scores, train_epoch


def test_ctr_dataset_has_balanced_negatives():
    df = generate_synthetic_data(n_users=20, n_items=30, n_interactions=200, seed=2)
    dataset = train_test_split(df, test_ratio=0.2, seed=2)
    ctr_dataset = CTRDataset(
        dataset.train, dataset.n_users, dataset.n_items, n_negatives=3
    )
    labels = ctr_dataset.labels
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    assert n_pos > 0
    # roughly 3x negatives per positive (allowing for sampling collisions)
    assert n_neg >= n_pos


def test_forward_pass_shapes():
    model = MLPRanker(n_users=50, n_items=40, embedding_dim=8, hidden_dims=(16, 8))
    users = torch.randint(0, 50, (4,))
    items = torch.randint(0, 40, (4,))
    logits = model(users, items)
    assert logits.shape == (4,)


def test_train_epoch_reduces_loss_over_a_few_steps():
    df = generate_synthetic_data(n_users=30, n_items=25, n_interactions=500, seed=3)
    dataset = train_test_split(df, test_ratio=0.2, seed=3)
    ctr_dataset = CTRDataset(
        dataset.train, dataset.n_users, dataset.n_items, n_negatives=3
    )
    loader = DataLoader(ctr_dataset, batch_size=64, shuffle=True)

    device = torch.device("cpu")
    model = MLPRanker(n_users=dataset.n_users, n_items=dataset.n_items).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    first_loss = train_epoch(model, loader, optimizer, device)
    for _ in range(5):
        last_loss = train_epoch(model, loader, optimizer, device)

    assert last_loss < first_loss


def test_predict_scores_range():
    model = MLPRanker(n_users=10, n_items=10, embedding_dim=4, hidden_dims=(8,))
    scores = predict_scores(model, user_id=0, item_ids=[1, 2, 3], device=torch.device("cpu"))
    assert scores.shape == (3,)
    assert ((scores >= 0) & (scores <= 1)).all()
