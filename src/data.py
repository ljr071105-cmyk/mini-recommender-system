"""
Data loading / preparation utilities.

Supports two sources:
  1. MovieLens 100k (``u.data``, tab-separated: user_id  item_id  rating  timestamp)
     Download from https://grouplens.org/datasets/movielens/100k/ and place
     ``u.data`` under ``data/ml-100k/``.
  2. A synthetic implicit-feedback dataset (for quick local testing without
     needing to download anything).

Everything downstream (recall + rank) only depends on a plain pandas
DataFrame with columns ``[user_id, item_id, rating, timestamp]``, so the two
sources are interchangeable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd


RATING_COLS = ["user_id", "item_id", "rating", "timestamp"]


def load_movielens_100k(path: str) -> pd.DataFrame:
    """Load the MovieLens 100k ``u.data`` file into a DataFrame."""
    df = pd.read_csv(
        path,
        sep="\t",
        names=RATING_COLS,
        engine="python",
    )
    return df


def generate_synthetic_data(
    n_users: int = 500,
    n_items: int = 300,
    n_interactions: int = 20000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic implicit-feedback dataset.

    Users are split into a handful of latent "taste clusters" so that
    collaborative-filtering signal actually exists (purely random data would
    make item-based CF meaningless).
    """
    rng = np.random.default_rng(seed)
    n_clusters = 8

    user_cluster = rng.integers(0, n_clusters, size=n_users)
    # each cluster prefers a random subset of ~20% of the items
    cluster_item_pref = {
        c: rng.choice(n_items, size=max(1, n_items // 5), replace=False)
        for c in range(n_clusters)
    }

    rows = []
    seen = set()
    attempts = 0
    while len(rows) < n_interactions and attempts < n_interactions * 10:
        attempts += 1
        u = int(rng.integers(0, n_users))
        c = user_cluster[u]
        # 80% of the time sample from the user's preferred items, else random
        if rng.random() < 0.8:
            i = int(rng.choice(cluster_item_pref[c]))
        else:
            i = int(rng.integers(0, n_items))
        if (u, i) in seen:
            continue
        seen.add((u, i))
        rating = int(rng.integers(3, 6)) if rng.random() < 0.85 else int(rng.integers(1, 3))
        rows.append((u, i, rating, 0))

    df = pd.DataFrame(rows, columns=RATING_COLS)
    return df.sort_values("user_id").reset_index(drop=True)


@dataclass
class Dataset:
    train: pd.DataFrame
    test: pd.DataFrame
    n_users: int
    n_items: int


def train_test_split(
    df: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42
) -> Dataset:
    """Leave-N-out style split: for every user, hold out ``test_ratio`` of
    their interactions for evaluation, keep the rest for training.
    """
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []

    for _, group in df.groupby("user_id"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * test_ratio)) if len(idx) > 1 else 0
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])

    train_df = df.loc[train_idx].reset_index(drop=True)
    test_df = df.loc[test_idx].reset_index(drop=True)

    n_users = df["user_id"].max() + 1
    n_items = df["item_id"].max() + 1
    return Dataset(train=train_df, test=test_df, n_users=n_users, n_items=n_items)


def ensure_data(data_dir: str = "data") -> pd.DataFrame:
    """Load MovieLens 100k if present under ``data/ml-100k/u.data``,
    otherwise fall back to synthetic data so the pipeline is always runnable.
    """
    ml_path = os.path.join(data_dir, "ml-100k", "u.data")
    if os.path.exists(ml_path):
        print(f"[data] loading MovieLens 100k from {ml_path}")
        return load_movielens_100k(ml_path)

    print("[data] MovieLens 100k not found under data/ml-100k/, "
          "generating synthetic interactions instead")
    return generate_synthetic_data()
