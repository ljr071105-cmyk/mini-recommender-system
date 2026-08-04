"""
Train and evaluate the recall stage (item-based collaborative filtering).

Usage:
    python -m scripts.train_recall
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import ensure_data, train_test_split
from src.recall.collaborative_filtering import ItemCFRecall


def main():
    df = ensure_data()
    dataset = train_test_split(df, test_ratio=0.2)

    print(
        f"[train_recall] n_users={dataset.n_users} n_items={dataset.n_items} "
        f"train={len(dataset.train)} test={len(dataset.test)}"
    )

    model = ItemCFRecall(top_k_neighbors=50)
    model.fit(dataset.train, dataset.n_users, dataset.n_items)

    for k in (10, 20, 50):
        recall_at_k = model.evaluate_recall_at_k(dataset.test, k=k)
        print(f"[train_recall] Recall@{k} = {recall_at_k:.4f}")

    sample_user = int(dataset.test["user_id"].iloc[0])
    recs = model.recommend(sample_user, top_n=10)
    print(f"[train_recall] sample recall candidates for user {sample_user}:")
    for r in recs:
        print(f"  item={r.item_id}  score={r.score:.4f}")


if __name__ == "__main__":
    main()
