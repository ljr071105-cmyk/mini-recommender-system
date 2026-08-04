"""
Demo: run the full two-stage pipeline (recall -> rank) for a sample user.

If models/mlp_ranker.pt doesn't exist yet (ranking stage not trained),
this falls back to recall-only ordering and says so.

Usage:
    python -m scripts.run_pipeline
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import ensure_data, train_test_split
from src.pipeline import TwoStageRecommender
from src.recall.collaborative_filtering import ItemCFRecall

RANK_CHECKPOINT = "models/mlp_ranker.pt"


def main():
    df = ensure_data()
    dataset = train_test_split(df, test_ratio=0.2)

    recall_model = ItemCFRecall(top_k_neighbors=50)
    recall_model.fit(dataset.train, dataset.n_users, dataset.n_items)

    recommender = TwoStageRecommender.load_rank_checkpoint(
        recall_model, RANK_CHECKPOINT, dataset.n_users, dataset.n_items
    )

    sample_user = int(dataset.test["user_id"].iloc[0])
    results = recommender.recommend(sample_user, recall_n=100, final_n=10)

    print(f"[pipeline] final recommendations for user {sample_user}:")
    for item, score in results:
        print(f"  item={item}  score={score:.4f}")


if __name__ == "__main__":
    main()
