"""
End-to-end two-stage pipeline: recall (item-based CF) -> rank (MLP CTR).

If a trained ranking checkpoint is available it re-scores the recall
candidates; otherwise it falls back to the recall stage's own similarity
score and prints a warning, since the ranking stage is still in progress.
"""

from __future__ import annotations

import os

import torch

from src.rank.mlp_ctr import MLPRanker, predict_scores
from src.recall.collaborative_filtering import ItemCFRecall


class TwoStageRecommender:
    def __init__(
        self,
        recall_model: ItemCFRecall,
        rank_model: MLPRanker | None = None,
        device: torch.device | None = None,
    ):
        self.recall_model = recall_model
        self.rank_model = rank_model
        self.device = device or torch.device("cpu")

    @classmethod
    def load_rank_checkpoint(
        cls, recall_model: ItemCFRecall, checkpoint_path: str, n_users: int, n_items: int
    ) -> "TwoStageRecommender":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rank_model = None
        if os.path.exists(checkpoint_path):
            rank_model = MLPRanker(n_users=n_users, n_items=n_items).to(device)
            rank_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            rank_model.eval()
        return cls(recall_model, rank_model, device)

    def recommend(self, user_id: int, recall_n: int = 100, final_n: int = 10):
        candidates = self.recall_model.recommend(user_id, top_n=recall_n)
        if not candidates:
            return []

        if self.rank_model is None:
            print(
                "[pipeline] no trained ranking checkpoint found — "
                "ranking stage is still in progress, falling back to "
                "recall similarity score as a proxy ranking."
            )
            ranked = sorted(candidates, key=lambda c: c.score, reverse=True)
            return [(c.item_id, c.score) for c in ranked[:final_n]]

        item_ids = [c.item_id for c in candidates]
        scores = predict_scores(self.rank_model, user_id, item_ids, self.device)
        order = scores.argsort()[::-1][:final_n]
        return [(item_ids[i], float(scores[i])) for i in order]
