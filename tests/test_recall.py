import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import generate_synthetic_data, train_test_split
from src.recall.collaborative_filtering import ItemCFRecall


def _fit_model():
    df = generate_synthetic_data(n_users=100, n_items=60, n_interactions=2000, seed=1)
    dataset = train_test_split(df, test_ratio=0.2, seed=1)
    model = ItemCFRecall(top_k_neighbors=20)
    model.fit(dataset.train, dataset.n_users, dataset.n_items)
    return model, dataset


def test_fit_produces_similarity_matrix():
    model, dataset = _fit_model()
    assert model.item_sim is not None
    assert model.item_sim.shape == (dataset.n_items, dataset.n_items)


def test_recommend_excludes_seen_items():
    model, dataset = _fit_model()
    user_id = int(dataset.train["user_id"].iloc[0])
    seen = set(
        dataset.train.loc[dataset.train["user_id"] == user_id, "item_id"].tolist()
    )
    recs = model.recommend(user_id, top_n=10)
    rec_items = {r.item_id for r in recs}
    assert rec_items.isdisjoint(seen)


def test_recommend_cold_start_user_returns_empty():
    model, dataset = _fit_model()
    # a user id with no training interactions (beyond n_users range is invalid,
    # so instead pick a user and clear their row conceptually by using a
    # brand-new id past the fitted range would break shapes — instead assert
    # on an existing user with zero train rows, if any exist).
    all_users = set(range(dataset.n_users))
    active_users = set(dataset.train["user_id"].tolist())
    cold_users = all_users - active_users
    if not cold_users:
        return  # no cold-start users in this synthetic split, nothing to check
    cold_user = next(iter(cold_users))
    assert model.recommend(cold_user, top_n=10) == []


def test_recall_at_k_is_between_0_and_1():
    model, dataset = _fit_model()
    score = model.evaluate_recall_at_k(dataset.test, k=20)
    assert 0.0 <= score <= 1.0
