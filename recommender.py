import math
import pandas as pd


def build_matrix(ratings_df: pd.DataFrame, track_ids: list) -> pd.DataFrame:
    """Build a User x Track utility matrix (rows = users, cols = tracks)."""
    users = sorted(ratings_df["user"].unique().tolist())
    matrix = pd.DataFrame(index=users, columns=track_ids, dtype=float)
    for _, row in ratings_df.iterrows():
        if row["track_id"] in matrix.columns:
            matrix.loc[row["user"], row["track_id"]] = float(row["rating"])
    return matrix


def item_similarity(matrix: pd.DataFrame) -> dict:
    """Centered cosine (Pearson-style) similarity between every pair of tracks."""
    means = matrix.mean(axis=0)
    cols = list(matrix.columns)
    sim = {}

    for a in cols:
        sim[a] = {}
        for b in cols:
            if a == b:
                sim[a][b] = 1.0
                continue

            dot = 0.0
            norm_a = 0.0
            norm_b = 0.0

            for user in matrix.index:
                ra = matrix.loc[user, a]
                rb = matrix.loc[user, b]
                if pd.notna(ra) and pd.notna(rb):
                    da = ra - means[a]
                    db = rb - means[b]
                    dot += da * db
                    norm_a += da * da
                    norm_b += db * db

            if norm_a == 0 or norm_b == 0:
                sim[a][b] = 0.0
            else:
                sim[a][b] = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))

    return sim


def recommend_for_user(
    user_ratings: dict,
    matrix: pd.DataFrame,
    sim: dict,
    top_n: int = 8,
    k: int = 3,
) -> list:
    """Predict ratings for unrated tracks using top-K similar tracks the user rated."""
    recs = []

    for track_id in matrix.columns:
        if track_id in user_ratings:
            continue

        neighbors = []
        for rated_id, rating in user_ratings.items():
            score = sim.get(track_id, {}).get(rated_id, 0.0)
            if score > 0:
                neighbors.append((rated_id, score, rating))

        neighbors.sort(key=lambda x: x[1], reverse=True)
        top_k = neighbors[:k]
        if not top_k:
            continue

        num = 0.0
        den = 0.0
        for _, score, rating in top_k:
            num += score * rating
            den += abs(score)

        if den > 0:
            pred = min(5.0, max(1.0, num / den))
            recs.append({"track_id": track_id, "score": pred, "neighbors": top_k})

    recs.sort(key=lambda x: x["score"], reverse=True)
    return recs[:top_n]


def compute_rmse_helper(matrix: pd.DataFrame) -> dict:
    """Leave-one-out RMSE comparing Item-Item CF against a Popularity baseline."""
    cf_sq = []
    pop_sq = []
    global_mean = float(matrix.stack().mean()) if not matrix.stack().empty else 3.0

    for user in matrix.index:
        train = matrix.drop(index=user)
        sim = item_similarity(train)
        means = train.mean(axis=0)
        row = matrix.loc[user].dropna()

        for track_id, true_rating in row.items():
            others = {k: v for k, v in row.items() if k != track_id}
            neighbors = []
            for rated_id, rating in others.items():
                score = sim.get(track_id, {}).get(rated_id, 0.0)
                if score > 0:
                    neighbors.append((rated_id, score, rating))
            neighbors.sort(key=lambda x: x[1], reverse=True)
            neighbors = neighbors[:3]

            if neighbors:
                num = sum(s * r for _, s, r in neighbors)
                den = sum(abs(s) for _, s, _ in neighbors)
                if den > 0:
                    cf_pred = num / den
                    pop_val = means.get(track_id, global_mean)
                    pop_pred = global_mean if pd.isna(pop_val) else float(pop_val)
                    cf_sq.append((cf_pred - true_rating) ** 2)
                    pop_sq.append((pop_pred - true_rating) ** 2)

    if not cf_sq:
        return {"cf_rmse": None, "pop_rmse": None, "n": 0}

    return {
        "cf_rmse": round(math.sqrt(sum(cf_sq) / len(cf_sq)), 3),
        "pop_rmse": round(math.sqrt(sum(pop_sq) / len(pop_sq)), 3),
        "n": len(cf_sq),
    }
