"""Item-based collaborative filtering exactly as specified in Part C task 5."""
import numpy as np
import pandas as pd


class ItemCF:
    def __init__(self, n_items=80, k=10):
        self.n_items, self.k = n_items, k

    def fit(self, ratings):
        self.global_mean = float(ratings.rating.mean())
        self.user_mean = ratings.groupby("user_id").rating.mean().to_dict()
        self.rated = ratings.groupby("user_id").apply(
            lambda g: dict(zip(g.restaurant_id.astype(int), g.rating.astype(float))), include_groups=False).to_dict()
        users = sorted(self.user_mean)
        uidx = {u: n for n, u in enumerate(users)}
        M = np.zeros((len(users), self.n_items))                 # unrated entries count as 0
        centred = ratings.rating.values - ratings.user_id.map(self.user_mean).values
        M[ratings.user_id.map(uidx).values, ratings.restaurant_id.values - 1] = centred
        norms = np.linalg.norm(M, axis=0)
        denom = np.outer(norms, norms)
        with np.errstate(invalid="ignore", divide="ignore"):
            S = np.where(denom > 0, (M.T @ M) / denom, 0.0)
        self.sim = S                                              # S[i-1, j-1] = cos(item i, item j)
        return self

    def predict(self, u, i):
        if u not in self.user_mean:
            return self.global_mean
        mu = self.user_mean[u]
        nb = [(self.sim[i - 1, j - 1], j, r) for j, r in self.rated[u].items() if j != i and self.sim[i - 1, j - 1] > 0]
        if not nb:
            return mu
        nb.sort(key=lambda t: (-t[0], t[1]))                      # highest similarity, ties -> smaller id
        nb = nb[: self.k]
        num = sum(s * (r - mu) for s, _, r in nb)
        den = sum(abs(s) for s, _, _ in nb)
        return mu + num / den

    def top_n(self, u, n=5, exclude=None):
        exclude = exclude if exclude is not None else set(self.rated.get(u, {}))
        preds = [(round(self.predict(u, i), 6), i) for i in range(1, self.n_items + 1) if i not in exclude]
        preds.sort(key=lambda t: (-t[0], t[1]))
        return preds[:n]
