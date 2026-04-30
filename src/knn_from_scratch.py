"""
knn_from_scratch.py
KNN classifier using only NumPy — no sklearn training logic.
Used in: notebooks/digit_recognition.ipynb
"""
import numpy as np


class KNNScratch:
    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X, y):
        self.X_train_ = X.astype(np.float32)
        self.y_train_ = y
        return self

    def _euclidean_distances(self, X_test):
        sq_train = np.sum(self.X_train_ ** 2, axis=1)
        sq_test  = np.sum(X_test ** 2, axis=1)
        cross    = X_test @ self.X_train_.T
        dists_sq = sq_test[:, None] + sq_train[None, :] - 2 * cross
        return np.sqrt(np.clip(dists_sq, 0, None))

    def predict(self, X_test, batch_size=500, verbose=True):
        n     = len(X_test)
        preds = np.empty(n, dtype=self.y_train_.dtype)
        n_b   = (n + batch_size - 1) // batch_size
        for b in range(n_b):
            lo, hi = b * batch_size, min((b+1) * batch_size, n)
            batch  = X_test[lo:hi].astype(np.float32)
            dists  = self._euclidean_distances(batch)
            k_idx  = np.argpartition(dists, self.k, axis=1)[:, :self.k]
            for i, lab in enumerate(self.y_train_[k_idx]):
                v, c = np.unique(lab, return_counts=True)
                preds[lo+i] = v[np.argmax(c)]
            if verbose:
                print(f"  {hi}/{n} ({hi/n*100:.0f}%)", end='\r')
        return preds

    def score(self, X_test, y_true, batch_size=500):
        return float(np.mean(
            self.predict(X_test, batch_size=batch_size, verbose=False) == y_true
        ))