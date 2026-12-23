from typing import Optional

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function."""
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegression:
    """
    Binary L2-regularized Logistic Regression trained with Adam gradient descent.
    Supports class_weight='balanced' for imbalanced datasets.
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        lr: float = 0.05,
        class_weight: Optional[str] = None,
        random_state: int = 42,
        tol: float = 1e-5,
        batch_size: Optional[int] = 16384,
        **kwargs,
    ):
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.lr = float(lr)
        self.class_weight = class_weight
        self.random_state = int(random_state)
        self.tol = float(tol)
        self.batch_size = batch_size

        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[np.ndarray] = None
        self.classes_ = np.array([0, 1], dtype=np.int32)

    def _compute_sample_weights(self, y: np.ndarray) -> np.ndarray:
        n = len(y)
        if self.class_weight == "balanced":
            n_pos = float(np.sum(y == 1))
            n_neg = float(np.sum(y == 0))
            w_pos = n / (2.0 * n_pos) if n_pos > 0 else 1.0
            w_neg = n / (2.0 * n_neg) if n_neg > 0 else 1.0
            return np.where(y == 1, w_pos, w_neg).astype(np.float32)
        return np.ones(n, dtype=np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).ravel()
        n_samples, n_features = X_arr.shape

        sample_w = self._compute_sample_weights(y_arr)
        total_w = float(np.sum(sample_w)) + 1e-12
        reg = 1.0 / max(self.C, 1e-12)

        w = np.zeros(n_features, dtype=np.float64)
        pos_w = float(np.sum(sample_w * y_arr))
        p0 = np.clip(pos_w / total_w, 1e-6, 1.0 - 1e-6)
        b = float(np.log(p0 / (1.0 - p0)))

        m_w = np.zeros(n_features, dtype=np.float64)
        v_w = np.zeros(n_features, dtype=np.float64)
        m_b, v_b = 0.0, 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        use_minibatch = self.batch_size is not None and n_samples > self.batch_size
        rng = np.random.default_rng(self.random_state)
        n_epochs = min(self.max_iter, 60) if use_minibatch else self.max_iter

        prev_loss = np.inf
        step = 0

        for _ in range(n_epochs):
            if use_minibatch:
                order = rng.permutation(n_samples)
                slices = [order[i : i + self.batch_size] for i in range(0, n_samples, self.batch_size)]
            else:
                slices = [None]

            epoch_loss = 0.0
            for idx in slices:
                step += 1
                if idx is None:
                    Xb, yb, wb = X_arr, y_arr, sample_w
                    wb_sum = total_w
                else:
                    Xb, yb, wb = X_arr[idx], y_arr[idx], sample_w[idx]
                    wb_sum = float(np.sum(wb)) + 1e-12

                z = Xb @ w.astype(np.float32) + np.float32(b)
                probs = _sigmoid(z.astype(np.float64))
                err = (probs - yb) * wb

                grad_w = (Xb.T @ err.astype(np.float32)).astype(np.float64) / wb_sum + (reg / n_samples) * w
                grad_b = float(np.sum(err)) / wb_sum

                m_w = beta1 * m_w + (1.0 - beta1) * grad_w
                v_w = beta2 * v_w + (1.0 - beta2) * (grad_w * grad_w)
                m_w_hat = m_w / (1.0 - beta1 ** step)
                v_w_hat = v_w / (1.0 - beta2 ** step)
                w -= self.lr * m_w_hat / (np.sqrt(v_w_hat) + eps)

                m_b = beta1 * m_b + (1.0 - beta1) * grad_b
                v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)
                m_b_hat = m_b / (1.0 - beta1 ** step)
                v_b_hat = v_b / (1.0 - beta2 ** step)
                b -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

                p_clip = np.clip(probs, 1e-7, 1.0 - 1e-7)
                bce = -np.sum(wb * (yb * np.log(p_clip) + (1.0 - yb) * np.log(1.0 - p_clip))) / wb_sum
                epoch_loss += float(bce)

            avg_loss = epoch_loss / len(slices) + 0.5 * (reg / n_samples) * float(np.dot(w, w))
            if abs(prev_loss - avg_loss) < self.tol:
                break
            prev_loss = avg_loss

        self.coef_ = w.reshape(1, -1).astype(np.float64)
        self.intercept_ = np.array([b], dtype=np.float64)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None:
            raise ValueError("Call fit() before predict_proba().")
        X_arr = np.asarray(X, dtype=np.float32)
        z = X_arr @ self.coef_[0].astype(np.float32) + np.float32(self.intercept_[0])
        p1 = _sigmoid(z.astype(np.float64))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int32)
