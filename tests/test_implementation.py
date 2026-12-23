"""
tests/test_implementation.py
================================================================================
Verifies that our simple from-scratch NumPy implementations in src/implementation/
match scikit-learn on standard, edge, and imbalanced cases.
================================================================================
"""

import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.metrics import (
    accuracy_score as sk_accuracy,
    average_precision_score as sk_ap,
    balanced_accuracy_score as sk_bal_acc,
    brier_score_loss as sk_brier,
    confusion_matrix as sk_cm,
    f1_score as sk_f1,
    precision_recall_curve as sk_pr_curve,
    precision_score as sk_precision,
    recall_score as sk_recall,
    roc_auc_score as sk_roc_auc,
    roc_curve as sk_roc_curve,
)
from sklearn.preprocessing import StandardScaler as SkStandardScaler

from src.implementation import (
    LogisticRegression,
    StandardScaler,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


class TestSimpleML(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = rng.normal(loc=5.0, scale=2.5, size=(600, 8)).astype(np.float32)
        # Add a constant column to verify zero-variance handling
        self.X[:, 3] = 7.0
        true_w = np.array([1.2, -0.8, 0.5, 0.0, 0.9, -0.4, 0.2, -0.6])
        logits = ((self.X - 5.0) / 2.5) @ true_w - 2.0
        probs = 1.0 / (1.0 + np.exp(-logits))
        self.y = (rng.random(len(self.X)) < probs).astype(np.int32)
        self.scores = np.round(probs + rng.normal(0.0, 0.05, size=len(self.X)), 2)
        self.scores = np.clip(self.scores, 0.0, 1.0)
        self.preds = (self.scores >= 0.3).astype(np.int32)

    def test_standard_scaler(self):
        my_s = StandardScaler(copy=True)
        sk_s = SkStandardScaler(copy=True)
        X_my = my_s.fit_transform(self.X)
        X_sk = sk_s.fit_transform(self.X)
        np.testing.assert_allclose(X_my, X_sk, atol=1e-5)

        # In-place copy=False mode
        X_buf = self.X.copy()
        my_inplace = StandardScaler(copy=False)
        my_inplace.fit_transform(X_buf)
        np.testing.assert_allclose(X_buf, X_sk, atol=1e-5)

    def test_classification_metrics(self):
        np.testing.assert_array_equal(
            confusion_matrix(self.y, self.preds, labels=[0, 1]),
            sk_cm(self.y, self.preds, labels=[0, 1]),
        )
        self.assertAlmostEqual(accuracy_score(self.y, self.preds), sk_accuracy(self.y, self.preds), places=10)
        self.assertAlmostEqual(
            balanced_accuracy_score(self.y, self.preds),
            sk_bal_acc(self.y, self.preds),
            places=10,
        )
        self.assertAlmostEqual(precision_score(self.y, self.preds), sk_precision(self.y, self.preds), places=10)
        self.assertAlmostEqual(recall_score(self.y, self.preds), sk_recall(self.y, self.preds), places=10)
        self.assertAlmostEqual(f1_score(self.y, self.preds), sk_f1(self.y, self.preds), places=10)
        self.assertAlmostEqual(brier_score_loss(self.y, self.scores), sk_brier(self.y, self.scores), places=10)

    def test_curves_and_aucs_with_ties(self):
        my_p, my_r, my_t = precision_recall_curve(self.y, self.scores)
        sk_p, sk_r, sk_t = sk_pr_curve(self.y, self.scores)
        np.testing.assert_allclose(my_t, sk_t, atol=1e-10)
        np.testing.assert_allclose(my_p, sk_p, atol=1e-10)
        np.testing.assert_allclose(my_r, sk_r, atol=1e-10)

        self.assertAlmostEqual(average_precision_score(self.y, self.scores), sk_ap(self.y, self.scores), places=10)

        my_fpr, my_tpr, _ = roc_curve(self.y, self.scores)
        sk_fpr, sk_tpr, _ = sk_roc_curve(self.y, self.scores, drop_intermediate=False)
        np.testing.assert_allclose(my_fpr, sk_fpr, atol=1e-10)
        np.testing.assert_allclose(my_tpr, sk_tpr, atol=1e-10)

        self.assertAlmostEqual(roc_auc_score(self.y, self.scores), sk_roc_auc(self.y, self.scores), places=10)

    def test_logistic_regression_balanced(self):
        scaler = StandardScaler()
        Xs = scaler.fit_transform(self.X)
        my_lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, lr=0.05, random_state=42)
        sk_lr = SkLogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=42)
        my_lr.fit(Xs, self.y)
        sk_lr.fit(Xs, self.y)

        p_my = my_lr.predict_proba(Xs)[:, 1]
        p_sk = sk_lr.predict_proba(Xs)[:, 1]
        # Simple Adam should closely match sklearn's L-BFGS ranking and probabilities
        self.assertAlmostEqual(roc_auc_score(self.y, p_my), sk_roc_auc(self.y, p_sk), delta=0.01)
        self.assertLess(np.mean(np.abs(p_my - p_sk)), 0.05)


if __name__ == "__main__":
    unittest.main()
