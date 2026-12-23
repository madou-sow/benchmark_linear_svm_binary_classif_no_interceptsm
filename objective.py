"""
objective.py
============
Objectif SVM Classification Binaire (sans intercept) — version augmentée
avec métriques de ressources.

Compatible benchopt >= 1.3.
"""

import numpy as np
from benchopt import BaseObjective


class Objective(BaseObjective):
    min_benchopt_version = "1.3"
    name = "SVM Binary Classification (no intercept)"

    parameters = {
        "C": [1.0, 0.1],
    }

    def __init__(self, C=1.0):
        self.C = C

    # ------------------------------------------------------------------
    # Interface benchopt
    # ------------------------------------------------------------------

    def set_data(self, X, y):
        self.X, self.y = X, y
        self.n_features = self.X.shape[1]

    def get_one_result(self):
        return dict(beta=np.zeros(self.n_features))

    def evaluate_result(self, beta):
        """
        Valeur primal du SVM :  0.5 ||β||² + C · Σ max(0, 1 − yᵢ Xᵢβ)
        """
        projected_labels = self.X @ beta
        hinge_loss = np.maximum(1.0 - self.y * projected_labels, 0.0).sum()
        loss = self.C * hinge_loss
        pen  = 0.5 * np.dot(beta, beta)
        return loss + pen

    def get_objective(self):
        return dict(X=self.X, y=self.y, C=self.C)
