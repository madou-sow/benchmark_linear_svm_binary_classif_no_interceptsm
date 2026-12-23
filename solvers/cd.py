"""
solvers/cd.py
=============
Solveur Coordinate Descent (dual) pour le SVM primal.
Inclut le monitoring des ressources pour chaque appel à run().
"""

import os
import sys

import numpy as np
from scipy.sparse import issparse

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from resource_monitor import ResourceMonitor

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(f):
        return f

try:
    from benchopt import BaseSolver, safe_import_context
    from benchopt.stopping_criterion import SufficientProgressCriterion
    BENCHOPT = True
except ImportError:
    BENCHOPT = False


# ------------------------------------------------------------------
# Noyaux numériques (compilés si numba disponible)
# ------------------------------------------------------------------

@njit
def _clip(x, C):
    if x > C:
        return C
    if x < 0.0:
        return 0.0
    return x


@njit
def _cd_dense(yX, C, L, n_iter):
    """CD dual sur matrice dense (yX = X * y[:, None])."""
    n_samples, n_features = yX.shape
    mu = np.zeros(n_samples)
    w  = np.zeros(n_features)
    for _ in range(n_iter):
        for j in range(n_samples):
            if L[j] == 0.0:
                continue
            alpha_j   = 1.0 / L[j]
            old_mu_j  = mu[j]
            grad_f_j  = yX[j] @ w - 1.0
            new_mu_j  = _clip(old_mu_j - alpha_j * grad_f_j, C)
            if new_mu_j != old_mu_j:
                w    += yX[j] * (new_mu_j - old_mu_j)
                mu[j] = new_mu_j
    return w


@njit
def _cd_sparse(yX_data, yX_indices, yX_indptr, C, L, n_features, n_iter):
    """CD dual sur matrice sparse CSR."""
    n_samples = len(yX_indptr) - 1
    w  = np.zeros(n_features)
    mu = np.zeros(n_samples)
    for _ in range(n_iter):
        for j in range(n_samples):
            if L[j] == 0.0:
                continue
            alpha_j  = 1.0 / L[j]
            old_mu_j = mu[j]
            start, end = yX_indptr[j], yX_indptr[j + 1]
            grad_f_j = -1.0
            for ind in range(start, end):
                grad_f_j += yX_data[ind] * w[yX_indices[ind]]
            new_mu_j = _clip(old_mu_j - alpha_j * grad_f_j, C)
            if new_mu_j != old_mu_j:
                for ind in range(start, end):
                    w[yX_indices[ind]] += yX_data[ind] * (new_mu_j - old_mu_j)
                mu[j] = new_mu_j
    return w


# =========================================================================
# Classe standalone
# =========================================================================

class CDSolver:
    """
    Solveur CD standalone avec suivi des ressources.

    Parameters
    ----------
    C : float
        Paramètre de régularisation.
    n_iter : int
        Nombre d'itérations.
    monitor_interval : float
        Intervalle d'échantillonnage du moniteur (s).
    """

    def __init__(self, C: float = 1.0, n_iter: int = 100,
                 monitor_interval: float = 0.05):
        self.C = C
        self.n_iter = n_iter
        self.monitor_interval = monitor_interval
        self.beta = None
        self.resource_metrics: dict = {}

    def fit(self, X, y) -> "CDSolver":
        monitor = ResourceMonitor(interval=self.monitor_interval, name="CD")
        monitor.start()

        if issparse(X):
            yX = X.multiply(y[:, None]).tocsr()
            L  = np.array((X.multiply(X)).sum(axis=1)).squeeze()
            self.beta = np.asarray(
                _cd_sparse(yX.data, yX.indices, yX.indptr,
                           self.C, L, X.shape[1], self.n_iter)
            ).flatten()
        else:
            yX = np.ascontiguousarray(X * y[:, None])
            L  = (X ** 2).sum(axis=1)
            self.beta = np.asarray(
                _cd_dense(yX, self.C, L, self.n_iter)
            ).flatten()

        monitor.stop()
        self.resource_metrics = monitor.report()
        print(monitor.summary())
        return self

    def predict(self, X):
        return np.sign(X @ self.beta)


# =========================================================================
# Version benchopt
# =========================================================================

if BENCHOPT:
    from benchopt import BaseSolver, safe_import_context
    from benchopt.stopping_criterion import SufficientProgressCriterion

    class Solver(BaseSolver):
        name = "CD"

        install_cmd = "conda"
        requirements = ["numba"]

        stop_strategy = "iteration"
        support_sparse = True
        stopping_criterion = SufficientProgressCriterion(eps=1e-4, patience=10)

        def set_objective(self, X, y, C):
            self.X, self.y, self.C = X, y, C
            self._solver = CDSolver(C=C, n_iter=1)
            # Pré-compilation numba
            self._solver.fit(X[:2], y[:2])

        def run(self, n_iter):
            self._solver.n_iter = n_iter
            self._solver.fit(self.X, self.y)

        def get_result(self):
            return dict(beta=self._solver.beta)


# =========================================================================
# Test rapide
# =========================================================================

if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.preprocessing import StandardScaler

    X, y = make_classification(n_samples=400, n_features=20,
                               random_state=0)
    y = 2.0 * y - 1.0
    X = StandardScaler().fit_transform(X)

    solver = CDSolver(C=1.0, n_iter=200)
    solver.fit(X, y)
    acc = (solver.predict(X) == y).mean()
    print(f"Précision train : {acc:.2%}")
    print("Métriques détaillées :")
    for k, v in solver.resource_metrics.items():
        print(f"  {k:25s}: {v:.6f}" if isinstance(v, float) else f"  {k:25s}: {v}")
