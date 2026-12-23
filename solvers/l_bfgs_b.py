"""
solvers/l_bfgs_b.py
===================
Solveur L-BFGS-B (dual) pour le SVM primal.
Inclut le monitoring des ressources pour chaque appel à run().
"""

import os
import sys

import numpy as np
from numpy.linalg import norm
from scipy.optimize import fmin_l_bfgs_b
from scipy.sparse import issparse

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from resource_monitor import ResourceMonitor

try:
    from benchopt import BaseSolver
    from benchopt.stopping_criterion import SufficientProgressCriterion
    BENCHOPT = True
except ImportError:
    BENCHOPT = False


# =========================================================================
# Classe standalone
# =========================================================================

class LBFGSBSolver:
    """
    Solveur L-BFGS-B (dual SVM) standalone avec suivi des ressources.

    La fonction duale est :
        D(μ) = −0.5 ||Σ μᵢ yᵢ Xᵢ||² + Σ μᵢ
    On minimise son opposé (formulation scipy) :
        f(μ) = 0.5 ||μᵀ·(y⊙X)||² − Σ μᵢ
    Avec les contraintes 0 ≤ μᵢ ≤ C.

    Parameters
    ----------
    C : float
        Paramètre de régularisation.
    n_iter : int
        Nombre max d'itérations L-BFGS-B.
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

    def fit(self, X, y) -> "LBFGSBSolver":
        C = self.C
        n_samples = X.shape[0]

        # Pré-calcul de yX = y[:, None] * X
        if issparse(X):
            yX = X.multiply(y[:, None])
        else:
            yX = X * y[:, None]

        def f(mu):
            w = mu @ yX
            return 0.5 * np.dot(w, w) - np.sum(mu)

        def gradf(mu):
            w = mu @ yX
            if issparse(yX):
                return np.asarray(w @ yX.T).flatten() - 1.0
            return w @ yX.T - 1.0

        monitor = ResourceMonitor(interval=self.monitor_interval, name="L-BFGS-B")
        monitor.start()

        mu0    = np.zeros(n_samples)
        bounds = [(0.0, C)] * n_samples
        mu_hat, _, info = fmin_l_bfgs_b(
            f, mu0, gradf,
            bounds=bounds,
            pgtol=0.0,
            factr=0.0,
            maxiter=self.n_iter,
        )

        if issparse(X):
            self.beta = np.asarray((mu_hat * y) @ X).flatten()
        else:
            self.beta = np.asarray((mu_hat * y) @ X).flatten()

        monitor.stop()
        self.resource_metrics = monitor.report()
        self.resource_metrics["lbfgsb_n_iterations"] = info.get("nit", -1)
        self.resource_metrics["lbfgsb_n_fevals"]     = info.get("funcalls", -1)
        print(monitor.summary())
        return self

    def predict(self, X):
        return np.sign(X @ self.beta)


# =========================================================================
# Version benchopt
# =========================================================================

if BENCHOPT:
    from benchopt import BaseSolver
    from benchopt.stopping_criterion import SufficientProgressCriterion

    class Solver(BaseSolver):
        name = "L-BFGS-B"

        stop_strategy = "iteration"
        support_sparse = True
        stopping_criterion = SufficientProgressCriterion(eps=1e-4, patience=10)

        def set_objective(self, X, y, C):
            self.X, self.y, self.C = X, y, C
            self._solver = LBFGSBSolver(C=C)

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

    X, y = make_classification(n_samples=400, n_features=20, random_state=0)
    y = 2.0 * y - 1.0
    X = StandardScaler().fit_transform(X)

    solver = LBFGSBSolver(C=1.0, n_iter=500)
    solver.fit(X, y)
    acc = (solver.predict(X) == y).mean()
    print(f"Précision train : {acc:.2%}")
    print("Métriques détaillées :")
    for k, v in solver.resource_metrics.items():
        print(f"  {k:25s}: {v:.6f}" if isinstance(v, float)
              else f"  {k:25s}: {v}")
