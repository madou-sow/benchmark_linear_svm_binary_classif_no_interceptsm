"""
solvers/sklearn.py
==================
Solveur scikit-learn LinearSVC (liblinear) pour le SVM primal.
Inclut le monitoring des ressources.
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from resource_monitor import ResourceMonitor

from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC

try:
    from benchopt import BaseSolver, safe_import_context
    BENCHOPT = True
except ImportError:
    BENCHOPT = False


# =========================================================================
# Classe standalone
# =========================================================================

class SklearnSVMSolver:
    """
    LinearSVC (liblinear) avec suivi des ressources.

    Parameters
    ----------
    C : float
        Paramètre de régularisation.
    n_iter : int
        Nombre max d'itérations.
    solver : str
        Solver liblinear (seul 'liblinear' supporté actuellement).
    monitor_interval : float
        Intervalle d'échantillonnage du moniteur (s).
    """

    def __init__(self, C: float = 1.0, n_iter: int = 100,
                 solver: str = "liblinear",
                 monitor_interval: float = 0.05):
        self.C = C
        self.n_iter = n_iter
        self.solver = solver
        self.monitor_interval = monitor_interval
        self.coef_ = None
        self.resource_metrics: dict = {}

    def fit(self, X, y) -> "SklearnSVMSolver":
        warnings.filterwarnings("ignore", category=ConvergenceWarning)

        clf = LinearSVC(
            C=self.C,
            penalty="l2",
            dual=True,
            fit_intercept=False,
            tol=1e-12,
            loss="hinge",
            max_iter=self.n_iter,
        )

        monitor = ResourceMonitor(
            interval=self.monitor_interval,
            name=f"sklearn[{self.solver}]",
        )
        monitor.start()
        clf.fit(X, y)
        monitor.stop()

        self.coef_ = clf.coef_.flatten()
        self.resource_metrics = monitor.report()
        # n_iter_ est un int dans sklearn >= 1.3 et un ndarray dans les versions
        # antérieures — on normalise dans les deux cas.
        n_iter_val = clf.n_iter_
        self.resource_metrics["sklearn_n_iter"] = int(
            n_iter_val[0] if hasattr(n_iter_val, "__len__") else n_iter_val
        )
        print(monitor.summary())
        return self

    @property
    def beta(self):
        return self.coef_

    def predict(self, X):
        return np.sign(X @ self.coef_)


# =========================================================================
# Version benchopt
# =========================================================================

if BENCHOPT:
    from benchopt import BaseSolver, safe_import_context

    class Solver(BaseSolver):
        name = "sklearn"

        install_cmd = "conda"
        requirements = ["scikit-learn"]

        parameters = {
            "solver": ["liblinear"],
        }
        parameter_template = "solver={solver}"

        def set_objective(self, X, y, C):
            self.X, self.y, self.C = X, y, C
            self._solver = SklearnSVMSolver(C=C, solver=self.solver)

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

    solver = SklearnSVMSolver(C=1.0, n_iter=1000)
    solver.fit(X, y)
    acc = (solver.predict(X) == y).mean()
    print(f"Précision train : {acc:.2%}")
    print("Métriques détaillées :")
    for k, v in solver.resource_metrics.items():
        print(f"  {k:25s}: {v:.6f}" if isinstance(v, float)
              else f"  {k:25s}: {v}")
