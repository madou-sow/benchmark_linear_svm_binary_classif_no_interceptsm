"""
solvers/lightning.py
====================
Solveur lightning (LinearSVC) pour le SVM primal.
Deux interfaces :
  - LightningSVMSolver  : classe standalone avec monitoring des ressources,
                          utilisable depuis benchmark_runner.py
  - Solver (BaseSolver) : interface benchopt standard

Correctif par rapport à la version initiale :
  - Le paramètre C est maintenant passé au constructeur LinearSVC(C=self.C, ...)
  - Ajout de la classe standalone LightningSVMSolver avec ResourceMonitor
"""

import os
import sys

import numpy as np

# ── Ajout du répertoire racine au path pour importer resource_monitor ────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resource_monitor import ResourceMonitor

# ── Import conditionnel de lightning ────────────────────────────────────
try:
    from lightning.classification import LinearSVC as LightningLinearSVC
    LIGHTNING_AVAILABLE = True
except ImportError:
    LIGHTNING_AVAILABLE = False

# ── Import conditionnel de benchopt ─────────────────────────────────────
try:
    from benchopt import BaseSolver, safe_import_context
    BENCHOPT = True
except ImportError:
    BENCHOPT = False


# =========================================================================
# Classe standalone avec monitoring
# =========================================================================

class LightningSVMSolver:
    """
    LinearSVC (lightning) standalone avec suivi des ressources.

    Parameters
    ----------
    C : float
        Paramètre de régularisation (passé à lightning.LinearSVC).
    n_iter : int
        Nombre max d'itérations.
    monitor_interval : float
        Intervalle d'échantillonnage du moniteur (s).
    """

    def __init__(self, C: float = 1.0, n_iter: int = 100,
                 monitor_interval: float = 0.05):
        self.C = C
        self.n_iter = n_iter
        self.monitor_interval = monitor_interval
        self.coef_ = None
        self.resource_metrics: dict = {}

    def fit(self, X, y) -> "LightningSVMSolver":
        if not LIGHTNING_AVAILABLE:
            raise ImportError(
                "Le package 'sklearn-contrib-lightning' n'est pas installé.\n"
                "Installez-le avec :  conda install -c conda-forge sklearn-contrib-lightning\n"
                "ou :                 pip install sklearn-contrib-lightning"
            )

        # C est obligatoirement passé ici — bug corrigé vs version initiale
        clf = LightningLinearSVC(
            C=self.C,
            loss="hinge",
            max_iter=self.n_iter,
            warm_start=False,
            tol=0,
        )

        monitor = ResourceMonitor(
            interval=self.monitor_interval,
            name=f"lightning[C={self.C}]",
        )
        monitor.start()
        clf.fit(X, y)
        monitor.stop()

        # coef_ shape : (1, n_features) en binaire → flatten() donne (n_features,)
        self.coef_ = clf.coef_.flatten()
        self.resource_metrics = monitor.report()
        print(monitor.summary())
        return self

    @property
    def beta(self):
        return self.coef_

    def predict(self, X):
        return np.sign(X @ self.coef_)


# =========================================================================
# Version benchopt (interface Solver)
# =========================================================================

if BENCHOPT:
    from benchopt import BaseSolver, safe_import_context

    with safe_import_context() as import_ctx:
        from lightning.classification import LinearSVC as _LightningLinearSVC

    class Solver(BaseSolver):
        name = "lightning"
        stop_strategy = "iteration"

        install_cmd = "conda"
        requirements = ["sklearn-contrib-lightning"]

        def set_objective(self, X, y, C):
            self.X, self.y, self.C = X, y, C
            # ── Correctif : C transmis au constructeur ──
            self.clf = _LightningLinearSVC(
                C=self.C,
                warm_start=False,
                tol=0,
                loss="hinge",
            )
            self._solver = LightningSVMSolver(C=C)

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

    if not LIGHTNING_AVAILABLE:
        print("⚠  lightning non disponible — installez sklearn-contrib-lightning")
        sys.exit(1)

    X, y = make_classification(n_samples=400, n_features=20, random_state=0)
    y = 2.0 * y - 1.0
    X = StandardScaler().fit_transform(X)

    solver = LightningSVMSolver(C=1.0, n_iter=200)
    solver.fit(X, y)
    acc = (solver.predict(X) == y).mean()
    print(f"Précision train : {acc:.2%}")
    print("Métriques détaillées :")
    for k, v in solver.resource_metrics.items():
        print(f"  {k:25s}: {v:.6f}" if isinstance(v, float)
              else f"  {k:25s}: {v}")
