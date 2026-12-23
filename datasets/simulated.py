"""
datasets/simulated.py
=====================
Données simulées corrélées pour le benchmark SVM.
Inclut le monitoring des ressources à la génération.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from resource_monitor import ResourceMonitor

try:
    from benchopt import BaseDataset, safe_import_context
    with safe_import_context() as import_ctx:
        from benchopt.datasets import make_correlated_data
    BENCHOPT = True
except ImportError:
    BENCHOPT = False


# =========================================================================
# Génération standalone
# =========================================================================

def _make_correlated_data_fallback(n_samples, n_features, random_state=42):
    """Fallback si benchopt n'est pas disponible."""
    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_samples, n_features))
    beta = rng.standard_normal(n_features) / np.sqrt(n_features)
    y_cont = X @ beta + 0.1 * rng.standard_normal(n_samples)
    return X, y_cont, beta


def load_simulated(n_samples=300, n_features=1000, random_state=42) -> dict:
    """
    Génère un jeu de données corrélées et retourne X, y (binaire) + métriques.
    """
    monitor = ResourceMonitor(name=f"Simulated-{n_samples}x{n_features}")
    monitor.start()

    try:
        from benchopt.datasets import make_correlated_data
        X, y_cont, _ = make_correlated_data(
            n_samples=n_samples,
            n_features=n_features,
            random_state=random_state,
        )
    except Exception:
        X, y_cont, _ = _make_correlated_data_fallback(
            n_samples, n_features, random_state
        )

    y = 2.0 * (y_cont > 0) - 1.0

    monitor.stop()
    meta = monitor.report()
    meta["n_samples"]  = n_samples
    meta["n_features"] = n_features

    print(monitor.summary())
    return dict(X=X, y=y, meta=meta)


# =========================================================================
# Version benchopt
# =========================================================================

if BENCHOPT:
    from benchopt import BaseDataset, safe_import_context

    class Dataset(BaseDataset):
        name = "Simulated"

        parameters = {
            "n_samples, n_features": [
                (300, 1000),
                (1000, 300),
            ]
        }

        def __init__(self, n_samples=10, n_features=50, random_state=42):
            self.n_samples    = n_samples
            self.n_features   = n_features
            self.random_state = random_state

        def get_data(self):
            result = load_simulated(self.n_samples, self.n_features, self.random_state)
            return dict(X=result["X"], y=result["y"])


# =========================================================================
# Test rapide
# =========================================================================

if __name__ == "__main__":
    for ns, nf in [(300, 1000), (1000, 300)]:
        data = load_simulated(ns, nf)
        X, y = data["X"], data["y"]
        print(f"X={X.shape}  balance={( y==1).mean():.2%}")
        print()
