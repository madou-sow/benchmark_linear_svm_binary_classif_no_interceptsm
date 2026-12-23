"""
datasets/cluster1data5120w512sm.py
===================================
Dataset CSV réel (CO2, T°C → clusters) avec centrage-réduction.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# --- Ajout du répertoire parent au path pour importer resource_monitor ---
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from resource_monitor import ResourceMonitor

try:
    from benchopt import BaseDataset, safe_import_context
    with safe_import_context():
        pass
    BENCHOPT = True
except ImportError:
    BENCHOPT = False


# =========================================================================
# Version standalone (sans benchopt)
# =========================================================================

def load_cluster_data_sm(csv_path: str | None = None) -> dict:
    """
    Charge le CSV CO2/T°C, le convertit en classification binaire
    (Cluster 1 = +1, reste = -1) et le centre-réduit.

    Parameters
    ----------
    csv_path : str, optional
        Chemin vers cluster1data5120w512.csv.
        Par défaut : ../datasets/cluster1data5120w512.csv

    Returns
    -------
    dict avec clés ``X`` (ndarray), ``y`` (ndarray), ``meta`` (dict ressources)
    """
    if csv_path is None:
        csv_path = os.path.join(
            os.path.dirname(__file__), "cluster1data5120w512.csv"
        )

    monitor = ResourceMonitor(name="Dataset-sm")
    monitor.start()

    df    = pd.read_csv(csv_path)
    X     = df[["CO2", "T(°C)"]].values.astype(np.float64)
    y_raw = df["Cluster"].values
    y     = np.where(y_raw == 1, 1.0, -1.0)

    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    monitor.stop()
    meta = monitor.report()
    meta["scaler_mean"] = scaler.mean_.tolist()
    meta["scaler_std"]  = scaler.scale_.tolist()

    print(monitor.summary())
    return dict(X=X_scaled, y=y, meta=meta)


# =========================================================================
# Version benchopt
# =========================================================================

if BENCHOPT:
    from benchopt import BaseDataset, safe_import_context

    class Dataset(BaseDataset):
        name = "svm_cluster_sm"

        def get_data(self):
            csv_path = os.path.join(
                os.path.dirname(__file__), "cluster1data5120w512.csv"
            )
            result = load_cluster_data_sm(csv_path)
            return dict(X=result["X"], y=result["y"])


# =========================================================================
# Test rapide
# =========================================================================

if __name__ == "__main__":
    data = load_cluster_data_sm()
    X, y = data["X"], data["y"]
    print(f"X shape : {X.shape}  |  y unique : {np.unique(y)}  |  "
          f"balance : {(y == 1).mean():.2%} positifs")
    print("Ressources chargement :")
    for k, v in data["meta"].items():
        if isinstance(v, float):
            print(f"  {k:25s}: {v:.6f}")
        else:
            print(f"  {k:25s}: {v}")
