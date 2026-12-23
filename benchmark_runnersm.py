"""
benchmark_runner.py
===================

Cree par Mamadou SOW
Date : 04/05/2026

Lance le benchmark complet des solveurs SVM avec collecte des métriques
de ressources (RAM, CPU, énergie estimée, paquets réseau).

Solveurs : CD, L-BFGS-B, sklearn (liblinear), lightning
Datasets : cluster1data5120w512 (brut + centré-réduit), Simulated

Usage :
    python benchmark_runner.py [--n_iter N] [--C c1 c2] [--output results/]
    python benchmark_runner.py --n_iter 10 --output results/ 1>results/1.txt
"""

import argparse
import importlib.util as _ilu
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ── Répertoire du projet ──────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "solvers"))

from resource_monitor import ResourceMonitor
from cd       import CDSolver
from l_bfgs_b import LBFGSBSolver


def _load_local_solver(module_name: str, filename: str):
    """
    Charge un module depuis solvers/<filename> via importlib.
    Évite les conflits de noms avec les packages installés
    (ex. 'sklearn' vs le fichier local solvers/sklearn.py).
    """
    path = os.path.join(ROOT, "solvers", filename)
    spec = _ilu.spec_from_file_location(module_name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── sklearn local ────────────────────────────────────────────────────────
_sklearn_mod     = _load_local_solver("solver_sklearn",   "sklearn.py")
SklearnSVMSolver = _sklearn_mod.SklearnSVMSolver

# ── lightning local ──────────────────────────────────────────────────────
#_lightning_mod     = _load_local_solver("solver_lightning", "lightning.py")
_lightning_mod     = _load_local_solver("solver_lightning", "lightningsm.py")
LightningSVMSolver = _lightning_mod.LightningSVMSolver
LIGHTNING_AVAILABLE = _lightning_mod.LIGHTNING_AVAILABLE


# =========================================================================
# Chargement des données
# =========================================================================

def load_cluster_raw(csv_path: str) -> tuple:
    """CSV CO2/T°C → X, y (non normalisé)."""
    df = pd.read_csv(csv_path)
    X  = df[["CO2", "T(°C)"]].values.astype(np.float64)
    y  = np.where(df["Cluster"].values == 1, 1.0, -1.0)
    return X, y


def load_cluster_sm(csv_path: str) -> tuple:
    """CSV CO2/T°C → X, y (centré-réduit / StandardScaler)."""
    X, y = load_cluster_raw(csv_path)
    X = StandardScaler().fit_transform(X)
    return X, y


def load_simulated(n_samples: int, n_features: int,
                   random_state: int = 42) -> tuple:
    """Données synthétiques corrélées (benchopt ou fallback numpy)."""
    try:
        from benchopt.datasets import make_correlated_data
        X, y_cont, _ = make_correlated_data(
            n_samples=n_samples, n_features=n_features,
            random_state=random_state,
        )
    except Exception:
        rng = np.random.default_rng(random_state)
        X = rng.standard_normal((n_samples, n_features))
        beta = rng.standard_normal(n_features) / np.sqrt(n_features)
        y_cont = X @ beta + 0.1 * rng.standard_normal(n_samples)
    y = 2.0 * (y_cont > 0) - 1.0
    return X, y


# =========================================================================
# Objectif SVM
# =========================================================================

def svm_objective(X, y, beta, C: float) -> float:
    """Valeur primal : 0.5||beta||^2 + C * sum(max(0, 1 - yi*(Xi@beta)))."""
    hinge = np.maximum(1.0 - y * (X @ beta), 0.0).sum()
    return 0.5 * np.dot(beta, beta) + C * hinge


# =========================================================================
# Résultat d'un run
# =========================================================================

@dataclass
class RunResult:
    solver:      str
    dataset:     str
    C:           float
    n_iter:      int
    objective:   float
    accuracy:    float
    # Ressources
    wall_time_s:       float = 0.0
    cpu_time_s:        float = 0.0
    ram_peak_MB:       float = 0.0
    ram_mean_MB:       float = 0.0
    cpu_mean_pct:      float = 0.0
    cpu_max_pct:       float = 0.0
    energy_J:          float = 0.0
    energy_kWh:        float = 0.0
    net_packets_sent:  int   = 0
    net_packets_recv:  int   = 0
    net_bytes_sent:    int   = 0
    net_bytes_recv:    int   = 0
    extra:             dict  = field(default_factory=dict)


# =========================================================================
# Exécution d'un solveur
# =========================================================================

def run_solver(name: str, solver_obj, X, y, C: float, n_iter: int,
               dataset_name: str) -> RunResult:
    """Lance solver_obj.fit(X, y) et collecte les métriques."""
    print(f"\n{'='*60}")
    print(f"  Solveur : {name}  |  Dataset : {dataset_name}  |  C={C}")
    print(f"{'='*60}")

    solver_obj.fit(X, y)
    m = solver_obj.resource_metrics

    beta = solver_obj.beta
    obj  = svm_objective(X, y, beta, C)
    acc  = float((np.sign(X @ beta) == y).mean())

    extra = {k: v for k, v in m.items()
             if k not in RunResult.__dataclass_fields__}

    return RunResult(
        solver=name, dataset=dataset_name, C=C, n_iter=n_iter,
        objective=obj, accuracy=acc,
        wall_time_s      = m.get("wall_time_s",       0.0),
        cpu_time_s       = m.get("cpu_time_s",        0.0),
        ram_peak_MB      = m.get("ram_peak_MB",       0.0),
        ram_mean_MB      = m.get("ram_mean_MB",       0.0),
        cpu_mean_pct     = m.get("cpu_mean_pct",      0.0),
        cpu_max_pct      = m.get("cpu_max_pct",       0.0),
        energy_J         = m.get("energy_J",          0.0),
        energy_kWh       = m.get("energy_kWh",        0.0),
        net_packets_sent = m.get("net_packets_sent",  0),
        net_packets_recv = m.get("net_packets_recv",  0),
        net_bytes_sent   = m.get("net_bytes_sent",    0),
        net_bytes_recv   = m.get("net_bytes_recv",    0),
        extra=extra,
    )


# =========================================================================
# Benchmark principal
# =========================================================================

def run_benchmark(n_iter: int = 200, C_values: list = None,
                  output_dir: str = "results") -> pd.DataFrame:
    """
    Lance tous les solveurs sur tous les datasets et retourne un DataFrame
    de résultats avec les métriques de ressources.
    """
    if C_values is None:
        C_values = [1.0, 0.1]

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(ROOT, "datasets", "cluster1data5120w512.csv")

    if not LIGHTNING_AVAILABLE:
        print("⚠  [lightning] package non disponible — solveur ignoré.")
        print("   Pour l'activer : conda install -c conda-forge sklearn-contrib-lightning\n")

    # ── Définition des datasets ──────────────────────────────────────────
    datasets = {
        "Cluster-Raw":        load_cluster_raw(csv_path),
        "Cluster-SM":         load_cluster_sm(csv_path),
        "Simulated-300x1000": load_simulated(300, 1000),
        "Simulated-1000x300": load_simulated(1000, 300),
    }

    results = []

    for ds_name, (X, y) in datasets.items():
        print(f"\n{'#'*60}")
        print(f"  Dataset : {ds_name}  —  shape {X.shape}")
        print(f"{'#'*60}")

        for C in C_values:

            # ── CD ──────────────────────────────────────────────────────
            results.append(run_solver(
                "CD", CDSolver(C=C, n_iter=n_iter),
                X, y, C, n_iter, ds_name,
            ))

            # ── L-BFGS-B ────────────────────────────────────────────────
            results.append(run_solver(
                "L-BFGS-B", LBFGSBSolver(C=C, n_iter=n_iter),
                X, y, C, n_iter, ds_name,
            ))

            # ── sklearn (liblinear) ──────────────────────────────────────
            results.append(run_solver(
                "sklearn[liblinear]",
                SklearnSVMSolver(C=C, n_iter=n_iter),
                X, y, C, n_iter, ds_name,
            ))

            # ── lightning ───────────────────────────────────────────────
            if LIGHTNING_AVAILABLE:
                results.append(run_solver(
                    "lightning",
                    LightningSVMSolver(C=C, n_iter=n_iter),
                    X, y, C, n_iter, ds_name,
                ))
            else:
                # Ligne marquée N/A dans le tableau de résultats
                results.append(RunResult(
                    solver="lightning[N/A]",
                    dataset=ds_name, C=C, n_iter=n_iter,
                    objective=float("nan"), accuracy=float("nan"),
                ))

    # ── Consolidation ────────────────────────────────────────────────────
    rows = []
    for r in results:
        d = asdict(r)
        extra = d.pop("extra", {})
        d.update(extra)
        rows.append(d)

    df = pd.DataFrame(rows)

    # Sauvegarde
    ts       = time.strftime("%Y%m%d_%H%M%S")
    csv_out  = os.path.join(output_dir, f"benchmark_{ts}.csv")
    json_out = os.path.join(output_dir, f"benchmark_{ts}.json")

    df.to_csv(csv_out, index=False)
    with open(json_out, "w") as f:
        json.dump(rows, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"  Résultats sauvegardés :")
    print(f"    CSV  → {csv_out}")
    print(f"    JSON → {json_out}")
    print(f"{'='*60}\n")

    return df


# =========================================================================
# Affichage du résumé
# =========================================================================

def print_summary(df: pd.DataFrame):
    """Affiche un tableau récapitulatif formaté."""
    cols = [
        "solver", "dataset", "C",
        "objective", "accuracy",
        "wall_time_s", "cpu_time_s",
        "ram_peak_MB", "cpu_mean_pct",
        "energy_J",
        "net_packets_sent", "net_packets_recv",
        "net_bytes_sent", "net_bytes_recv",
    ]
    display = df[[c for c in cols if c in df.columns]].copy()

    def _fmt_bytes(v):
        try:
            return "N/A" if v != v else f"{v/1024:.1f}Ko"
        except Exception:
            return "N/A"

    fmt = {
        "objective":      "{:.4f}",
        "accuracy":       "{:.2%}",
        "wall_time_s":    "{:.3f}s",
        "cpu_time_s":     "{:.3f}s",
        "ram_peak_MB":    "{:.1f}",
        "cpu_mean_pct":   "{:.1f}%",
        "energy_J":       "{:.4f}",
        "net_bytes_sent": _fmt_bytes,
        "net_bytes_recv": _fmt_bytes,
    }
    for col, f in fmt.items():
        if col in display.columns:
            if callable(f):
                display[col] = display[col].apply(f)
            else:
                display[col] = display[col].apply(
                    lambda v, ff=f: "N/A" if v != v else ff.format(v)
                )

    print("\n" + "="*110)
    print("  RÉSUMÉ DU BENCHMARK")
    print("="*110)
    print(display.to_string(index=False))
    print("="*110 + "\n")


# =========================================================================
# Point d'entrée
# =========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark SVM avec monitoring des ressources"
    )
    parser.add_argument("--n_iter", type=int, default=200,
                        help="Nombre d'itérations par solveur (défaut : 200)")
    parser.add_argument("--C", type=float, nargs="+", default=[1.0, 0.1],
                        help="Valeurs de C (défaut : 1.0 0.1)")
    parser.add_argument("--output", type=str, default="results",
                        help="Répertoire de sortie")
    args = parser.parse_args()

    df = run_benchmark(n_iter=args.n_iter, C_values=args.C,
                       output_dir=args.output)
    print_summary(df)
