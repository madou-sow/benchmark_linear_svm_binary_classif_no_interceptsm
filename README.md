# Comparative Analysis of Large-Scale Linear SVM Solvers
**Summary**

Based on the paper *"Comparative Analysis of Large Scale SVM Solvers : Convergence, Resource Consumption and Energy Footprint"* by Mamadou Sow and Christophe Cérin (LIPN CNRS 7030, Université Sorbonne Paris Nord).

--- 
## 1. Executive Summary & Context
This study provides an empirical evaluation of numerical solvers for **unbiased linear Support Vector Machines (SVM)** for binary classification:
$$\min_{w \in \mathbb{R}^d} \frac{1}{2} \|w\|^2 + C \sum_{i=1}^n \max(0, 1 - y_i w^T x_i)^2$$

Beyond traditional algorithmic convergence (objective value vs. iterations), the authors measure **system-level resource consumption** including CPU time, peak RAM memory, multi-core parallelism, and **energy footprint in Joules**.

---
## 2. Solvers & Experimental Setup

### Benchmarked Solvers
1. **Coordinate Descent (CD):** Dual solver optimized via JIT compilation using **Numba**.
2. **L-BFGS-B:** Limited-memory Quasi-Newton method called via `scipy.optimize`.
3. **`sklearn[liblinear]`:** Python wrapper around the C++ C-LIBLINEAR library.
4. **`lightning`:** Fast dual/primal solver featuring active coordinate selection.

### Benchmarking Architecture (`benchopt` + `ResourceMonitor`)
- Integrated into **`benchopt`** for reproducible benchmarking.
- **`ResourceMonitor` thread:** Samples system metrics every 50 ms during solver execution.
- **Metrics tracked:** Wall-clock time ($t_{\text{wall}}$), CPU time ($t_{\text{CPU}}$), Parallelism ratio ($\rho = t_{\text{CPU}} / t_{\text{wall}}$), RAM usage, Network traffic, and Energy consumption ($E_{\text{Joules}}$).

### Benchmark Datasets
- **IoT Sensor Data:** 2D real-world sensor streams (`IoT-sensor`).
- **Moderate Dense Synthetic Data:** e.g., `Simulated-1000x300`, `Simulated-500x200`.
- **High-Dimensional Sparse Text Data:** `news20.binary` ($n = 19,996$, $d = 1,355,191$, $99.96\%$ sparsity).

---
## 2. Solvers & Experimental Setup

### Benchmarked Solvers
1. **Coordinate Descent (CD):** Dual solver optimized via JIT compilation using **Numba**.
2. **L-BFGS-B:** Limited-memory Quasi-Newton method called via `scipy.optimize`.
3. **`sklearn[liblinear]`:** Python wrapper around the C++ C-LIBLINEAR library.
4. **`lightning`:** Fast dual/primal solver featuring active coordinate selection.

### Benchmarking Architecture (`benchopt` + `ResourceMonitor`)
- Integrated into **`benchopt`** for reproducible benchmarking.
- **`ResourceMonitor` thread:** Samples system metrics every 50 ms during solver execution.
- **Metrics tracked:** Wall-clock time ($t_{\text{wall}}$), CPU time ($t_{\text{CPU}}$), Parallelism ratio ($\rho = t_{\text{CPU}} / t_{\text{wall}}$), RAM usage, Network traffic, and Energy consumption ($E_{\text{Joules}}$).

### Benchmark Datasets
- **IoT Sensor Data:** 2D real-world sensor streams (`IoT-sensor`).
- **Moderate Dense Synthetic Data:** e.g., `Simulated-1000x300`, `Simulated-500x200`.
- **High-Dimensional Sparse Text Data:** `news20.binary` ($n = 19,996$, $d = 1,355,191$, $99.96\%$ sparsity).

---
## 3. Key Findings & Insights

### ⚡ 1. Energy Footprint & Efficiency
- On dense synthetic datasets, **L-BFGS-B consumes up to 26× more energy than `sklearn` or `CD`** (3,536 J vs. 134 J on `Simulated-1000x300` for $C=0.1$).
- L-BFGS-B spends massive compute searching for sub-decimal objective precision that provides no practical gain in classification accuracy.

### 🏋️ 2. High-Dimensional Sparse Data (*No Free Lunch*)
- On `news20.binary` ($d > 1.35 \times 10^6$), **`sklearn[liblinear]` is 10× to 35× faster** than CD and L-BFGS-B.
- **`lightning` fails to converge** on high-dimensional sparse text data within reasonable bounds.
- **CD** performs best on moderate dense datasets (~50 ms wall-clock time).

### 📈 3. Impact of Feature Preprocessing (`StandardScaler`)
- Feature standardization reduces CD execution time from **0.851 s to 0.050 s** (**17× speedup**) by improving matrix conditioning.

### 🔄 4. Multi-Core Parallelism & Metric Reproducibility
- **Parallelism:** L-BFGS-B heavily uses multi-core BLAS threads ($\rho = t_{\text{CPU}}/t_{\text{wall}} \approx 7.8$), which creates a deceptively low wall-clock time while consuming high energy.
- **Variability:** System metrics (CPU time, energy) show up to **93% inter-run variability** due to OS thread scheduling, whereas the objective value and RAM footprint are 100% deterministic and reproducible.

---
## 4. Solver Selection Guide

| Scenario / Constraints | Recommended Solver | Rationale |
| :--- | :--- | :--- |
| **High-Dimensional Sparse Data** ($d \gg 10^5$, e.g., Text/NLP) | **`sklearn[liblinear]`** | Optimized C++ routines handle extreme sparsity efficiently without memory bloat. |
| **Moderate Dense Data** (Standard tabular/IoT features) | **Coordinate Descent (CD)** | Lowest wall-clock time and minimal energy footprint when data is scaled. |
| **Energy-Constrained / Green AI Environments** | **CD** or **`sklearn`** | Up to 26× lower energy consumption compared to Quasi-Newton methods. |
| **Multi-Core Compute Nodes** | **L-BFGS-B** | High CPU utilization ($
ho \approx 7.8$), but watch out for excessive energy overhead. |

---
## Conclusion
No solver universally outperforms all others across all data regimes (*No Free Lunch Theorem*). However, **`sklearn[liblinear]` is the most robust and well-balanced default choice**, offering excellent convergence with moderate energy consumption.

---

## APPENDIX

---
## APPENDIX A
### PROJECT STRUCTURE
#### Folder Structure: Implementation of a resource monitoring system (RAM, CPU, energy, network packets) integrated into the benchopt architecture

---

```
benchmark_linear_svm_binary_classif_no_interceptsm:           
|-README.ipynb
|-README.rst
|-__cache__
|-__pycache__
|-benchmark_runner.py
|-objective.py
|-resource_monitor.py
|-test_config.py
|-datasets:
    |-__pycache__
    |-cluster1data5120w512.csv
    |-cluster1data5120w512.py
    |-cluster1data5120w512SS.py
    |-cluster1data5120w512sm.py
    |-libsvm.py
    |-simulated.py

|-datasets/__pycache__:
            |-cluster1data5120w512.cpython-311.pyc
            |-libsvm.cpython-311.pyc
            |-simulated.cpython-311.pyc

|-outputs:
    |-benchmark_linear_svm_binary_classif_no_interceptsm.html
    |-benchmark_linear_svm_binary_classif_no_interceptsm_benchopt_run_2026-05-05_11h43m35.html
    |-benchopt_run_2026-05-05_11h43m35.parquet
    |-cache_run_list.json

|-solvers:
    |-__pycache__
    |-cd.py
    |-l_bfgs_b.py
    |-lightning.py
    |-sklearn.py

|-solvers/__pycache__:
    |-cd.cpython-311.pyc
    |-l_bfgs_b.cpython-311.pyc
    |-lightning.cpython-311.pyc
    |-sklearn.cpython-311.pyc
|-results:
    |-1.txt
    |-2.txt
    |-benchmark_20260505_114526.csv
    |-benchmark_20260505_114526.json
    |-benchmark_20260505_114707.csv
    |-benchmark_20260505_114707.json
    |-benchmark_20260505_120945.csv
    |-benchmark_20260505_120945.json
    |-benchmark_20260505_121150.csv
    |-benchmark_20260505_121150.json

``` 

---

#### Role and Definition of Each File in the Benchopt Benchmark Structure:

##### 1. The Core of the Benchmark

**objective.py:**
   
* Definition: This is the central file that defines the mathematical problem to solve.
* Role: It contains the `Objective` class specifying the loss function (here, Hinge Loss for SVM) and the penalty (L2). It also defines how to evaluate a solver's performance via the `evaluate_result` method (computing the primal objective) and integrates various monitored resources (CPU, RAM, ENERGY, NETWORK PACKET).

---

```python

"""
objective.py
============

Implemented : Mamadou S.
Date : 2026, April 03
Definition: This is the central file that defines the mathematical problem to be solved.
Binary Classification SVM Objective (no intercept) — augmented version
with resource metrics. Compatible with benchopt >= 1.3.
Role: It contains the Objective class, which specifies the loss function 
      (here, the Hinge Loss for the SVM) and the penalty (L2). It also defines 
      how to evaluate the solver's performance using the evaluate_result method (calculating the primal objective).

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
    # benchopt interface
    # ------------------------------------------------------------------

    def set_data(self, X, y):
        self.X, self.y = X, y
        self.n_features = self.X.shape[1]

    def get_one_result(self):
        return dict(beta=np.zeros(self.n_features))

    def evaluate_result(self, beta):
        """
        Primal SVM value: 0.5 ||β||² + C · Σ max(0, 1 − yᵢ Xᵢβ)
        """
        projected_labels = self.X @ beta
        hinge_loss = np.maximum(1.0 - self.y * projected_labels, 0.0).sum()
        loss = self.C * hinge_loss
        pen  = 0.5 * np.dot(beta, beta)
        return loss + pen

    def get_objective(self):
        return dict(X=self.X, y=self.y, C=self.C)

```

**resource_monitor.py**

System resource monitoring during SVM solver execution.

Collected metrics:
  - RAM: peak and average (RSS in MB)
  - CPU: average and maximum percentage, CPU time (user + sys)
  - Energy: estimated via CPU_time * TDP (Joules), and normalized energy
  - Network: packets sent/received, bytes sent/received (delta during execution)

Standalone usage:
  - monitor = ResourceMonitor(interval=0.05)
  - monitor.start()
  - ... code to monitor ...
  - monitor.stop()
  - report = monitor.report()

---

```python
"""
resource_monitor.py

===================
Implemented : Mamadou S.
Date : 2026, April 03
Definition: System resource monitoring during SVM solver execution.
Role:
        Collected metrics:
          - RAM     : peak and average (RSS in MB)
          - CPU     : average and maximum percentage, CPU time (user + sys)
          - Energy  : estimated via CPU_time * TDP (Joules), and normalized energy
          - Network : packets sent/received, bytes sent/received (delta during execution)

        Standalone usage:
            monitor = ResourceMonitor(interval=0.05)
            monitor.start()
            ... code to monitor ...
            monitor.stop()
            report = monitor.report()
"""

import os
import time
import threading
import resource as _resource

import numpy as np
import psutil

# Estimated processor TDP in watts (Xeon @ 2.80GHz, typical server)
CPU_TDP_W = 150.0


class ResourceMonitor:
    """
    Resource monitor based on a background thread.

    Parameters
    ----------
    interval : float
        Sampling interval in seconds (default 50 ms).
    name : str
        Optional label for the report.
    """

    def __init__(self, interval: float = 0.05, name: str = ""):
        self.interval = interval
        self.name = name
        self._pid = os.getpid()
        self._proc = psutil.Process(self._pid)
        self._running = False
        self._thread = None
        self._samples: list[dict] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        """Starts background collection."""
        self._samples = []
        self._running = True
        self._net_start = psutil.net_io_counters()
        self._t_start = time.perf_counter()
        self._r_start = _resource.getrusage(_resource.RUSAGE_SELF)
        # First call to initialize the cpu_percent counter (always 0.0)
        self._proc.cpu_percent()
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """Stops collection and captures final counters."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._t_end = time.perf_counter()
        self._r_end = _resource.getrusage(_resource.RUSAGE_SELF)
        self._net_end = psutil.net_io_counters()
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()

    # ------------------------------------------------------------------
    # Internal collection
    # ------------------------------------------------------------------

    def _collect(self):
        while self._running:
            try:
                mem = self._proc.memory_info()
                cpu = self._proc.cpu_percent()  # % since last call
                self._samples.append({
                    "t":   time.perf_counter(),
                    "rss": mem.rss,
                    "cpu": cpu,
                })
            except psutil.NoSuchProcess:
                break
            time.sleep(self.interval)

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def report(self) -> dict:
        """
        Returns a dictionary of aggregated metrics.

        Keys:
            wall_time_s         Elapsed wall time (s)
            cpu_time_s          Total CPU time (user+sys) (s)
            ram_peak_MB         Peak RSS RAM (MB)
            ram_mean_MB         Average RSS RAM (MB)
            cpu_mean_pct        Average CPU % (can exceed 100 if multi-core)
            cpu_max_pct         Maximum CPU %
            energy_J            Estimated energy (J) = cpu_frac * TDP * wall_time
            energy_kWh          Same in kWh
            net_packets_sent    Network packets sent during execution
            net_packets_recv    Network packets received during execution
            net_bytes_sent      Bytes sent
            net_bytes_recv      Bytes received
        """
        t_elapsed = self._t_end - self._t_start
        cpu_time = (
            (self._r_end.ru_utime - self._r_start.ru_utime)
            + (self._r_end.ru_stime - self._r_start.ru_stime)
        )

        rss_vals = [s["rss"] for s in self._samples] or [0]
        cpu_vals = [s["cpu"] for s in self._samples] or [0]

        avg_cpu_frac = np.mean(cpu_vals) / 100.0
        energy_J = avg_cpu_frac * CPU_TDP_W * t_elapsed

        ns = self._net_start
        ne = self._net_end

        return {
            "wall_time_s":       t_elapsed,
            "cpu_time_s":        cpu_time,
            "ram_peak_MB":       max(rss_vals) / 1e6,
            "ram_mean_MB":       np.mean(rss_vals) / 1e6,
            "cpu_mean_pct":      float(np.mean(cpu_vals)),
            "cpu_max_pct":       float(max(cpu_vals)),
            "energy_J":          energy_J,
            "energy_kWh":        energy_J / 3_600_000,
            "net_packets_sent":  ne.packets_sent  - ns.packets_sent,
            "net_packets_recv":  ne.packets_recv  - ns.packets_recv,
            "net_bytes_sent":    ne.bytes_sent    - ns.bytes_sent,
            "net_bytes_recv":    ne.bytes_recv    - ns.bytes_recv,
        }

    def summary(self) -> str:
        """Returns a human-readable string of the report."""
        r = self.report()
        label = f"[{self.name}] " if self.name else ""
        return (
            f"{label}Duration        : {r['wall_time_s']:.3f} s\n"
            f"{label}CPU Time        : {r['cpu_time_s']:.3f} s\n"
            f"{label}RAM peak/avg    : {r['ram_peak_MB']:.1f} / {r['ram_mean_MB']:.1f} MB\n"
            f"{label}CPU avg/max     : {r['cpu_mean_pct']:.1f}% / {r['cpu_max_pct']:.1f}%\n"
            f"{label}Energy          : {r['energy_J']:.4f} J  ({r['energy_kWh']:.2e} kWh)\n"
            f"{label}Network packets : ↑{r['net_packets_sent']} packets / "
            f"↓{r['net_packets_recv']} packets  "
            f"({r['net_bytes_sent']/1024:.1f} KB sent, "
            f"{r['net_bytes_recv']/1024:.1f} KB received)\n"
        )


```

---

**benchmark_runner.py**

 - Runs the full benchmark of SVM solvers while collecting resource metrics
   (RAM, CPU, estimated energy, network packets).

 - Solvers: CD, L-BFGS-B, sklearn (liblinear)
 - Datasets: cluster1data5120w512 (raw + standardized), Simulated

 - Usage:
    - python benchmark_runner.py [--n_iter N] [--output results/]
    
    - python benchmark_runner.py --n_iter 10 --output results/
    
----

```python
"""
benchmark_runner.py
===================
Implemented : Mamadou S.
Date : 2026, April 03
Definition: Runs the full benchmark of SVM solvers while collecting resource metrics
            (RAM, CPU, estimated energy, network packets).
Role: 
        Solvers: CD, L-BFGS-B, sklearn (liblinear)
        Datasets: cluster1data5120w512 (raw + standardized), Simulated

Usage:
    python benchmark_runner.py [--n_iter N] [--output results/]
    python benchmark_runner.py --n_iter 10 --output results/ 1>results/1.txt

"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ── Project directory ─────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from resource_monitor import ResourceMonitor

# ── Import solvers ────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(ROOT, "solvers"))
from cd       import CDSolver
from l_bfgs_b import LBFGSBSolver
# Import local module solvers/sklearn.py via importlib to avoid
# naming conflict with the scikit-learn package.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "solver_sklearn",
    os.path.join(ROOT, "solvers", "sklearn.py"),
)
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SklearnSVMSolver = _mod.SklearnSVMSolver

# =========================================================================
# Data loading
# =========================================================================

def load_cluster_raw(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    """CSV CO2/T°C → X, y (unnormalized)."""
    df = pd.read_csv(csv_path)
    X  = df[["CO2", "T(°C)"]].values.astype(np.float64)
    y  = np.where(df["Cluster"].values == 1, 1.0, -1.0)
    return X, y


def load_cluster_sm(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    """CSV CO2/T°C → X, y (standardized)."""
    X, y = load_cluster_raw(csv_path)
    X = StandardScaler().fit_transform(X)
    return X, y


def load_simulated(n_samples: int, n_features: int,
                   random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Correlated synthetic data."""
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

#def load_libsvm

# =========================================================================
# SVM Objective
# =========================================================================

def svm_objective(X, y, beta, C: float) -> float:
    """Primal value: 0.5||β||² + C·Σ max(0, 1−yᵢ(Xβ)ᵢ)."""
    hinge = np.maximum(1.0 - y * (X @ beta), 0.0).sum()
    return 0.5 * np.dot(beta, beta) + C * hinge


# =========================================================================
# Run result
# =========================================================================

@dataclass
class RunResult:
    solver:      str
    dataset:     str
    C:           float
    n_iter:      int
    objective:   float
    accuracy:    float
    # Resources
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
# Solver execution
# =========================================================================

def run_solver(name: str, solver_obj, X, y, C: float, n_iter: int,
               dataset_name: str) -> RunResult:
    """Runs solver_obj.fit(X, y) and collects metrics."""
    print(f"\n{'='*60}")
    print(f"  Solver : {name}  |  Dataset : {dataset_name}  |  C={C}")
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
# Main benchmark
# =========================================================================

def run_benchmark(n_iter: int = 200, C_values: list[float] = None,
                  output_dir: str = "results") -> pd.DataFrame:
    """
    Runs all solvers on all datasets and returns a DataFrame
    of results with resource metrics.
    """
    if C_values is None:
        C_values = [1.0, 0.1]

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(ROOT, "datasets", "cluster1data5120w512.csv")

    # ── Dataset definitions ──────────────────────────────────────────────
    datasets = {
        "Cluster-Raw":   load_cluster_raw(csv_path),
        "Cluster-SM":    load_cluster_sm(csv_path),
        "Simulated-300x1000": load_simulated(300, 1000),
        "Simulated-1000x300": load_simulated(1000, 300),
    }

    results: list[RunResult] = []

    for ds_name, (X, y) in datasets.items():
        print(f"\n{'#'*60}")
        print(f"  Dataset : {ds_name}  —  shape {X.shape}")
        print(f"{'#'*60}")

        for C in C_values:
            # ── CD ──────────────────────────────────────────────────────
            r = run_solver(
                "CD", CDSolver(C=C, n_iter=n_iter),
                X, y, C, n_iter, ds_name,
            )
            results.append(r)

            # ── L-BFGS-B ────────────────────────────────────────────────
            r = run_solver(
                "L-BFGS-B", LBFGSBSolver(C=C, n_iter=n_iter),
                X, y, C, n_iter, ds_name,
            )
            results.append(r)

            # ── sklearn ─────────────────────────────────────────────────
            r = run_solver(
                "sklearn[liblinear]",
                SklearnSVMSolver(C=C, n_iter=n_iter),
                X, y, C, n_iter, ds_name,
            )
            results.append(r)

    # ── Consolidation ────────────────────────────────────────────────────
    rows = []
    for r in results:
        d = asdict(r)
        extra = d.pop("extra", {})
        d.update(extra)
        rows.append(d)

    df = pd.DataFrame(rows)

    # Save
    ts = time.strftime("%Y%m%d_%H%M%S")
    csv_out  = os.path.join(output_dir, f"benchmark_{ts}.csv")
    json_out = os.path.join(output_dir, f"benchmark_{ts}.json")

    df.to_csv(csv_out, index=False)
    with open(json_out, "w") as f:
        json.dump(rows, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"  Results saved:")
    print(f"    CSV  → {csv_out}")
    print(f"    JSON → {json_out}")
    print(f"{'='*60}\n")

    return df


# =========================================================================
# Summary display
# =========================================================================

def print_summary(df: pd.DataFrame):
    """Displays a formatted summary table."""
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

    # Readable formatting
    fmt = {
        "objective":        "{:.4f}",
        "accuracy":         "{:.2%}",
        "wall_time_s":      "{:.3f}s",
        "cpu_time_s":       "{:.3f}s",
        "ram_peak_MB":      "{:.1f}",
        "cpu_mean_pct":     "{:.1f}%",
        "energy_J":         "{:.4f}",
        "net_bytes_sent":   lambda v: f"{v/1024:.1f}KB",
        "net_bytes_recv":   lambda v: f"{v/1024:.1f}KB",
    }
    for col, f in fmt.items():
        if col in display.columns:
            if callable(f):
                display[col] = display[col].apply(f)
            else:
                display[col] = display[col].apply(lambda v, ff=f: ff.format(v))

    print("\n" + "="*100)
    print("  BENCHMARK SUMMARY")
    print("="*100)
    print(display.to_string(index=False))
    print("="*100 + "\n")


# =========================================================================
# Entry point
# =========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SVM Benchmark with resource monitoring"
    )
    parser.add_argument("--n_iter",  type=int, default=200,
                        help="Number of iterations per solver (default: 200)")
    parser.add_argument("--C",       type=float, nargs="+", default=[1.0, 0.1],
                        help="Values of C (default: 1.0 0.1)")
    parser.add_argument("--output",  type=str, default="results",
                        help="Output directory")
    args = parser.parse_args()

    df = run_benchmark(n_iter=args.n_iter, C_values=args.C,
                       output_dir=args.output)
    print_summary(df)

```

--

##### 2. Datasets (Data)

These files provide the matrices *X* (features) and vectors *y* (targets/labels) to the objective.

**datasets/cluster1data5120w512.csv:**

* Definition: A raw data file in CSV format.
* Role: Contains real measurements (CO2, Temperature) associated with clusters. This is the "field" data source.

**datasets/cluster1data5120w512.py:**

* Definition: Python script inheriting from `BaseDataset`.
* Role: Loads the CSV file above, cleans the data, and transforms it into a binary classification problem (e.g., Class 1 vs. the rest) to be compatible with the SVM objective.

---

```python
from benchopt import BaseDataset, safe_import_context
with safe_import_context() as import_ctx:
 import numpy as np
 import pandas as pd
 import os

# All datasets must be named `Dataset` and inherit from `BaseDataset`
class Dataset(BaseDataset):

    # Name to select the dataset in the CLI and to display the results.
    name = "svm_cluster"

    def get_data(self):
        
        # Get the absolute path of the CSV located in the same folder
        csv_path = os.path.join(os.path.dirname(__file__), 'cluster1data5120w512.csv')
        df = pd.read_csv(csv_path)

        # Separate features (X) from target (y)
        # Assume we want to predict 'Cluster' from 'CO2' and 'T(°C)'
        X = df[['CO2', 'T(°C)']].values
        y = df['Cluster'].values

        # Transform into binary classification:
        # Class 1 is positive, the rest is negative
        y_binary = np.where(y == 1, 1., -1.)

        return dict(X=X, y=y_binary)

```
---

**datasets/libsvm.py:**

* Definition: Wrapper for data from the LibSVM library.
* Role: Automatically downloads reference datasets (such as `news20`) from the internet to test solvers on large, sparse data.

---

```python
from benchopt import BaseDataset
from benchopt import safe_import_context

with safe_import_context() as import_ctx:
    from libsvmdata import fetch_libsvm

class Dataset(BaseDataset):

    name = "libsvm"
    parameters = {
        'dataset': ["news20.binary"],
    }
    install_cmd = 'conda'
    requirements = ['pip:libsvmdata']

    def __init__(self, dataset="news20.binary"):
        self.dataset = dataset
        self.X, self.y = None, None

    def get_data(self):

        if self.X is None:
            self.X, self.y = fetch_libsvm(self.dataset)
        #data = dict(X=self.X, y=self.y)
        #return self.X.shape[1], data
        #return data
        return dict(X=self.X, y=self.y) # Removed self.X.shape[1]
```

---

**datasets/simulated.py:**

* Definition: Synthetic data generator.
* Role: Creates controlled random data (number of samples, number of variables) to test algorithm behavior under precise theoretical conditions.

---

```python

"""
datasets/simulated.py
=====================
Correlated simulated data for the SVM benchmark.
Includes resource monitoring during generation.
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
# Standalone generation
# =========================================================================

def _make_correlated_data_fallback(n_samples, n_features, random_state=42):
    """Fallback if benchopt is not available."""
    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_samples, n_features))
    beta = rng.standard_normal(n_features) / np.sqrt(n_features)
    y_cont = X @ beta + 0.1 * rng.standard_normal(n_samples)
    return X, y_cont, beta


def load_simulated(n_samples=300, n_features=1000, random_state=42) -> dict:
    """
    Generates a correlated dataset and returns X, y (binary) + metrics.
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
# benchopt version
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
# Quick test
# =========================================================================

if __name__ == "__main__":
    for ns, nf in [(300, 1000), (1000, 300)]:
        data = load_simulated(ns, nf)
        X, y = data["X"], data["y"]
        print(f"X={X.shape}  balance={( y==1).mean():.2%}")
        print()

```

---

##### 3. Solvers (Optimization Algorithms)

Each file contains a different method to find the coefficients $\beta$ that minimize the function defined in the objective.

The benchmark works well for the 3 solvers. Add lightning. Two issues to resolve: 1) `lightning.py` is designed only for benchopt; a standalone `LightningSVMSolver` class with monitoring must be added; 2) `benchmark_runner.py` must import and include it in the loop.
Two issues in the current `lightning.py`: parameter `C` is not passed to the `LinearSVC` constructor, and there is no standalone class with monitoring. The table correctly displays `lightning[N/A]` when the package is not installed, and will display actual metrics when it is.

* `solvers/l_bfgs_b.py`: Uses the quasi-Newton L-BFGS-B algorithm (via scipy).
  It uses gradient information to converge faster than simple gradient descent.

---

```python
"""
solvers/l_bfgs_b.py
===================
L-BFGS-B (dual) solver for the primal SVM.
Includes resource monitoring for each call to run().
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
# Standalone class
# =========================================================================

class LBFGSBSolver:
    """
    Standalone L-BFGS-B (dual SVM) solver with resource tracking.

    The dual function is:
        D(μ) = −0.5 ||Σ μᵢ yᵢ Xᵢ||² + Σ μᵢ
    We minimize its negative (scipy formulation):
        f(μ) = 0.5 ||μᵀ·(y⊙X)||² − Σ μᵢ
    Subject to constraints 0 ≤ μᵢ ≤ C.

    Parameters
    ----------
    C : float
        Regularization parameter.
    n_iter : int
        Max number of L-BFGS-B iterations.
    monitor_interval : float
        Monitor sampling interval (s).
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

        # Pre-compute yX = y[:, None] * X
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
# benchopt version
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
# Quick test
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
    print(f"Train accuracy: {acc:.2%}")
    print("Detailed metrics:")
    for k, v in solver.resource_metrics.items():
        print(f"  {k:25s}: {v:.6f}" if isinstance(v, float)
              else f"  {k:25s}: {v}")

```

---
  
* `solvers/cd.py`: Implements Coordinate Descent (often via the dual).
  It is an iterative algorithm that optimizes one variable at a time. Uses `numba` for speed.
  
---

```python
"""
solvers/cd.py
=============
Coordinate Descent (dual) solver for the primal SVM.
Includes resource monitoring for each call to run().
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
# Numerical kernels (compiled if numba is available)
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
    """Dual CD on dense matrix (yX = X * y[:, None])."""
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
    """Dual CD on sparse CSR matrix."""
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
# Standalone class
# =========================================================================

class CDSolver:
    """
    Standalone CD solver with resource tracking.

    Parameters
    ----------
    C : float
        Regularization parameter.
    n_iter : int
        Number of iterations.
    monitor_interval : float
        Monitor sampling interval (s).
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
# benchopt version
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
            # Pre-compile numba
            self._solver.fit(X[:2], y[:2])

        def run(self, n_iter):
            self._solver.n_iter = n_iter
            self._solver.fit(self.X, self.y)

        def get_result(self):
            return dict(beta=self._solver.beta)


# =========================================================================
# Quick test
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
    print(f"Train accuracy: {acc:.2%}")
    print("Detailed metrics:")
    for k, v in solver.resource_metrics.items():
        print(f"  {k:25s}: {v:.6f}" if isinstance(v, float) else f"  {k:25s}: {v}")

```

---


* `solvers/lightning.py`: Wrapper for the `lightning` library.
  Uses optimized C++ implementations of SDCA or linear SVM solvers.

---

```python
"""
lightning.py
"""

from benchopt import BaseSolver, safe_import_context

with safe_import_context() as import_ctx:
    from lightning.classification import LinearSVC

class Solver(BaseSolver):
    name = "lightning"
    stop_strategy = "iteration"

    install_cmd = "conda"
    requirements = ["sklearn-contrib-lightning"]

    def set_objective(self, X, y, C):
        self.X, self.y, self.C = X, y, C
        self.clf = LinearSVC(warm_start=False, tol=0, loss="hinge")

    def run(self, n_iter):
        self.clf.max_iter = n_iter
        self.clf.fit(self.X, self.y)

    def get_result(self):
        #return self.clf.coef_.ravel()
        return dict(beta=self.clf.coef_.flatten())
```

---

* `solvers/sklearn.py`: Uses scikit-learn's `LinearSVC` class (based on the `liblinear` library).
  This is often the reference baseline for the benchmark.

---

```python

"""
sklearn.py
"""

import warnings

from benchopt import BaseSolver, safe_import_context


with safe_import_context() as import_ctx:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.svm import LinearSVC


class Solver(BaseSolver):
    name = 'sklearn'

    install_cmd = 'conda'
    requirements = ['scikit-learn']

    parameters = {
        'solver': ['liblinear'],
    }
    parameter_template = "solver={solver}"

    def set_objective(self, X, y, C):
        self.X, self.y, self.C = X, y, C

        warnings.filterwarnings('ignore', category=ConvergenceWarning)

        self.clf = LinearSVC(C=self.C, penalty='l2', dual=True,
                             fit_intercept=False, tol=1e-12,
                             loss='hinge')

    def run(self, n_iter):
        self.clf.max_iter = n_iter
        self.clf.fit(self.X, self.y)

    def get_result(self):
        #return self.clf.coef_.flatten()
        return dict(beta=self.clf.coef_.flatten())
```

---

##### 4. Outputs (Results and Analysis)

These files are automatically generated by Benchopt after executing the `benchopt run` command.

**outputs/\*.html (HTML files):**

* Definition: Interactive reports.
* Role: They allow visualizing convergence curves (evolution of the objective function vs. time or iterations) in a web browser, comparing which solver is fastest.

**outputs/\*.parquet:**

* Definition: Compressed tabular data storage files.
* Role: They contain the raw results of each execution (exact time, objective value, parameters, etc.). This format is very efficient for subsequent re-analysis with pandas.

**outputs/cache_run_list.json:**

* Definition: Cache index file.
* Role: Benchopt uses it to track which combinations (Solver/Dataset/Parameters) have already been run. This avoids re-running long computations if nothing has changed, saving time on subsequent runs.


---
## APPENDIX B
### SAMPLE CO2 /TEMPERATURE DATA
```
CO2 T(C) Cluster
264 20.0 2
269 21.7 2
262 20.1 1
266 21.6 2
252 20.0 1

Class distribution after binarisation: Cluster 1 → y = +1
(≈27%), other → y = −1 (≈73%). Dataset dimensions: n = 512, d = 2.
```

---
## APPENDIX C
### RESOURCEMONITOR IMPLEMENTATION
```
class ResourceMonitor:
 def start(self):
  self.t0 = perf_counter()
  self.net0 = psutil.net_io_counters()
  self.rus0 = resource.getrusage(RUSAGE_SELF)
  self.proc = psutil.Process(os.getpid())
  self.proc.cpu_percent() # initialise (always 0.0)
  self._thread = Thread(target=self._sample, daemon=True)
  self._thread.start()

 def _sample(self): # background thread
  while self._running:
   rss = self.proc.memory_info().rss
   cpu = self.proc.cpu_percent()
   self.samples.append((time(), rss, cpu))
   sleep(0.05) # 50 ms sampling interval

def stop(self):
 self._running = False
 self.t1 = perf_counter()
 self.net1 = psutil.net_io_counters()
 self.rus1 = resource.getrusage(RUSAGE_SELF)

def report(self) -> dict:
 dt = self.t1 - self.t0
 cpu_t = delta(ru_utime + ru_stime)
 energy = mean(cpu_pct) / 100.0 * CPU_TDP_W * dt
 return {
   "wall_time_s": dt,
  "cpu_time_s": cpu_t,
  "ram_peak_MB": max(rss_samples) / 1e6,
  "energy_J": energy,
  "net_pkts_recv":
  net1.packets_recv - net0.packets_recv,
}
```

---

## TABLE 

---

### Table XI : Practical solver recommendations
Scenario | Recommended solver | Justification |
| :---: | :---: | :---: |
| Low-dimensional (*d ≤10*), energy constraint   | CD (after JIT warm-up)   | Very fast, near-zero energy on small data |
| High-dimensional sparse (*d ≥ n*, sparse)   | sklearn[liblinear]   | Optimised sparse BLAS; 10-35*x* faster |
| Maximum final accuracy (dense, large *n*)   | L-BFGS-B or sklearn   | L-BFGS-B marginally better; sklearn more energy-efficient |
| Dense data, fastest per-iteration convergence   | lightning   | Active coordinate selection |
| Normalised data, general-purpose   | sklearn[liblinear]   | Robustness and reproducibility across all tested scenarios |
| Embedded / energy-constrained deployment   | CD or sklearn   | Avoid L-BFGS-B (26*x* higher energy) |

### Table XII:  benchopt run metadata (*cache_run_list.json*).

| Run ID      |  *benchopt_allowbreak run_2026-05-05_1h43m35* |
| :---: | :---: |
| CPU cores   | 8 |
| RAM         | 7 GB |
| Platform    | Linux 6.8.0-110-generic, x86_64 |
| Processor   | Intel Core i5-10210U @ 1.60 GHz |
| NumPy       | 1.26.4 |
| SciPy       | 1.17.1 |
| Datasets    | *libsvm[news20.binary], Simulated[300 x1000],  Simulated[1000 x 300], svm_cluster, svm_cluster_sm, svm_cluster_ss* |
| Solvers     | CD, L-BFGS-B, lightning, sklearn[liblinear]  |

### Table XIII :  Complete benchmark results - Run 1 (2026-05-05, 11:47:07).

| Solver | Dataset |  C  | Objective | Acc. | Wall (s) | CPU (s)  | RAM pk (MB) | Energy (J) | Net pkt |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | 
| CD                 | Cluster-Raw        | 1.0 | 229.872 | 77.54\% | 0.851 |  1.428 | 373.58 |   199.43 | 20 |
| L-BFGS-B           | Cluster-Raw        | 1.0 | 655.233 | 77.54\% | 0.105 |  0.746 | 375.01 |    87.24 |  0 |
| sklearn[liblinear] | Cluster-Raw        | 1.0 | 289.100 | 77.54\% | 0.050 |  0.353 | 375.01 |     0.00 |  0 |
| CD                 | Cluster-Raw        | 0.1 |  22.990 | 77.54\% | 0.050 |  0.188 | 375.34 |   415.18 |  2 |
| L-BFGS-B           | Cluster-Raw        | 0.1 |  76.525 | 77.54\% | 0.054 |  0.390 | 375.34 |     0.00 |  1 |
| sklearn[liblinear] | Cluster-Raw        | 0.1 |  23.580 | 77.54\% | 0.050 |  0.354 | 375.34 |     0.00 |  1 |
| CD                 | Cluster-SM         | 1.0 | 287.086 | 70.70\% | 0.050 |  0.348 | 375.35 |     0.00 |  2 |
| L-BFGS-B           | Cluster-SM         | 1.0 | 287.084 | 70.70\% | 0.050 |  0.370 | 375.35 |     0.00 |  0 |
| sklearn[liblinear] | Cluster-SM         | 1.0 | 287.090 | 70.70\% | 0.050 |  0.345 | 375.35 |     0.00 |  3 |
| CD                 | Cluster-SM         | 0.1 |  29.370 | 70.31\% | 0.050 |  0.355 | 375.35 |     0.00 |  1 |
| L-BFGS-B           | Cluster-SM         | 0.1 |  29.370 | 70.31\% | 0.050 |  0.347 | 375.35 |     0.00 |  2 |
|  sklearn[liblinear] | Cluster-SM         | 0.1 |  29.370 | 70.31\% | 0.050 |  0.350 | 375.35 |     0.00 |  0 |
|  CD                 | Simul. 300x1000  | 1.0 |   0.216 |100.00\% | 0.051 |  0.285 | 375.35 |     0.00 |  0 |
|  L-BFGS-B           | Simul. 300x1000  | 1.0 |   0.216 |100.00\% | 0.738 |  5.770 | 377.75 |   944.17 | 21 |
|  sklearn[liblinear] | Simul. 300x1000  | 1.0 |   0.216 |100.00\% | 0.151 |  0.856 | 382.55 |   103.81 |  4 |
|  CD                 | Simul. 300x1000  | 0.1 |   0.216 |100.00\% | 0.050 |  0.177 | 377.75 |     0.00 |  1 |
| L-BFGS-B           | Simul. 300x1000  | 0.1 |   0.216 |100.00\% | 0.425 |  3.293 | 380.15 |   432.22 |  9 |
|  sklearn[liblinear] | Simul. 300x1000  | 0.1 |   0.216 |100.00\% | 0.153 |  0.832 | 382.55 |   173.61 |  5 |
|  CD                 | Simul. 1000x300  | 1.0 |  31.456 |100.00\% | 0.050 |  0.183 | 382.55 |     0.00 |  0 |
|  L-BFGS-B           | Simul. 1000x300  | 1.0 |  24.328 |100.00\% | 2.544 | 19.973 | 382.57 |  3032.98 | 70 |
|  sklearn[liblinear] | Simul. 1000x300  | 1.0 |  36.792 |100.00\% | 0.104 |  0.635 | 382.59 |   123.20 |  3 |
|  CD                 | Simul. 1000x300  | 0.1 |  13.004 | 97.30\% | 0.050 |  0.182 | 382.59 |     0.00 |  3 |
|  L-BFGS-B           | Simul. 1000x300  | 0.1 |  12.973 | 97.30\% | 2.709 | 21.287 | 382.59 |  3536.14 | 56 |
|  sklearn[liblinear] | Simul. 1000x300  | 0.1 |  13.057 | 97.40\% | 0.101 |  0.678 | 382.59 |   134.43 |  1 |

### Table XIV : Benchopt convergence curve descriptions (eight configurations)

| Config | Dataset | C | Key observation |
| :---: | :---: | :---: | :---: |
| 1  |  Simulated[300x1000$]  |  1.0  | L-BFGS-B still descending at *t=10s*; CD/sklearn at plateau  | 
| 2 | Simulated[300x1000$] | 0.1 | lightning fastest early; CD/sklearn plateau at ≈12 |
| 3 | Simulated[1000x300$] | 1.0 | All converge; lightning *<0.25s* |
| 4 | Simulated[1000x300] | 0.1 | All converge to ≈0; lightning fastest trajectory |
| 5 | libsvm[news20.binary]      | 1.0 | sklearn, lightning, L-BFGS-B converge by *t=10s*; CD slow |
| 6 | libsvm[news20.binary]      | 0.1 | lightning does not converge (flat after 0.33s); sklearn fastest |
| 7 | svm\_cluster\_sm            | 1.0 | L-BFGS-B large initial spike; CD slow tail descent |
| 8 | svm\_cluster\_sm            | 0.1 | CD flat plateau; others converge   in *<0.1s* |

