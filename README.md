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
