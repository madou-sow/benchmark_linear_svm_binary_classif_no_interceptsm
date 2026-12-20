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
