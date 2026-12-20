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
```
benchmark_linear_svm_binary_classif_no_interceptsm/
|-- objective.py # SVM objective function
|-- resource_monitor.py # RAM/CPU/energy/network monitor
|-- benchmark_runner.py # Standalone runner (no benchopt)
|-- test_config.py # pytest configuration hooks
|-- datasets/
| |-- cluster1data5120w512.csv # Raw CO2/T(C) data
| |-- cluster1data5120w512.py # Dataset (raw)
| |-- cluster1data5120w512sm.py # Dataset (StandardScaler)
| |-- cluster1data5120w512SS.py # Dataset (SS-normalised)
| |-- simulated.py # Synthetic correlated data
| ‘-- libsvm.py # news20.binary (libsvmdata)
‘-- solvers/
|-- cd.py # Dual CD (Numba JIT)
|-- l_bfgs_b.py # L-BFGS-B via scipy
|-- sklearn.py # LinearSVC (liblinear) wrapper
‘-- lightning.py # lightning LinearSVC wrapper
```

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

### Table XI : Practical solver recommendations by scenario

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

### Table XIII :  Complete benchmark results---Run 1 (2026-05-05, 11:47:07).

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

