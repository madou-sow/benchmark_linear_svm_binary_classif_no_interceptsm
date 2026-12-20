# Comparative Analysis of Large-Scale Linear SVM Solvers
**Summary **

Based on the paper *"Comparative Analysis of Large Scale SVM Solvers : Convergence, Resource Consumption and Energy Footprint"* by Mamadou Sow and Christophe Cérin (LIPN CNRS 7030, Université Sorbonne Paris Nord).

--- 
## 1. Executive Summary & Context
This study provides an empirical evaluation of numerical solvers for **unbiased linear Support Vector Machines (SVM)** for binary classification:
$$\min_{w \in \mathbb{R}^d} \frac{1}{2} \|w\|^2 + C \sum_{i=1}^n \max(0, 1 - y_i w^T x_i)^2$$

Beyond traditional algorithmic convergence (objective value vs. iterations), the authors measure **system-level resource consumption** including CPU time, peak RAM memory, multi-core parallelism, and **energy footprint in Joules**.
