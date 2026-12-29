# SIR solver: how it was chosen

2026-12-24. The criteria were written at the top of `src/compare_sir_solvers.py` before the run. The reference solution is log-state RK4 with 64 steps per day; it differs from SciPy DOP853 by at most 4e-12.

| Method | Evaluations of the right-hand side per day | Error of the case curve, mean | Largest | Log-likelihood error, median | Largest | Passed |
|---|---:|---:|---:|---:|---:|---|
| Euler 2 steps (original method) | 2 | 12.2% | 45.3% | 5.1 | 48.8 | no |
| Euler 16 steps | 16 | 1.5% | 5.8% | 0.23 | 2.8 | no |
| Euler 64 steps | 64 | 0.4% | 1.4% | 0.05 | 0.63 | no |
| Ordinary RK4, 1 step | 4 | 0.007% | 0.20% | 0.0003 | 0.05 | no, invalid values under extreme parameters |
| log-state midpoint, 2 steps | 4 | 0.08% | 0.72% | 0.010 | 0.28 | no |
| **log-state RK4, 1 step** | 4 | **0.0006%** | **0.035%** | 0.00002 | 0.007 | **yes, chosen** |

For the other methods, see `comparison.json`. Each row uses 4,096 prior paths; another 4,096 extreme parameter sets, enlarged 2.5 times, check for negative and invalid values.

## Why log-state

Let s = log(S/S0) and i = log(I). Then ds/dt = −βI/N and di/dt = βS/N − α. Early in an epidemic I grows almost exponentially and i is almost a straight line, so one step is already accurate. S and I are always positive. The daily new infections are written as −S·expm1(Δs), which is always positive and has no rounding error from subtracting large numbers.

## Checks (`tests/check_joint_rk4.py`)

- Against daily SciPy integration, the worst curve error is 5.4e-6.
- The log-likelihood differs from `scipy.stats.nbinom` by at most 8e-12.
- Gradients: within 6e-7 of finite differences and within 3e-10 of automatic differentiation (including extreme parameters).
- One likelihood with gradient takes about 21 microseconds, against about 13 before.
