"""Choose a daily SIR integrator. Nothing here touches the existing model or weights.

Selection rule, fixed before running:
  over 4096 prior draws the WORST case must have (a) L1 relative error of daily incidence < 1%,
  (b) |log-likelihood error| < 0.1 at counts simulated from the reference solution, and
  (c) no negative or non-finite incidence, also on 4096 stress draws with latents scaled by 2.5.
  Among solvers that pass, take the fewest right-hand-side evaluations per day.
Reference: log-state RK4 with 64 steps per day, itself checked against SciPy DOP853.
"""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import nbinom
OUT = Path('results_brownian/sir_solver_20261224')
N, S0, I0, RHO, K, SEED = 1e5, 99980., 20., .1, 10., 1570001


def params(w):
    z = np.log(.35) + .25 * w[:, :1] + np.concatenate([np.zeros((len(w), 1)), .05 * np.cumsum(w[:, 1:120], 1)], 1)
    return np.exp(z), .2 * np.exp(.2 * w[:, 120])


def euler(beta, a, n):                       # existing scheme, including its clamps
    S, I, h, out = np.full(len(a), S0), np.full(len(a), I0), 1 / n, []
    for t in range(120):
        acc = 0.
        for _ in range(n):
            x = np.minimum(np.maximum(beta[:, t] * S * I / N * h, 0), S); S = S - x; I = np.maximum(I + x - a * I * h, 0); acc = acc + x
        out.append(acc)
    return np.stack(out, 1)


def rk4(beta, a, n):                         # RK4 on (S, I)
    S, I, h, out = np.full(len(a), S0), np.full(len(a), I0), 1 / n, []
    for t in range(120):
        b, start = beta[:, t] / N, S
        f = lambda S, I: (-b * S * I, b * S * I - a * I)
        for _ in range(n):
            k1 = f(S, I); k2 = f(S + h / 2 * k1[0], I + h / 2 * k1[1]); k3 = f(S + h / 2 * k2[0], I + h / 2 * k2[1]); k4 = f(S + h * k3[0], I + h * k3[1])
            S = S + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); I = I + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        out.append(start - S)
    return np.stack(out, 1)


def log_state(beta, a, n, order):            # s = log(S/S0), i = log I; incidence = -S expm1(ds)
    s, i, h, out = np.zeros(len(a)), np.full(len(a), np.log(I0)), 1 / n, []
    for t in range(120):
        b, start = beta[:, t] / N, s
        f = lambda s, i: (-b * np.exp(i), b * S0 * np.exp(s) - a)
        for _ in range(n):
            k1 = f(s, i); k2 = f(s + h / 2 * k1[0], i + h / 2 * k1[1])
            if order == 2: s, i = s + h * k2[0], i + h * k2[1]; continue
            k3 = f(s + h / 2 * k2[0], i + h / 2 * k2[1]); k4 = f(s + h * k3[0], i + h * k3[1])
            s = s + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); i = i + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        out.append(-S0 * np.exp(start) * np.expm1(s - start))
    return np.stack(out, 1)


SOLVERS = {**{f'euler_{n}': (n, lambda b, a, n=n: euler(b, a, n)) for n in (2, 4, 8, 16, 64)},
           **{f'rk4_{n}': (4 * n, lambda b, a, n=n: rk4(b, a, n)) for n in (1, 2, 4)},
           **{f'log_midpoint_{n}': (2 * n, lambda b, a, n=n: log_state(b, a, n, 2)) for n in (1, 2, 4)},
           **{f'log_rk4_{n}': (4 * n, lambda b, a, n=n: log_state(b, a, n, 4)) for n in (1, 2)}}


def main():
    rng = np.random.default_rng(SEED); w = rng.normal(size=(4096, 121)); beta, a = params(w)
    ref = log_state(beta, a, 64, 4)
    dev = []
    for j in range(24):
        y, o = np.array([S0, I0]), []
        for t in range(120):
            b = beta[j, t] / N
            r = solve_ivp(lambda _, u: [-b * u[0] * u[1], b * u[0] * u[1] - a[j] * u[1]], (0, 1), y, method='DOP853', rtol=1e-12, atol=1e-9).y[:, -1]
            o.append(y[0] - r[0]); y = r
        dev.append(np.abs(np.array(o) - ref[j]).sum() / ref[j].sum())
    mu = np.maximum(RHO * ref, 1e-6); y = nbinom.rvs(K, K / (K + mu), random_state=rng)
    ll = lambda m: nbinom.logpmf(y, K, K / (K + np.maximum(RHO * m, 1e-6))).sum(1); base = ll(ref)
    ws = rng.normal(size=(4096, 121)) * 2.5; bs, as_ = params(ws)
    rows = {}
    for name, (cost, f) in SOLVERS.items():
        with np.errstate(all='ignore'):
            x, xs = f(beta, a), f(bs, as_); e = np.abs(x - ref).sum(1) / ref.sum(1); d = np.abs(ll(x) - base)
        ok = bool(np.isfinite(x).all() and np.isfinite(xs).all() and x.min() >= 0 and xs.min() >= 0)
        rows[name] = {'rhs_per_day': cost, 'curve_error_mean': float(e.mean()), 'curve_error_max': float(e.max()), 'loglik_error_median': float(np.median(d)),
                      'loglik_error_max': float(d.max()), 'valid_including_stress': ok, 'passes': bool(ok and e.max() < .01 and d.max() < .1)}
        print(f'{name:16s} rhs/day {cost:3d}  curve err mean {e.mean():9.2e} max {e.max():9.2e}  loglik err median {np.median(d):8.2e} max {d.max():8.2e}  valid {ok}  {"PASS" if rows[name]["passes"] else ""}')
    chosen = min((r['rhs_per_day'], r['curve_error_max'], n) for n, r in rows.items() if r['passes'])[2]
    print('reference vs DOP853 max', max(dev)); print('chosen', chosen)
    (OUT / 'comparison.json').write_text(json.dumps({'seed': SEED, 'prior_draws': 4096, 'stress_draws': 4096, 'reference_vs_dop853_max': float(max(dev)), 'solvers': rows, 'chosen': chosen}, indent=2))


if __name__ == '__main__': main()
