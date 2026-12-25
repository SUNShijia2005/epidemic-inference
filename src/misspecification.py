"""Outbreaks that break one assumption of the counts-only model at a time.

The VAE always assumes: N=100000, I0=20, reporting 0.10, NB dispersion 10, no delay,
deterministic SIR, smooth log-Brownian beta(t). Every scenario reuses the same prior latents,
so differences from 'baseline' are paired. Simulator is NumPy, independent of joint_rk4.py."""
import numpy as np
from scipy.stats import gamma
from compare_sir_solvers import params

SCENARIOS = ['baseline', 'reporting_5pct', 'reporting_20pct', 'delay_mean_3d', 'delay_mean_7d', 'dispersion_3', 'dispersion_30', 'I0_5', 'I0_100',
             'population_50k', 'population_200k', 'weekend_dip', 'SEIR_latent_2d', 'stochastic_SIR', 'beta_drop', 'beta_jump']


def deterministic(beta, a, N=1e5, I0=20., latent=None, sub=8):
    """RK4 on log S and I (and E). Returns daily infections; for SEIR, daily onsets of infectiousness."""
    n = len(a); S0 = N - I0; h = 1 / sub; out = []
    u = np.stack([np.zeros(n), np.zeros(n), np.full(n, I0), np.zeros(n)], 1)          # s=log S/S0, E, I, cumulative
    for t in range(beta.shape[1]):
        b = beta[:, t] / N; c0 = u[:, 3]
        def f(u):
            inf = b * S0 * np.exp(u[:, 0]) * u[:, 2]
            on = inf if latent is None else u[:, 1] / latent
            return np.stack([-b * u[:, 2], (0 * inf if latent is None else inf - on), on - a * u[:, 2], on], 1)
        for _ in range(sub):
            k1 = f(u); k2 = f(u + h / 2 * k1); k3 = f(u + h / 2 * k2); k4 = f(u + h * k3); u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(u[:, 3] - c0)
    return np.stack(out, 1)


def stochastic(beta, a, rng, N=100000, I0=20, sub=10):
    """Chain-binomial SIR with integer individuals, 10 steps per day."""
    S, I, h, out = np.full(len(a), N - I0), np.full(len(a), I0), 1 / sub, []
    for t in range(beta.shape[1]):
        acc = 0
        for _ in range(sub):
            x = rng.binomial(S, -np.expm1(-beta[:, t] * I / N * h)); r = rng.binomial(I, -np.expm1(-a * h)); S = S - x; I = I + x - r; acc = acc + x
        out.append(acc)
    return np.stack(out, 1).astype(float)


def delay_pmf(mean, shape=2., length=60):
    c = gamma.cdf(np.arange(length + 1), shape, scale=mean / shape); p = np.diff(c); return p / p.sum()


def simulate(name, n, seed):
    rng = np.random.default_rng(seed); w = rng.normal(size=(n, 121)); beta, a = params(w)
    extra = np.random.default_rng(seed + 1); day = extra.integers(30, 71, n); drop = extra.uniform(.4, .7, n); noise = np.random.default_rng(seed + 2)
    rho, kappa, kw = .1, 10., {}
    if name.startswith('reporting'): rho = {'reporting_5pct': .05, 'reporting_20pct': .2}[name]
    if name.startswith('dispersion'): kappa = float(name.split('_')[1])
    if name.startswith('I0'): kw['I0'] = float(name.split('_')[1])
    if name.startswith('population'): kw['N'] = {'population_50k': 5e4, 'population_200k': 2e5}[name]
    if name == 'SEIR_latent_2d': kw['latent'] = 2.
    if name in ('beta_drop', 'beta_jump'):
        after = np.arange(120)[None] >= day[:, None]; beta = np.where(after, beta * (drop if name == 'beta_drop' else 1 / drop)[:, None], beta)
    inc = stochastic(beta, a, np.random.default_rng(seed + 3)) if name == 'stochastic_SIR' else deterministic(beta, a, **kw)
    if name.startswith('delay'):
        p = delay_pmf({'delay_mean_3d': 3., 'delay_mean_7d': 7.}[name]); inc = np.stack([np.convolve(x, p)[:120] for x in inc])
    if name == 'weekend_dip':
        k = np.where(np.arange(120) % 7 >= 5, .6, 1.); inc = inc * k / k[:7].mean()
    mu = np.maximum(rho * inc, 1e-6)
    return {'y': noise.poisson(noise.gamma(kappa, mu / kappa)).astype(float), 'alpha': a, 'beta': beta, 'day': day}
