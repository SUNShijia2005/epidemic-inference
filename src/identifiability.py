"""What can perfectly observed incidence say about alpha when beta(t) is free?

Claim (continuous time). For any incidence x(t)>0 and ANY alpha>0, put S=S0-int x,
I_a(t)=I0 e^{-at}+int e^{-a(t-s)}x(s)ds, beta_a=N x/(S I_a). Then (beta_a, a) solves the SIR
equations with exactly the same incidence. Counts alone therefore cannot identify alpha.

Discrete model used here (joint_rk4): given alpha and the daily state, incidence is strictly
increasing in that day's beta, so (alpha, x) <-> (alpha, beta) is one-to-one and the posterior
of alpha under NOISE-FREE, fully reported incidence is available exactly on a grid:
  p(a|x) ~ phi(z_a) * prod_t phi(z_t(a)) * prod_t |d log beta_t / d x_t|.
Only the prior on beta(t) (z_t) carries information about alpha."""
import json
from pathlib import Path
import numpy as np
from compare_sir_solvers import log_state
OUT = Path('results_brownian/identifiability_20261224'); N, S0, I0 = 1e5, 99980., 20.


def day(s, i, lb, a):
    """One RK4 day on (log S/S0, log I) and derivatives of the increment with respect to log beta."""
    b = np.exp(lb) / N
    def f(s, i, ds, di): ei, es = np.exp(i), S0 * np.exp(s); return -b * ei, b * es - a, -b * ei * (1 + di), b * es * (1 + ds)
    k1 = f(s, i, 0., 0.); k2 = f(s + .5 * k1[0], i + .5 * k1[1], .5 * k1[2], .5 * k1[3]); k3 = f(s + .5 * k2[0], i + .5 * k2[1], .5 * k2[2], .5 * k2[3]); k4 = f(s + k3[0], i + k3[1], k3[2], k3[3])
    m = lambda j: (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) / 6
    return m(0), m(1), m(2)


def invert(x, a):
    """log beta_t(alpha) reproducing incidence x (cases, T) for each alpha (cases, G); also sum log|dx/dlog beta|."""
    s, i = np.zeros(a.shape), np.full(a.shape, np.log(I0)); lb = np.full(a.shape, np.log(.35)); LB, ld = [], np.zeros(a.shape)
    for t in range(x.shape[1]):
        ds = np.log1p(-x[:, t, None] / (S0 * np.exp(s)))                  # required change of log S
        lb = np.log(np.maximum(-ds, 1e-300)) + np.log(N) - i              # start: I constant over the day
        for _ in range(30):
            d0, d1, dd = day(s, i, lb, a); step = (np.log(-d0) - np.log(-ds)) * d0 / dd; lb = lb - np.clip(step, -1, 1)
            if np.abs(step).max() < 1e-12: break
        d0, d1, dd = day(s, i, lb, a); ld += np.log(np.abs(S0 * np.exp(s + d0) * dd)); LB.append(lb); s, i = s + d0, i + d1
    return np.stack(LB, -1), ld


def noiseless_posterior(x, sigma, za):
    a = .2 * np.exp(.2 * za)[None].repeat(len(x), 0); LB, ld = invert(x, a)
    lp = -.5 * za[None] ** 2 - .5 * ((LB[..., 0] - np.log(.35)) / .25) ** 2 - .5 * (np.diff(LB, axis=-1) ** 2).sum(-1) / sigma ** 2 - ld   # constants dropped
    lp -= lp.max(1, keepdims=True); w = np.exp(lp); w /= w.sum(1, keepdims=True); return w, LB, lp


def draw(n, sigma, seed):
    w = np.random.default_rng(seed).normal(size=(n, 121)); lb = np.log(.35) + .25 * w[:, :1] + np.concatenate([np.zeros((n, 1)), sigma * np.cumsum(w[:, 1:120], 1)], 1)
    return np.exp(lb), .2 * np.exp(.2 * w[:, 120]), log_state(np.exp(lb), .2 * np.exp(.2 * w[:, 120]), 1, 4)


def main():
    res = {}; za = np.linspace(-4, 4, 321)
    beta, a, x = draw(256, .05, 1620001)
    grid = np.array([.1, .15, .2, .3, .4])[None].repeat(256, 0); LB, _ = invert(x, grid)
    err = max(np.abs(log_state(np.exp(LB[:, j]), grid[:, j], 1, 4) - x).max(1).__truediv__(x.max(1)).max() for j in range(5))
    back = np.abs(np.exp(invert(x, a[:, None])[0][:, 0]) - beta).max()
    res['same_incidence_for_any_alpha'] = {'alphas': grid[0].tolist(), 'max_abs_incidence_difference_over_peak': float(err), 'true_beta_recovered_at_true_alpha_max_error': float(back)}; print(res, flush=True)
    res['by_sigma'] = {}
    for sg in (.005, .01, .02, .05, .1, .2):
        b, a, x = draw(256, sg, 1620001); w, _, lp = noiseless_posterior(x, sg, za); m = (w * za).sum(1); v = (w * (za - m[:, None]) ** 2).sum(1); edge = max(w[:, 0].max(), w[:, -1].max())
        A = .2 * np.exp(.2 * za); am = (w * A).sum(1); av = (w * (A - am[:, None]) ** 2).sum(1); c = np.cumsum(w, 1); lo, hi = A[(c < .05).sum(1)], A[np.minimum((c < .95).sum(1), len(A) - 1)]
        res['by_sigma'][sg] = {'posterior_over_prior_sd_rms': float(np.sqrt(v.mean())), 'median': float(np.median(np.sqrt(v))), 'alpha_expected_rmse': float(np.sqrt(av.mean())), 'alpha_rmse': float(np.sqrt(np.square(am - a).mean())), 'r': float(np.corrcoef(am, a)[0, 1]),
            'coverage90': float(((a >= lo) & (a <= hi)).mean()), 'max_edge_mass': float(edge)}
        print(sg, res['by_sigma'][sg], flush=True)
    (OUT / 'results.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__': main()
