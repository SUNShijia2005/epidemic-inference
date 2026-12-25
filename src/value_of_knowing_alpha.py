"""Exploratory (not in the protocol): how much would beta(t) and R(t) improve if alpha were known?
Uses the converged HMC draws. If alpha were known, the expected squared error of a quantity q is
E[Var(q | alpha, y)]; the inner variance is the residual of q on a cubic in standardised log alpha."""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from reference_summary import load
W, D, N = Path('/tmp/rk4hmc/out'), Path('results_brownian/rk4_vae_20261224'), 256


def one(i):
    z = load(W / f'{i:04d}.bin').astype(float).reshape(-1, 122); lb = np.log(.35) + .25 * z[:, :1] + np.concatenate([np.zeros((len(z), 1)), .05 * np.cumsum(z[:, 1:120], 1)], 1)
    za = (z[:, 120] - z[:, 120].mean()) / z[:, 120].std(); X = np.stack([np.ones(len(za)), za, za ** 2, za ** 3], 1); b = np.exp(lb); r = b / (.2 * np.exp(.2 * z[:, 120:121])); o = []
    for q in (b, r): e = q - X @ np.linalg.lstsq(X, q, rcond=None)[0]; o += [q.var(0).mean(), (e ** 2).mean()]
    return o


if __name__ == '__main__':
    with Pool(2) as p: v = np.array(p.map(one, range(N)))
    ix = np.random.default_rng(1600003).integers(0, N, (5000, N)); f = lambda a, b, i: 1 - np.sqrt(v[i, b].mean(-1) / v[i, a].mean(-1))
    res = {k: {'expected_rmse_now': float(np.sqrt(v[:, a].mean())), 'expected_rmse_alpha_known': float(np.sqrt(v[:, b].mean())), 'reduction': float(f(a, b, np.arange(N))), 'ci95': np.quantile(f(a, b, ix), [.025, .975]).tolist()} for k, a, b in (('beta', 0, 1), ('R', 2, 3))}
    (D / 'value_of_knowing_alpha.json').write_text(json.dumps(res, indent=2)); print(res)
