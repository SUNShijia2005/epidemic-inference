"""Posterior uncertainty of alpha from NOISY counts (10% reporting, NB dispersion 10) as the
assumed daily volatility of log beta changes. Same model, data simulated at the same sigma.
HMC preconditioner: Laplace approximation at the MAP (Gauss-Newton); counts only, no VAE, no truth."""
import argparse, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from compare_sir_solvers import log_state
from identifiability import draw, noiseless_posterior
from brownian_mcmc import diagnostics
OUT = Path('results_brownian/identifiability_20261224'); WORK = Path('/tmp/sigma'); RERUN = Path('/tmp/sigma_rerun'); SIG = ['.01', '.02', '.05', '.1', '.2']; NC = 64; ZA = np.linspace(-4, 4, 641)


def logmean(w, sg):
    lb = np.log(.35) + .25 * w[:, :1] + np.concatenate([np.zeros((len(w), 1)), sg * np.cumsum(w[:, 1:120], 1)], 1)
    return np.log(np.maximum(.1 * log_state(np.exp(lb), .2 * np.exp(.2 * w[:, 120]), 1, 4), 1e-6))


def laplace(y, sg):
    obj = lambda w, m: (y * m - (y + 10) * np.log(np.exp(m) + 10)).sum(-1) - .5 * (w ** 2).sum(-1)
    w = np.zeros(121); E = np.eye(121) * 1e-5; val = obj(w, logmean(w[None], sg)[0])
    for _ in range(60):  # a wild trial step may overflow; it is rejected in the line search
        m = logmean(np.vstack([w + E, w - E, w]), sg); J = ((m[:121] - m[121:242]) / 2e-5).T; mu = np.exp(m[-1])
        g = J.T @ (y - (y + 10) * mu / (mu + 10)) - w; H = np.eye(121) + J.T @ (J * (10 * mu / (mu + 10))[:, None]); d = np.linalg.solve(H, g); t = 2. ** -np.arange(12)
        c = w + t[:, None] * d; v = obj(c, logmean(c, sg)); v = np.where(np.isfinite(v), v, -np.inf); k = v.argmax()
        if v[k] - val < 1e-9: break
        w, val = c[k], v[k]
    return w, np.linalg.inv(np.linalg.cholesky(H)).T                       # A A^T = H^-1


def prepare():
    p = {'written_before_running': True, 'sigmas': SIG, 'cases': NC, 'latent_seed': 1620001, 'noise_seed': 1620002, 'chains': 4, 'warmup': 1000, 'draws': 1500, 'step_scale': .5, 'chain_seed': 1620101,
         'gate': 'Rhat<1.01, bulk/tail ESS>=400, no divergences', 'if_not_converged': 'rerun failed cases with step scale 0.125 and 6000 draws', 'quantity': 'root-mean-square posterior SD of the standardised log alpha, relative to its prior SD of 1; compared with the exact noise-free value on the same 64 outbreaks'}
    (OUT / 'protocol_noisy.json').write_text(json.dumps(p, indent=2))
    for s in SIG:
        _, _, x = draw(256, float(s), 1620001); x = x[:NC]; mu = np.maximum(.1 * x, 1e-6); r = np.random.default_rng(1620002); y = r.poisson(r.gamma(10., mu / 10.)).astype(float)
        (WORK / f's{s}').mkdir(parents=True, exist_ok=True); np.savez(WORK / f's{s}.npz', x=x, y=y)
        with open(WORK / f's{s}.bin', 'wb') as f:
            np.int32(NC).tofile(f)
            for i in range(NC): w, A = laplace(y[i], float(s)); y[i].tofile(f); w.tofile(f); np.ascontiguousarray(A).tofile(f)
        print('prepared', s, flush=True)


def _one(k):
    s, i, folder = k; z = np.fromfile(folder / f'{i:04d}.bin', dtype=np.float32).reshape(4, -1, 122).astype(np.float64); info = json.loads((folder / f'{i:04d}.json').read_text())
    lb = np.log(.35) + .25 * z[..., :1] + np.concatenate([np.zeros_like(z[..., :1]), float(s) * np.cumsum(z[..., 1:120], -1)], -1); la = np.log(.2) + .2 * z[..., 120:121]
    r, b, t = diagnostics(np.concatenate([z[..., :121], lb, lb - la, z[..., 121:]], -1)); za = z[..., 120].ravel(); a = np.exp(la).ravel()
    return {'case': i, 'max_rhat': float(r.max()), 'min_ess': float(min(b.min(), t.min())), 'divergences': info['divergences'], 'passed': bool(r.max() < 1.01 and min(b.min(), t.min()) >= 400 and info['divergences'] == 0),
            'z_var': float(za.var()), 'a_mean': float(a.mean()), 'a_var': float(a.var()), 'lo': float(np.quantile(a, .05)), 'hi': float(np.quantile(a, .95))}


def evaluate():
    """Cases that failed the gate in the first run (results_noisy_first_run.json) come from the longer rerun."""
    first = OUT / 'results_noisy_first_run.json'; again = {s: set(v['failed_cases']) for s, v in json.loads(first.read_text()).items()} if first.exists() else {s: set() for s in SIG}; res = {}
    for s in SIG:
        with Pool(2) as pool: rows = pool.map(_one, [(s, i, (RERUN if i in again[s] else WORK) / f's{s}') for i in range(NC)])
        _, a, x = draw(256, float(s), 1620001); a, x = a[:NC], x[:NC]; w, _, _ = noiseless_posterior(x, float(s), ZA); m = (w * ZA).sum(1); v0 = (w * (ZA - m[:, None]) ** 2).sum(1); ok = np.array([r['passed'] for r in rows])
        g = lambda k: np.array([r[k] for r in rows]); v = g('z_var'); ix = np.random.default_rng(1620003).integers(0, NC, (5000, NC)); q = lambda u: np.quantile(np.sqrt(u[ix].mean(1)), [.025, .975]).tolist()
        res[s] = {'rerun_cases': len(again[s]), 'failed_cases': [r['case'] for r in rows if not r['passed']], 'max_rhat': max(r['max_rhat'] for r in rows), 'min_ess': min(r['min_ess'] for r in rows), 'divergences_in_failed': [r['divergences'] for r in rows if not r['passed']],
                  'noisy_posterior_over_prior_sd': float(np.sqrt(v.mean())), 'noisy_ci95': q(v), 'without_failed_cases': float(np.sqrt(v[ok].mean())), 'exact_noise_free_same_cases': float(np.sqrt(v0.mean())), 'noise_free_ci95': q(v0),
                  'noisy_coverage90': float(((a >= g('lo')) & (a <= g('hi'))).mean()), 'noisy_r': float(np.corrcoef(g('a_mean'), a)[0, 1])}
        print(s, res[s], flush=True)
    (OUT / 'results_noisy.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'evaluate']); {'prepare': prepare, 'evaluate': evaluate}[p.parse_args().stage]()
