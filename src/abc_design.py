"""Which summary statistic? Linear-Gaussian design analysis on newly simulated outbreaks (seed 1639001).
Noise is put on a unit scale with the negative-binomial variance-stabilising transform. For a summary A T(y) with
unit noise and an ABC kernel of variance h^2, the posterior covariance of z is (I + J'A'AJ/(1+h^2))^-1.
Only the simulator is used; no test outbreak and no posterior from HMC or the VAE enters."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, 'tests')
from check_abc_simulator import curves, simulate
OUT = Path('results_brownian/abc_mcmc_20261225'); SEED, NC = 1639001, 200


def vst(s, n=1):
    """Unit-variance scale for a sum of n NB(kappa=10) counts (Anscombe 1948, dispersion 10 n)."""
    k = 10. * n; return 2 * np.sqrt(k - .5) * np.arcsinh(np.sqrt((s + .375) / (k - .75)))


def bins(y, L):
    e = np.arange(0, 120, L); return np.add.reduceat(y, e, axis=-1), np.diff(np.r_[e, 120])


def jac(z, f, eps=1e-4):
    E = np.eye(121) * eps; m = f(curves(np.vstack([z + E, z - E]))); return ((m[:121] - m[121:]) / (2 * eps)).T


def quantities(z):
    """Derivatives of log alpha and of the daily log beta and log R path with respect to z, plus the values."""
    B = np.zeros((120, 121)); B[:, 0] = .25; B[:, 1:120] = .05 * np.tril(np.ones((120, 119)), -1); a = np.zeros(121); a[120] = .2
    return a, B, B - a


if __name__ == '__main__':
    rng = np.random.default_rng(SEED); Z = rng.standard_normal((NC, 121)); a, B, Rm = quantities(None); beta = np.exp(np.log(.35) + Z @ B.T); alpha = .2 * np.exp(.2 * Z[:, 120])
    res = {}; sv = []
    def record(name, k, J, h2, q):
        C = np.linalg.inv(np.eye(121) + J.T @ J / (1 + h2)); vb = np.einsum('ij,jk,ik->i', B, C, B); vr = np.einsum('ij,jk,ik->i', Rm, C, Rm)
        res.setdefault((name, h2), []).append([k, C[120, 120], np.mean(beta[q] ** 2 * vb), np.mean((beta[q] / alpha[q]) ** 2 * vr)])
    # a fixed projection basis: principal components of the prior predictive signal on the unit-noise scale
    S = vst(curves(rng.standard_normal((20000, 121)))); mu0 = S.mean(0); _, sd, V = np.linalg.svd(S - mu0, full_matrices=False); sd /= np.sqrt(len(S))
    for q in range(NC):
        J = jac(Z[q], vst); sv.append(np.linalg.svd(J, compute_uv=False)); record('daily counts (all 120)', 120, J, 0., q); U = np.linalg.svd(J, full_matrices=False)[0]
        for h2 in (0., .25, 1.):
            for L in (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20):
                n = bins(np.zeros(120), L)[1]; record(f'{L}-day totals', len(n), jac(Z[q], lambda m: vst(bins(m, L)[0], n)), h2, q)
            for k in (6, 8, 10, 12, 15, 20): record(f'{k} principal components', k, V[:k] @ J, h2, q); record(f'best {k} linear (oracle)', k, U[:, :k].T @ J, h2, q)
            record('daily counts (all 120)', 120, J, h2, q) if h2 else None
    base = np.mean(res[('daily counts (all 120)', 0.)], 0); sv = np.array(sv); out = {'informed_directions': {'median': float(np.median((sv > 1).sum(1))), 'q10_q90': np.quantile((sv > 1).sum(1), [.1, .9]).tolist()}, 'prior_signal_sd_first_15_pcs': sd[:15].tolist(), 'table': []}
    print('directions with signal > noise per outbreak: median %d, 10-90%% %s' % (out['informed_directions']['median'], out['informed_directions']['q10_q90']))
    print(f"{'summary':28s} {'dim':>4s} {'h^2':>5s} | alpha SD/prior  beta RMSE ratio  R RMSE ratio")
    for (name, h2), v in res.items():
        m = np.mean(v, 0); r = {'summary': name, 'dim': int(m[0]), 'h2': h2, 'alpha_sd_over_prior': float(np.sqrt(m[1])), 'beta_rmse_ratio': float(np.sqrt(m[2] / base[2])), 'R_rmse_ratio': float(np.sqrt(m[3] / base[3]))}; out['table'].append(r)
        print(f"{name:28s} {r['dim']:4d} {h2:5.2f} | {r['alpha_sd_over_prior']:.3f}  {r['beta_rmse_ratio']:.3f}  {r['R_rmse_ratio']:.3f}")
    (OUT / 'design_analysis.json').write_text(json.dumps(out, indent=2))
