"""Run HMC for the household model and summarise it. Everything here is computed from the data; the true parameters are never used."""
import json, struct, subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import household as M
from household_information import information
from brownian_mcmc import diagnostics
EXE = M.BUILD / 'household_hmc'


def shells():
    """Nodes for the constants, in units of their approximate posterior SD: the centre and four spheres."""
    o = [np.zeros((1, 3))]
    for r, m in ((1.1, 8), (2.2, 20), (3.3, 32), (4.5, 40)): k = np.arange(m) + .5; ct = 1 - 2 * k / m; ph = np.pi * (1 + 5 ** .5) * k + r; o.append(r * np.stack([np.sqrt(1 - ct ** 2) * np.cos(ph), np.sqrt(1 - ct ** 2) * np.sin(ph), ct], 1))
    return o


def build():
    M.BUILD.mkdir(parents=True, exist_ok=True); src = M.ROOT / 'src/household_hmc.cpp'
    if not EXE.exists() or EXE.stat().st_mtime < max(src.stat().st_mtime, (M.ROOT / 'src/household_model.hpp').stat().st_mtime): subprocess.run(['c++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-Wno-psabi', str(src), '-o', str(EXE)], check=True)


def climb(f, x, it=60, mem=8, tol=.02):
    """Maximise many independent functions at once (L-BFGS, one per row). f(x) -> values, gradients. Coordinates should be roughly whitened."""
    n = len(x); v, g = f(x); S, D, R = [], [], []; live = np.ones(n, bool)
    for _ in range(it):
        q = g.copy(); al = []
        for s, d, r in zip(S[::-1], D[::-1], R[::-1]): a = r * (s * q).sum(1); q -= a[:, None] * d; al.append(a)
        if S: q *= np.where(R[-1] > 0, (S[-1] * D[-1]).sum(1) / np.maximum((D[-1] ** 2).sum(1), 1e-300), 1.)[:, None]
        for s, d, r, a in zip(S, D, R, al[::-1]): q += (a - r * (d * q).sum(1))[:, None] * s
        bad = (q * g).sum(1) <= 0; q[bad] = g[bad]; q *= np.minimum(1, 8 / np.maximum(np.linalg.norm(q, axis=1), 1e-300))[:, None]; q[~live] = 0; a = np.ones(n); todo = live.copy(); xn, vn, gn = x.copy(), v.copy(), g.copy()
        for _ in range(12):
            if not todo.any(): break
            t = x + a[:, None] * q; w, h = f(t); ok = todo & np.isfinite(w) & np.isfinite(h).all(1) & (w >= v + 1e-4 * a * (q * g).sum(1) - 1e-9); xn[ok], vn[ok], gn[ok] = t[ok], w[ok], h[ok]; todo &= ~ok; a[todo] /= 3
        live &= ~todo; s, d = xn - x, g - gn; sd = (s * d).sum(1); r = np.where(sd > 1e-10, 1 / np.maximum(sd, 1e-10), 0.); S.append(s * (r > 0)[:, None]); D.append(d * (r > 0)[:, None]); R.append(r); S, D, R = S[-mem:], D[-mem:], R[-mem:]; x, v, g = xn, vn, gn; live &= np.linalg.norm(g, axis=1) > tol
        if not live.any(): break
    return x, v, np.linalg.norm(g, axis=1)


def mode(y, days, kinds, c):
    f = lambda z: (lambda lp, g: (.5 * z @ z - lp[0], z - g[0]) if np.isfinite(lp[0]) else (1e12, np.zeros(M.P)))(*M.loglik(z[None], y[None], days, kinds, None if c is None else c[None])); best = None
    for a in (0., -1.5, 1.5):
        z0 = np.zeros(M.P); z0[0] = a; r = minimize(f, z0, jac=True, method='L-BFGS-B', options={'maxiter': 400, 'maxfun': 500}); best = r if best is None or r.fun < best.fun else best
    return best.x


def coordinates(y, days, kinds, c):
    """Centre and scale of the constants, most probable path for each node, spline through them, conditional scale of the path. Also an approximate log posterior at the nodes."""
    z = mode(y, days, kinds, c); F = information(z, days, kinds); F = np.eye(M.P) + F[0] + sum((c[k].sum() * v for k, v in enumerate(F[1:])), np.zeros((M.P, M.P))); S = np.linalg.cholesky(np.linalg.inv(F)[120:, 120:]); A = np.linalg.cholesky(np.linalg.inv(F[:120, :120])); m = z[120:]; U, X, V = [], [], []

    def f(x, th):
        w = np.concatenate([x @ A.T, th], 1); lp, g = M.loglik(w, np.tile(y, (len(w), 1)), days, kinds, None if not len(days) else np.tile(c, (len(w), 1, 1))); return lp - .5 * (w ** 2).sum(1), (g[:, :120] - w[:, :120]) @ A
    slope = -np.linalg.solve(F[:120, :120], F[:120, 120:]) @ S; Ai = np.linalg.inv(A)                                        # linear response of the path to the constants at the mode
    for u in shells():
        th = m + u @ S.T
        if not U: x0 = (Ai @ z[:120])[None]
        else: old, q = np.concatenate(U), np.concatenate(X); j = np.argmin(((u[:, None] - old) ** 2).sum(-1), 1); x0 = q[j] + (u - old[j]) @ (Ai @ slope).T * .5
        x, v, _ = climb(lambda x: f(x, th), x0); U.append(u); X.append(x); V.append(v)
    U, X, V = np.concatenate(U), np.concatenate(X), np.concatenate(V); Q = len(U); P1 = np.concatenate([np.ones((Q, 1)), U], 1); G = np.linalg.norm(U[:, None] - U, axis=-1) ** 3; w = np.linalg.solve(np.block([[G, P1], [P1.T, np.zeros((4, 4))]]), np.concatenate([X @ A.T, np.zeros((4, 120))])); return m, S, U, w[:Q], w[Q:], A, V


def prepare(path, y, days, kinds, c):
    K = len(days); Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(struct.pack('iii', len(y), K, sum(map(len, shells()))) + np.asarray(days, np.int32).tobytes() + np.asarray(kinds, np.int32).tobytes())
        for a in range(len(y)): f.write(np.concatenate([y[a], *([c[a].ravel()] if K else []), *(q.ravel() for q in coordinates(y[a], days, kinds, c[a] if K else None)[:6])]).astype(np.float64).tobytes())


def run(path, out, n, warm=400, draws=1000, seed=1, jobs=2, goal=.85):
    build(); Path(out).mkdir(parents=True, exist_ok=True); ps = [subprocess.Popen([str(EXE), str(path), str(out), str(j), str(jobs), str(n), str(warm), str(draws), str(seed), str(goal)], stdout=subprocess.DEVNULL) for j in range(jobs)]; assert all([p.wait() == 0 for p in ps])


def load(out, a): j = json.loads((Path(out) / f'{a:04d}.json').read_text()); return np.fromfile(Path(out) / f'{a:04d}.bin', np.float32).reshape(j['chains'], j['draws'], M.P).astype(float), j


def summary(z):
    """z: chains x draws x 123. Posterior mean, SD and 90% limits of the parameters, on their natural scale and as log or logit."""
    q = M.parameters(z); x = {'log_alpha': np.log(q['alpha']), 'logit_sar': np.log(q['sar'] / (1 - q['sar'])), 'psi': q['psi'], 'alpha': q['alpha'], 'sar': q['sar'], 'log_beta': np.log(q['beta_c']), 'beta_c': q['beta_c'], 'R_c': q['beta_c'] / q['alpha'][..., None]}; o = {}
    for k, v in x.items(): v = v.reshape(-1, *v.shape[2:]); lo, hi = np.quantile(v, [.05, .95], axis=0); o |= {k + '_mean': v.mean(0), k + '_sd': v.std(0), k + '_lo': lo, k + '_hi': hi}
    return o


def check(z): lb = np.log(M.parameters(z)['beta_c']); r, b, t = diagnostics(np.concatenate([z, lb], -1)); return {'max_rhat': float(r.max()), 'min_bulk_ess': float(b.min()), 'min_tail_ess': float(t.min())}
