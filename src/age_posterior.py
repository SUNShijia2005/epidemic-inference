"""Run HMC for the two-age household model and summarise it. Everything here is computed from the data; the true parameters are never used.
As household_posterior.py, but q (susceptibility of children) is handled together with the path of beta_c(t): the ages of the cases tie it closely to the other constants."""
import json, struct, subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import age as A
from age_information import information
from brownian_mcmc import diagnostics
from household_posterior import climb
T, P = A.T, A.P; IU, IV = np.array([120, 121, 122, 124]), np.array([*range(120), 123]); E = 4       # four constants span the nodes; the path and q follow them
EXE = A.BUILD / 'age_hmc'; FAST = ('-DSUB=2',)                          # two RK4 steps a day (more on fast days): log-likelihood error below 0.001


def shells():
    """Nodes for alpha, SAR, psi and eps, in units of their approximate posterior SD: the centre and four spheres with evenly spread points (fixed directions)."""
    g = np.random.default_rng(12345); o = [np.zeros((1, E)), 1.1 * np.concatenate([np.eye(E), -np.eye(E)])]
    for r, m in ((2.2, 32), (3.3, 48), (4.5, 60)):
        x = g.normal(size=(m, E)); x /= np.linalg.norm(x, axis=1, keepdims=True)
        for _ in range(300): d = x[:, None] - x; f = (d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9) ** 4).sum(1); x += .3 / m * f; x /= np.linalg.norm(x, axis=1, keepdims=True)      # the points repel each other on the sphere
        o.append(r * x)
    return o


def build():
    A.BUILD.mkdir(parents=True, exist_ok=True); src = A.ROOT / 'src/age_hmc.cpp'
    if not EXE.exists() or EXE.stat().st_mtime < max(src.stat().st_mtime, (A.ROOT / 'src/age_model.hpp').stat().st_mtime): subprocess.run(['c++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-Wno-psabi', *FAST, str(src), '-o', str(EXE)], check=True)


def mode(y, ages, days, kinds, c):
    f = lambda z: (lambda lp, g: (.5 * z @ z - lp[0], z - g[0]) if np.isfinite(lp[0]) else (1e12, np.zeros(P)))(*A.loglik(z[None], y[None], ages, days, kinds, None if c is None else c[None], flags=FAST)); best = None
    for a in (0., -1.5, 1.5): z0 = np.zeros(P); z0[0] = a; r = minimize(f, z0, jac=True, method='L-BFGS-B', options={'maxiter': 400, 'maxfun': 500}); best = r if best is None or r.fun < best.fun else best
    return best.x


def coordinates(y, ages, days, kinds, c):
    """Centre and scale of the four constants, most probable path and q for each node, spline through them, their conditional scale."""
    z = mode(y, ages, days, kinds, c); I = information(z, days, kinds); F = np.eye(P) + I[0] + (I[1] if ages else 0) + sum((c[k].sum() * v for k, v in enumerate(I[2:])), np.zeros((P, P))); S = np.linalg.cholesky(np.linalg.inv(F)[np.ix_(IU, IU)]); H = F[np.ix_(IV, IV)]; B = np.linalg.cholesky(np.linalg.inv(H)); m = z[IU]; U, X = [], []

    def f(x, th):
        w = np.zeros((len(x), P)); w[:, IV] = x @ B.T; w[:, IU] = th; lp, g = A.loglik(w, np.tile(y, (len(w), 1)), ages, days, kinds, None if not len(days) else np.tile(c, (len(w), 1, 1)), flags=FAST); return lp - .5 * (w ** 2).sum(1), (g - w)[:, IV] @ B
    Bi = np.linalg.inv(B); slope = Bi @ (-np.linalg.solve(H, F[np.ix_(IV, IU)]) @ S)               # linear response of the path and q to the constants at the mode
    for u in shells():
        th = m + u @ S.T
        if not U: x0 = (Bi @ z[IV])[None]
        else: old, q = np.concatenate(U), np.concatenate(X); j = np.argmin(((u[:, None] - old) ** 2).sum(-1), 1); x0 = q[j] + (u - old[j]) @ slope.T * .5
        x, _, _ = climb(lambda x: f(x, th), x0); U.append(u); X.append(x)
    U, X = np.concatenate(U), np.concatenate(X); Q = len(U); P1 = np.concatenate([np.ones((Q, 1)), U], 1); D = np.linalg.norm(U[:, None] - U, axis=-1) ** 3; w = np.linalg.solve(np.block([[D, P1], [P1.T, np.zeros((E + 1, E + 1))]]), np.concatenate([X @ B.T, np.zeros((E + 1, len(IV)))])); return m, S, U, w[:Q], w[Q:], B


def prepare(path, y, ages, days, kinds, c):
    K = len(days); Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(struct.pack('iiii', len(y), K, sum(map(len, shells())), int(ages)) + np.asarray(days, np.int32).tobytes() + np.asarray(kinds, np.int32).tobytes())
        for a in range(len(y)): f.write(np.concatenate([y[a], *([c[a].ravel()] if K else []), *(q.ravel() for q in coordinates(y[a], ages, days, kinds, c[a] if K else None))]).astype(np.float64).tobytes())


def run(path, out, n, warm=300, draws=600, seed=1, jobs=2, goal=.85):
    build(); Path(out).mkdir(parents=True, exist_ok=True); ps = [subprocess.Popen([str(EXE), str(path), str(out), str(j), str(jobs), str(n), str(warm), str(draws), str(seed), str(goal)], stdout=subprocess.DEVNULL) for j in range(jobs)]; assert all([p.wait() == 0 for p in ps])


def load(out, a): j = json.loads((Path(out) / f'{a:04d}.json').read_text()); return np.fromfile(Path(out) / f'{a:04d}.bin', np.float32).reshape(j['chains'], j['draws'], P).astype(float), j


def natural(z):
    """Parameters on the scale used for all comparisons."""
    q = A.parameters(z); lg = lambda p: np.log(p / (1 - p)); return {'log_alpha': np.log(q['alpha']), 'logit_sar': lg(q['sar']), 'psi': q['psi'], 'log_q': np.log(q['q']), 'logit_eps': lg(q['eps']), 'log_beta': np.log(q['beta_c'])}


def summary(z):
    """z: chains x draws x 125. Posterior mean, SD and 90% limits."""
    q = A.parameters(z); o = {}
    for k, v in (natural(z) | {'alpha': q['alpha'], 'sar': q['sar'], 'q': q['q'], 'eps': q['eps'], 'beta_c': q['beta_c']}).items(): v = v.reshape(-1, *v.shape[2:]); lo, hi = np.quantile(v, [.05, .95], axis=0); o |= {k + '_mean': v.mean(0), k + '_sd': v.std(0), k + '_lo': lo, k + '_hi': hi}
    return o


def check(z): r, b, t = diagnostics(np.concatenate([z, natural(z)['log_beta']], -1)); return {'max_rhat': float(r.max()), 'min_bulk_ess': float(b.min()), 'min_tail_ess': float(t.min())}
