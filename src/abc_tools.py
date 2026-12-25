"""Shared helpers for the ABC-MCMC study: running the sampler, reading draws, posterior summaries, diagnostics."""
import json, os, struct, subprocess
from pathlib import Path
import numpy as np
from brownian_mcmc import diagnostics
ROOT = Path(__file__).resolve().parents[1]; EXE = '/tmp/abc_mcmc'
CC = ['g++' if os.uname().sysname == 'Linux' else 'clang++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-Wno-psabi', '-Wno-misleading-indentation']


def build(): subprocess.run([*CC, str(ROOT / 'src/abc_mcmc.cpp'), '-o', EXE], check=True); return EXE
def write_input(path, y): y = np.asarray(y, float); Path(path).write_bytes(struct.pack('i', len(y)) + y.tobytes())
def command(inp, out, first, stride, last, **kw): return [EXE, str(inp), str(out), str(first), str(stride), str(last), *[f'{k}={v}' for k, v in kw.items()]]


def load(folder, i):
    """Draws as chains x kept draws x (121 latent coordinates, distance or log kernel, summary differences)."""
    j = json.loads((Path(folder) / f'{i:04d}.json').read_text()); return np.fromfile(Path(folder) / f'{i:04d}.bin', np.float32).reshape(j['chains'], j['keep'], j['columns']).astype(float), j


def paths(z):
    lb = np.log(.35) + .25 * z[..., :1] + np.concatenate([np.zeros_like(z[..., :1]), .05 * np.cumsum(z[..., 1:120], -1)], -1); return lb, np.log(.2) + .2 * z[..., 120:121]


def check(z, extra=None):
    lb, la = paths(z); x = np.concatenate([z[..., :121], lb, lb - la] + ([extra] if extra is not None else []), -1); r, b, t = diagnostics(x)
    q = np.quantile(x, [.05, .95], axis=(0, 1)); t = np.where((x <= q[0]).all((0, 1)) | (x <= q[1]).all((0, 1)), 0., t)   # a chain stuck on an extreme value makes the tail indicator constant; count that as no information
    return {'max_rhat': float(r.max()), 'min_bulk_ess': float(b.min()), 'min_tail_ess': float(t.min()), 'alpha_rhat': float(r[120]), 'alpha_ess': float(b[120]), 'beta_ess_median': float(np.median(b[121:241])), 'beta_ess_min': float(b[121:241].min())}


def summary(la, lb, w=None):
    """Posterior means, variances and central 90% limits of alpha, daily beta and daily R = beta/alpha from joint draws."""
    la, lb = la.reshape(-1, 1), lb.reshape(-1, 120); o = {}
    for k, x in (('alpha', np.exp(la)), ('beta', np.exp(lb)), ('R', np.exp(lb - la))): q = np.quantile(x, [.05, .95], axis=0); o |= {f'{k}_mean': x.mean(0), f'{k}_var': x.var(0), f'{k}_lo90': q[0], f'{k}_hi90': q[1]}
    return {k: v.astype(np.float32) for k, v in o.items()}


def adjust(la, lb, d, s, eps):
    """Beaumont et al. (2002): weighted linear regression of each parameter on S(y_sim)-S(y_obs), Epanechnikov weights."""
    q = np.concatenate([la.reshape(-1, 1), lb.reshape(-1, 120)], 1); s = s.reshape(-1, s.shape[-1]); w = np.maximum(1 - (d.ravel() / (1.0001 * eps)) ** 2, 0); X = np.concatenate([np.ones((len(s), 1)), s], 1); G = X.T * w
    b = np.linalg.solve(G @ X + 1e-9 * np.eye(X.shape[1]) * w.sum(), G @ q); a = q - s @ b[1:]; return a[:, :1], a[:, 1:], w


GRID = np.arange(1, 40) / 40; FINE = np.arange(1, 200) / 200


def describe(la, lb, w=None):
    """Everything the comparison needs from joint draws (optionally weighted): moments, quantile grids, 90% limits, dependence."""
    la, lb = la.reshape(-1, 1), lb.reshape(-1, 120); n = len(la); w = np.full(n, 1 / n) if w is None else w / w.sum(); x = np.concatenate([np.exp(la), np.exp(lb), np.exp(lb - la)], 1)
    m = w @ x; v = w @ (x - m) ** 2; o = np.argsort(x, 0); sx = np.take_along_axis(x, o, 0); cw = np.cumsum(w[o], 0) - .5 * w[o]
    q = lambda p, cols: np.stack([np.interp(p, cw[:, c], sx[:, c]) for c in cols], 1); allc = range(241); g = q(np.r_[.05, .95, GRID], allc); lm = w @ la; bm = w @ lb; c = (w * (la - lm)[:, 0]) @ (lb - bm); r = c / np.sqrt((w @ (la - lm) ** 2) * (w @ (lb - bm) ** 2))
    out = {'alpha_fine': q(FINE, [0])[:, 0], 'log_alpha_mean': lm[0], 'log_alpha_var': (w @ (la - lm) ** 2)[0], 'corr_alpha_beta': r}
    for k, s in (('alpha', slice(0, 1)), ('beta', slice(1, 121)), ('R', slice(121, 241))): sq = (lambda a: a[..., 0]) if k == 'alpha' else (lambda a: a); out |= {f'{k}_mean': sq(m[s]), f'{k}_var': sq(v[s]), f'{k}_lo90': sq(g[0, s]), f'{k}_hi90': sq(g[1, s]), f'{k}_grid': sq(g[2:, s])}
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


def abc_case(folder, i, adjusted=False):
    """One ABC outbreak: posterior description and sampling record. adjusted=True also returns the regression-adjusted posterior."""
    x, j = load(folder, i); z, d, s = x[..., :121], x[..., 121], x[..., 122:]; lb, la = paths(z); c = check(z); j |= c; j['passed'] = bool(c['max_rhat'] < 1.01 and min(c['min_bulk_ess'], c['min_tail_ess']) >= 400); out = [describe(la, lb), j]
    if adjusted: a, b, w = adjust(la, lb, d, s, j['tolerance']); out.append(describe(a, b, w))
    return out


def hmc_case(folder, i):
    x = np.fromfile(Path(folder) / f'{i:04d}.bin', np.float32).reshape(4, -1, 122).astype(float); z = x[..., :121]; lb, la = paths(z); c = check(z, x[..., 121:]); c |= json.loads((Path(folder) / f'{i:04d}.json').read_text()); c['passed'] = bool(c['max_rhat'] < 1.01 and min(c['min_bulk_ess'], c['min_tail_ess']) >= 400 and c['divergences'] == 0); return describe(la, lb), c


def stack(rows): return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def distance(a, b):
    """Difference of posterior a from reference b, per outbreak: mean shift in reference SDs, SD ratio, 1-Wasserstein / SD."""
    o = {}
    for k in ('alpha', 'beta', 'R'):
        sd = np.sqrt(b[k + '_var']); f = lambda v: v if k == 'alpha' else v.mean(-1); qa, qb = (a['alpha_fine'], b['alpha_fine']) if k == 'alpha' else (a[k + '_grid'], b[k + '_grid']); w1 = np.abs(qa - qb).mean(1)
        o |= {f'{k}_shift2': f(((a[k + '_mean'] - b[k + '_mean']) / sd) ** 2), f'{k}_sd_ratio': f(np.sqrt(a[k + '_var'] / b[k + '_var'])), f'{k}_w1': f(w1 / sd)}
    return o
