"""Household epidemic model with two age groups: children (0-17) and adults. Community transmission beta_c(t), household transmission, recovery,
relative susceptibility of children, assortativity of community contacts. Equations: age_model.hpp.

Latent vector z (125 independent standard normals)
  z[0:123]  as in household.py: log beta_c(t) (120), alpha, SAR, psi, with the same priors
  z[123]    q, susceptibility of children to community infection relative to adults: log q ~ N(0, 0.4^2), 95% range 0.46-2.2
  z[124]    eps, share of community contacts kept for one's own age group, on top of proportionate mixing: logit eps ~ N(0.2, 0.6^2),
            median 0.55 (the value in UK participants of POLYMOD, age_survey.py), 95% range 0.27-0.80
Data: daily reported counts (10% reporting, negative binomial kappa = 10 for the total, as before); optionally the age of every reported case
(binomial split of the total); optionally household surveys that record the ages of the members."""
import ctypes, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.special import gammaln
import household as M
ROOT, BUILD, EXT = M.ROOT, M.BUILD, M.EXT; T, C, P = 120, 5, 125; BLOOD, PCR, BOTH = 0, 1, 2; NAMES = ('alpha', 'sar', 'psi', 'q', 'eps'); _libs = {}


def library(name, *flags):
    key = (name, flags)
    if key not in _libs:
        BUILD.mkdir(parents=True, exist_ok=True); out = BUILD / f"{name}{''.join(flags).replace('-D', '_').replace('=', '')}.{EXT}"; src = [ROOT / 'src' / f for f in (f'{name}.cpp', 'age_model.hpp', 'age_full.hpp', 'abc_simd.hpp')]
        if not out.exists() or out.stat().st_mtime < max(s.stat().st_mtime for s in src):
            omp = [] if sys.platform == 'darwin' else ['-fopenmp']; subprocess.run(['c++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-Wno-psabi', *omp, *flags, '-shared', '-fPIC', str(src[0]), '-o', str(out)], check=True)
        _libs[key] = ctypes.CDLL(str(out))
    return _libs[key]


def states():
    """type, susceptible children, susceptible adults, infectious members of every state."""
    l = library('age_core'); J = l.ag_size(); o = np.zeros((4, J), np.int32); l.ag_states(*(o[k].ctypes for k in range(4))); return o


def types(): c, a, h = np.zeros(12, np.int32), np.zeros(12, np.int32), np.zeros(12); library('age_core').ag_types(c.ctypes, a.ctypes, h.ctypes); return c, a, h


def parameters(z): z = np.asarray(z, float); return M.parameters(z[..., :123]) | {'q': np.exp(.4 * z[..., 123]), 'eps': 1 / (1 + np.exp(-(.2 + .6 * z[..., 124])))}


def curve(z, days=(), sub=4, flags=()):
    """Expected daily infections in children and adults, expected households in each state at the end of the given days, infectious children and adults at the end of each day."""
    z = np.ascontiguousarray(np.atleast_2d(z), float); d = np.asarray(days, np.int32); l = library('age_core', *flags); J = l.ag_size(); x, Y, I = np.zeros((len(z), 2, T)), np.zeros((len(z), len(d), J)), np.zeros((len(z), 2, T)); l.ag_curve(len(z), z.ctypes, len(d), d.ctypes, x.ctypes, Y.ctypes, I.ctypes, sub); return x, Y, I


def shorten():
    """Matrix from the complete states (age_full.hpp) to the states used here: infectious members are counted without their age."""
    l = library('age_full_core'); F = l.af_size(); o = np.zeros((5, F), np.int32); l.af_states(*(o[k].ctypes for k in range(5))); index = {k: j for j, k in enumerate(zip(*states()))}; return np.array([index[(t, a, c, b + d)] for t, a, b, c, d in o.T])


def collapse(Y): g = shorten(); o = np.zeros((*Y.shape[:-1], library('age_core').ag_size()), Y.dtype); np.add.at(np.moveaxis(o, -1, 0), g, np.moveaxis(Y, -1, 0)); return o


def curve_full(z, days=(), sub=4):
    """The same expected epidemic from the complete model (check)."""
    z = np.ascontiguousarray(np.atleast_2d(z), float); d = np.asarray(days, np.int32); l = library('age_full_core'); x, Y = np.zeros((len(z), 2, T)), np.zeros((len(z), len(d), l.af_size())); l.af_curve(len(z), z.ctypes, len(d), d.ctypes, x.ctypes, Y.ctypes, sub); return x, collapse(Y)


def simulate_exact(z, days=(), seed=1, scale=1.):
    """Person-by-person stochastic epidemic in a population of 100,000 (times scale)."""
    z = np.ascontiguousarray(np.atleast_2d(z), float); d = np.asarray(days, np.int32); l = library('age_full_core'); x, Y, e = np.zeros((len(z), 2, T), np.int32), np.zeros((len(z), len(d), l.af_size()), np.int32), np.zeros(len(z), np.int32); f = l.af_simulate
    f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]; f(len(z), z.ctypes.data, seed, len(d), d.ctypes.data, scale, x.ctypes.data, Y.ctypes.data, e.ctypes.data); return x, collapse(Y), e


def category(kind):
    t, a, b, i = states(); index = {k: j for j, k in enumerate(zip(t, a, b, i))}; return np.array([index[(k, a_, b_, 0)] if kind == BLOOD else index[(k, 0, 0, i_)] if kind == PCR else j for j, (k, a_, b_, i_) in enumerate(zip(t, a, b, i))])


def survey(Y, households, kinds, rng):
    """Visit randomly chosen households at each survey day. Returns the number of visited households per observable category."""
    out = np.zeros(Y.shape)
    for k, (m, kind) in enumerate(zip(households, kinds)):
        g = category(kind)
        for c in range(len(Y)): np.add.at(out[c, k], g, rng.multivariate_hypergeometric(Y[c, k].astype(np.int64), m) if Y.dtype.kind == 'i' else rng.multinomial(m, np.maximum(Y[c, k], 0) / np.maximum(Y[c, k], 0).sum()))
    return out


def report(x, rng):
    """x: infections by age. Reports of all ages (same observation model as before), then the number of them that are children."""
    x = np.asarray(x, float); s = x.sum(1); mu = np.maximum(.1 * s, 1e-6); y = rng.negative_binomial(10, 10 / (10 + mu)); share = np.where(s > 0, x[:, 0] / np.maximum(s, 1e-300), 0.); return np.concatenate([y, rng.binomial(y, np.clip(share, 0, 1))], 1).astype(float)


def loglik(z, y, ages=True, days=(), kinds=(), counts=None, grad=True, constants=False, flags=()):
    l = library('age_core', *flags); J = l.ag_size(); z, y = np.ascontiguousarray(np.atleast_2d(z), float), np.ascontiguousarray(np.atleast_2d(y), float); d, k = np.asarray(days, np.int32), np.asarray(kinds, np.int32); c = np.zeros((len(z), 1, J)) if counts is None or not len(d) else np.ascontiguousarray(counts, float)
    if z.shape != (len(y), P) or y.shape[1] != 2 * T or c.shape != (len(z), max(1, len(d)), J): raise ValueError('shapes')
    if not (np.isfinite(z).all() and np.isfinite(y).all() and (y >= 0).all() and (c >= 0).all()): raise ValueError('values')
    lp, g = np.zeros(len(z)), np.zeros_like(z); l.ag_loglik(len(z), z.ctypes, y.ctypes, int(ages), len(d), d.ctypes, k.ctypes, c.ctypes, lp.ctypes, g.ctypes if grad else None)
    if constants: t, k_ = y[:, :T], y[:, T:]; lp = lp + (gammaln(t + 10) - gammaln(t + 1) - gammaln(10) + 10 * np.log(10)).sum(1) + (ages and (gammaln(t + 1) - gammaln(k_ + 1) - gammaln(t - k_ + 1)).sum(1))
    return (lp, g) if grad else lp
