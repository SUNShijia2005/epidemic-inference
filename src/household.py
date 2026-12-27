"""Household epidemic model: community transmission beta_c(t), household transmission beta_h, recovery alpha, size effect psi.

Latent vector z (123 independent standard normals):
  z[0:120]  log beta_c(t), the same Brownian prior as beta(t) in joint_rk4.py
  z[120]    alpha, the same prior as before
  z[121]    chance of infecting the other member of a two-person household, SAR = odds/(1+odds), median 0.20, 95% range 0.07-0.45; beta_h = alpha*odds
  z[122]    psi ~ N(0.75, 0.4^2): the hazard from one infectious member is beta_h/(n-1)^psi in a household of n
Data: daily reported counts (10% reporting, negative binomial kappa=10, as before) and, optionally, household surveys.
"""
import ctypes, os, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.special import gammaln
ROOT = Path(__file__).resolve().parents[1]; BUILD = ROOT / 'results_household/build'; EXT = 'dylib' if sys.platform == 'darwin' else 'so'
T, P, J = 120, 123, 83; BLOOD, PCR, BOTH = 0, 1, 2
_f, _i = (np.ctypeslib.ndpointer(dtype=t, flags='C_CONTIGUOUS') for t in (np.float64, np.int32)); _libs = {}


def library(name, *flags):
    key = (name, flags)
    if key not in _libs:
        BUILD.mkdir(parents=True, exist_ok=True); out = BUILD / f"{name}{''.join(flags).replace('-D', '_').replace('=', '')}.{EXT}"; src = [ROOT / 'src' / f for f in (f'{name}.cpp', 'household_model.hpp', 'abc_simd.hpp')]
        if not out.exists() or out.stat().st_mtime < max(s.stat().st_mtime for s in src):
            omp = [] if sys.platform == 'darwin' else ['-fopenmp']; subprocess.run(['c++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-Wno-psabi', *omp, *flags, '-shared', '-fPIC', str(src[0]), '-o', str(out)], check=True)
        _libs[key] = ctypes.CDLL(str(out))
    return _libs[key]


def states():
    n, s, i = (np.zeros(J, np.int32) for _ in range(3)); library('household_core').hh_states(n.ctypes, s.ctypes, i.ctypes); return n, s, i


def sizes(): h = np.zeros(6); library('household_core').hh_sizes(h.ctypes); return h


def parameters(z):
    z = np.asarray(z, float); lb = np.log(.35) + .25 * z[..., :1] + .05 * np.concatenate([np.zeros_like(z[..., :1]), np.cumsum(z[..., 1:120], -1)], -1); a = .2 * np.exp(.2 * z[..., 120]); odds = .25 * np.exp(.6 * z[..., 121])
    return {'beta_c': np.exp(lb), 'alpha': a, 'sar': odds / (1 + odds), 'beta_h': a * odds, 'psi': .75 + .4 * z[..., 122]}


def curve(z, days=(), sub=4):
    """Expected daily infections, expected households in each state at the end of the given days, number infectious at the end of each day."""
    z = np.ascontiguousarray(np.atleast_2d(z), float); d = np.asarray(days, np.int32); x, Y, I = np.zeros((len(z), T)), np.zeros((len(z), len(d), J)), np.zeros((len(z), T))
    library('household_core').hh_curve(len(z), z.ctypes, len(d), d.ctypes, x.ctypes, Y.ctypes, I.ctypes, sub); return x, Y, I


def simulate_exact(z, days=(), seed=1, scale=1.):
    z = np.ascontiguousarray(np.atleast_2d(z), float); d = np.asarray(days, np.int32); x, Y, e = np.zeros((len(z), T), np.int32), np.zeros((len(z), len(d), J), np.int32), np.zeros(len(z), np.int32); f = library('household_sim').hh_simulate
    f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]; f(len(z), z.ctypes.data, seed, len(d), d.ctypes.data, scale, x.ctypes.data, Y.ctypes.data, e.ctypes.data); return x, Y, e


def category(kind):
    n, s, i = states(); index = {k: j for j, k in enumerate(zip(n, s, i))}; return np.array([index[(a, b, 0)] if kind == BLOOD else index[(a, 0, c)] if kind == PCR else j for j, (a, b, c) in enumerate(zip(n, s, i))])


def survey(Y, households, kinds, rng):
    """Visit randomly chosen households at each survey day; Y holds the number of households in each state. Returns counts per observable category."""
    out = np.zeros(Y.shape)
    for k, (m, kind) in enumerate(zip(households, kinds)):
        g = category(kind)
        for c in range(len(Y)): np.add.at(out[c, k], g, rng.multivariate_hypergeometric(Y[c, k].astype(np.int64), m) if Y.dtype.kind == 'i' else rng.multinomial(m, Y[c, k] / Y[c, k].sum()))
    return out


def report(x, rng): mu = np.maximum(.1 * np.asarray(x, float), 1e-6); return rng.negative_binomial(10, 10 / (10 + mu)).astype(float)


def loglik(z, y, days=(), kinds=(), counts=None, grad=True, constants=False, flags=()):
    z, y = np.ascontiguousarray(np.atleast_2d(z), float), np.ascontiguousarray(np.atleast_2d(y), float); d, k = np.asarray(days, np.int32), np.asarray(kinds, np.int32); c = np.zeros((len(z), 1, J)) if counts is None or not len(d) else np.ascontiguousarray(counts, float)
    if z.shape != (len(y), P) or y.shape[1] != T or c.shape != (len(z), max(1, len(d)), J): raise ValueError('shapes')
    if not (np.isfinite(z).all() and np.isfinite(y).all() and (y >= 0).all() and (c >= 0).all()): raise ValueError('values')
    lp, g = np.zeros(len(z)), np.zeros_like(z); library('household_core', *flags).hh_loglik(len(z), z.ctypes, y.ctypes, len(d), d.ctypes, k.ctypes, c.ctypes, lp.ctypes, g.ctypes if grad else None)
    if constants: lp = lp + (gammaln(y + 10) - gammaln(y + 1) - gammaln(10) + 10 * np.log(10)).sum(1)
    return (lp, g) if grad else lp
