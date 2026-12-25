"""The ABC simulator must be the same generative model as src/joint_rk4.py."""
import ctypes, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import joint_rk4 as R, torch
LIB = Path('/tmp/abc_lib.so'); subprocess.run(['g++' if os.uname().sysname == 'Linux' else 'clang++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-Wno-psabi', '-shared', '-fPIC', str(ROOT / 'src/abc_lib.cpp'), '-o', str(LIB)], check=True)
L = ctypes.CDLL(str(LIB)); D = np.ctypeslib.ndpointer(np.float64, flags='C'); U = ctypes.c_uint64; I = ctypes.c_int
L.abc_curves.argtypes = [I, D, D]; L.abc_simulate.argtypes = [I, D, U, D]; L.abc_nb.argtypes = [I, ctypes.c_double, U, D]; L.abc_normals.argtypes = [I, U, D]; L.abc_math.argtypes = [I, D, D, D, D]


def curves(z): z = np.ascontiguousarray(z, float); m = np.empty((len(z), 120)); L.abc_curves(len(z), z, m); return m
def simulate(z, seed): z = np.ascontiguousarray(z, float); y = np.empty((len(z), 120)); L.abc_simulate(len(z), z, seed, y); return y


if __name__ == '__main__':
    x = np.concatenate([np.random.default_rng(0).uniform(-30, 9, 100000), np.logspace(-300, 0, 5000) * -1, np.logspace(-300, 0, 5000)]); e, m, g = np.empty_like(x), np.empty_like(x), np.empty_like(x); L.abc_math(len(x), x, e, m, g)
    print('exp   max relative error %.1e' % np.abs(e / np.exp(x) - 1).max()); print('expm1 max relative error %.1e' % np.abs(m / np.expm1(x) - 1).max()); print('log   max absolute error %.1e' % np.abs(g - np.log(e)).max())
    z = np.random.default_rng(1).standard_normal((4096, 121)); z[:64] *= 2
    a, b = curves(z), R.observation_mean(torch.as_tensor(z)).numpy(); print('mean curve, max relative difference to joint_rk4.py: %.1e' % np.abs(a / b - 1).max()); assert np.abs(a / b - 1).max() < 1e-9
    n = 2_000_000; w = np.empty(n); L.abc_normals(n, 7, w); print('normals: KS p = %.3f, mean %.4f, sd %.4f, kurtosis %.4f' % (stats.kstest(w, 'norm').pvalue, w.mean(), w.std(), stats.kurtosis(w)))
    print('lane independence, max |corr| between lanes: %.4f' % np.abs(np.corrcoef(w.reshape(-1, 8).T) - np.eye(8)).max())
    for mu in (1e-6, .05, 1., 7.3, 60., 900., 5000.):                       # chi-square against the exact pmf
        y = np.empty(n); L.abc_nb(n, mu, 11, y); d = stats.nbinom(10, 10 / (10 + mu)); hi = max(3, int(d.ppf(1 - 1e-9)) + 2); k = np.arange(hi + 1); p = d.pmf(k); c = np.bincount(y.astype(int), minlength=hi + 1)[:hi + 1].astype(float)
        edges = np.unique(np.searchsorted(np.cumsum(p), np.linspace(0, 1, 60)[1:-1])); P = np.add.reduceat(p, np.r_[0, edges + 1]); C = np.add.reduceat(c, np.r_[0, edges + 1]); P[-1] += 1 - P.sum(); keep = P * n > 5
        chi = ((C[keep] - n * P[keep]) ** 2 / (n * P[keep])).sum(); pv = stats.chi2.sf(chi, max(1, keep.sum() - 1)); print(f'NB mu={mu:<8g} mean {y.mean():.5g}, var {y.var():.5g} (exact {mu + mu * mu / 10:.5g}), chi-square p = {pv:.3f}, cells {keep.sum()}'); assert pv > 1e-4 or keep.sum() < 2
    t = time.time(); curves(np.repeat(z, 16, 0)); t1 = time.time(); simulate(np.repeat(z, 16, 0), 3); t2 = time.time(); print('per outbreak: curve %.2f us, curve + counts %.2f us' % ((t1 - t) / 65536 * 1e6, (t2 - t1) / 65536 * 1e6)); print('PASS')
