"""Checks the likelihood of L-day totals: gradient by finite differences, value against the exact convolution."""
import ctypes, subprocess, sys
from pathlib import Path
import numpy as np
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'tests')); sys.path.insert(0, str(ROOT / 'src'))
from check_abc_simulator import curves, simulate
D = np.ctypeslib.ndpointer(np.float64, flags='C')


def lib(L): out = f'/tmp/totals{L}.so'; subprocess.run(['g++', '-O3', '-march=native', '-fopenmp-simd', f'-DLDAYS={L}', '-shared', '-fPIC', str(ROOT / 'src/joint_core_rk4_totals.cpp'), '-o', out], check=True); l = ctypes.CDLL(out); l.joint_likelihood_batch.argtypes = [ctypes.c_int, D, D, D, D]; return l
def call(l, w, y): w, y = np.ascontiguousarray(w, float), np.ascontiguousarray(y, float); p, g = np.empty(len(w)), np.empty((len(w), 121)); l.joint_likelihood_batch(len(w), w, y, p, g); return p, g
def totals(y, L): o = np.zeros_like(y, float); o[..., ::L] = np.add.reduceat(y, np.arange(0, 120, L), -1); return o


def exact(mu, tot):                                                     # log P(sum of independent NB = tot)
    n = int(tot + 1); p = np.ones(1)
    for m in mu: q = stats.nbinom.pmf(np.arange(n), 10, 10 / (10 + m)); p = np.convolve(p, q)[:n]
    return np.log(p[int(tot)])


if __name__ == '__main__':
    rng = np.random.default_rng(4); z = rng.standard_normal((40, 121)); y = simulate(z, 9)
    for L in (10, 5):
        l = lib(L); t = totals(y, L); p, g = call(l, z, t); e = 1e-5; worst = 0
        for q in range(6): E = np.eye(121) * e; fd = (call(l, z[q] + E, np.tile(t[q], (121, 1)))[0] - call(l, z[q] - E, np.tile(t[q], (121, 1)))[0]) / (2 * e); worst = max(worst, np.abs(fd - g[q]).max() / np.abs(g[q]).max())
        print(f'{L}-day totals: gradient, worst relative error {worst:.1e}'); assert worst < 1e-6
        # value: compare log-likelihood DIFFERENCES between nearby parameters (constants cancel) with the exact convolution
        d = []
        for q in range(40):
            if t[q].max() > 4000: continue
            z2 = np.stack([z[q], z[q] + .03 * rng.standard_normal(121)]); m = curves(z2); a = call(l, z2, np.tile(t[q], (2, 1)))[0]; ex = [sum(exact(m[k][b:b + L], t[q][b]) for b in range(0, 120, L)) for k in (0, 1)]; d.append([(a[1] - a[0]), ex[1] - ex[0]])
        d = np.array(d); print(f'  {len(d)} outbreaks: exact log-likelihood changes sd {d[:, 1].std():.2f}; error of the matched NB: rms {np.sqrt(np.mean((d[:, 0] - d[:, 1]) ** 2)):.4f}, max {np.abs(d[:, 0] - d[:, 1]).max():.4f}'); assert np.abs(d[:, 0] - d[:, 1]).max() < .1 * d[:, 1].std() + .05
    print('PASS')
