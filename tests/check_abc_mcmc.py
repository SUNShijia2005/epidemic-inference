"""Is the ABC-MCMC sampler correct? Checks against answers obtained in other ways:
1 linear-Gaussian toy, factorised kernel: closed-form ABC posterior      2 same toy, uniform ball: brute-force rejection
3 real model, unlimited tolerance: must return the prior                 4 real model, wide tolerance: rejection with joint_rk4.py
5 real model, factorised kernel: importance sampling from the prior with joint_rk4.py"""
import json, os, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'tests'))
CC = ['g++' if os.uname().sysname == 'Linux' else 'clang++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-Wno-psabi']


def build(name, *flags): out = f'/tmp/{name}'; subprocess.run([*CC, *flags, str(ROOT / 'src/abc_mcmc.cpp'), '-o', out], check=True); return out
def write(path, y): y = np.asarray(y, float); open(path, 'wb').write(struct.pack('i', len(y)) + y.tobytes())


def run(exe, y, **kw):
    d = tempfile.mkdtemp(); write(d + '/in.bin', y); subprocess.run([exe, d + '/in.bin', d, '0', '1', str(len(y)), *[f'{k}={v}' for k, v in kw.items()]], check=True); out = []
    for i in range(len(y)): j = json.load(open(f'{d}/{i:04d}.json')); out.append((np.fromfile(f'{d}/{i:04d}.bin', np.float32).reshape(j['chains'], j['keep'], j['columns']).astype(float), j))
    return out


def ess(x):                                                                # x: chains x draws
    from brownian_mcmc import diagnostics
    r, b, t = diagnostics(x[..., None]); return float(b[0]), float(r[0])


def compare(name, x, mean, sd):
    n, r = ess(x); zm = (x.mean() - mean) / (sd / np.sqrt(n)); zs = (x.std() / sd - 1) * np.sqrt(2 * n); print(f'  {name:28s} mean {x.mean():+.4f} (expected {mean:+.4f}, z={zm:+.1f})  sd {x.std():.4f} ({sd:.4f}, z={zs:+.1f})  ESS {n:.0f} Rhat {r:.3f}'); assert abs(zm) < 4 and abs(zs) < 4.5, name


if __name__ == '__main__':
    toy, abc = build('abc_toy', '-DTOY'), build('abc_mcmc')
    A = np.zeros((2, 121)); A[0, :60] = A[1, 60:120] = 1.5; A[:, 120] = 30; noise = 60.; obs = np.zeros((1, 120)); obs[0, :2] = 25., -10.
    for M in (1, 6):
        h = 8.; C = np.linalg.inv(np.eye(121) + A.T @ A / (noise + h * h)); m = C @ A.T @ obs[0, :2] / (noise + h * h)
        for prop in (1, 2):
            x, j = run(toy, obs, L=60, kernel=1, M=M, h=h, proposal=prop, burn=50000, iters=400000, seed=5)[0]; print(f'toy, factorised kernel, M={M}, proposal {prop}: acceptance {j["acceptance"]:.3f}')
            compare('z_alpha', x[..., 120], m[120], C[120, 120] ** .5); u = np.zeros(121); u[:60] = 60 ** -.5; compare('mean of first 60 z', x[..., :121] @ u, u @ m, (u @ C @ u) ** .5); u = np.zeros(121); u[0], u[1] = .5 ** .5, -.5 ** .5; compare('direction without data', x[..., :121] @ u, 0., 1.)
    rng = np.random.default_rng(3); n = 6_000_000; a = rng.standard_normal(n); u = rng.standard_normal((n, 2)); s = 1.5 * 60 ** .5 * u + 30 * a[:, None] + 60 ** .5 * rng.standard_normal((n, 2)); ok = np.square(s - obs[0, :2]).sum(1) <= (3. ** 2 * 4); print(f'toy, uniform ball: {ok.sum()} rejection draws')
    for prop in (0, 1, 2):
        x, j = run(toy, obs, L=60, kernel=0, h=3., proposal=prop, burn=50000, iters=1200000, seed=6)[0]; print(f'  proposal {prop}: acceptance {j["acceptance"]:.4f}, inside {j["inside"]}'); compare('z_alpha', x[..., 120], a[ok].mean(), a[ok].std()); w = np.zeros(121); w[:60] = 60 ** -.5; compare('mean of first 60 z', x[..., :121] @ w, u[ok, 0].mean(), u[ok, 0].std())
    import torch, joint_rk4 as R; from abc_design import vst, bins
    y = R.simulate(3, 1639501)['y'].numpy().astype(float)
    for prop in (0, 1, 2):
        x, j = run(abc, y[:1], L=10, h=1e6, proposal=prop, burn=20000, iters=200000, seed=7)[0]; z = x[..., :121]; e = np.array([ess(z[..., k])[0] for k in range(121)]); t = z.mean((0, 1)) * np.sqrt(e); q = (z.std((0, 1)) - 1) * np.sqrt(2 * e); print(f'real model, no tolerance, proposal {prop}: z-scores of 121 means sd {t.std():.2f} max {np.abs(t).max():.1f}; of sds sd {q.std():.2f} max {np.abs(q).max():.1f}; min ESS {e.min():.0f}')
        assert np.abs(t).max() < 4.8 and np.abs(q).max() < 5.5
    keep = []; near = [[] for _ in y]; HG = 2.5; so = [vst(*bins(v, 10)) for v in y]; tol = 7.; g = torch.Generator().manual_seed(99)          # rejection with the original PyTorch simulator
    cum = lambda q: .25 * q[..., 0] + .05 * q[..., 1:61].sum(-1)
    for _ in range(60):
        z = torch.randn(100_000, 121, generator=g, dtype=torch.float64); mu = R.observation_mean(z); s = vst(*bins(torch.poisson(torch._standard_gamma(torch.full_like(mu, 10.), generator=g) * mu / 10, generator=g).numpy(), 10)); keep.append([z.numpy()[np.square(s - o).sum(1) <= tol ** 2] for o in so])
        for k, o in enumerate(so): d2 = np.square(s - o).sum(1); c = d2 < 40 * HG ** 2; q = z.numpy()[c]; near[k].append(np.stack([d2[c], q[:, 120], q[:, 0], cum(q)], 1))
    for i in range(3):
        r = np.concatenate([k[i] for k in keep]); x, j = run(abc, y[i:i + 1], L=10, h=tol / 14 ** .5, proposal=2, burn=60000, iters=400000, seed=8)[0]; print(f'real model, outbreak {i}, tolerance {tol}: {len(r)} rejection draws from 6 million; ABC-MCMC acceptance {j["acceptance"]:.4f}')
        for name, f in (('z_alpha', lambda q: q[..., 120]), ('z_0 (initial beta)', lambda q: q[..., 0]), ('log beta on day 60', cum)):
            a, b = f(x), f(r); n, rh = ess(a); se = np.sqrt(a.var() / n + b.var() / len(b)); sse = np.sqrt(.5 / n + .5 / len(b)); z1, z2 = (a.mean() - b.mean()) / se, np.log(a.std() / b.std()) / sse; print(f'  {name:20s} MCMC {a.mean():+.3f} sd {a.std():.3f} | rejection {b.mean():+.3f} sd {b.std():.3f} | z {z1:+.1f}, {z2:+.1f}  ESS {n:.0f} Rhat {rh:.3f}'); assert abs(z1) < 4 and abs(z2) < 4
    for i in range(3):                                                    # weights exp(-d^2/2h^2) turn the same prior simulations into the Gaussian-kernel ABC posterior
        r = np.concatenate(near[i]); w = np.exp(-.5 * r[:, 0] / HG ** 2); w /= w.sum(); nw = 1 / (w ** 2).sum()
        for M in (1, 4):
            x, j = run(abc, y[i:i + 1], L=10, kernel=1, M=M, h=HG, proposal=2, burn=40000, iters=200000, seed=9)[0]; print(f'real model, outbreak {i}, factorised kernel h={HG}, M={M}: acceptance {j["acceptance"]:.3f}, {nw:.0f} effective importance draws')
            for name, f, c in (('z_alpha', lambda q: q[..., 120], 1), ('z_0 (initial beta)', lambda q: q[..., 0], 2), ('log beta on day 60', cum, 3)):
                a = f(x); n, rh = ess(a); m = w @ r[:, c]; sd = np.sqrt(w @ (r[:, c] - m) ** 2); z1 = (a.mean() - m) / np.sqrt(a.var() / n + sd ** 2 / nw); z2 = np.log(a.std() / sd) / np.sqrt(.5 / n + .5 / nw); print(f'  {name:20s} MCMC {a.mean():+.3f} sd {a.std():.3f} | importance {m:+.3f} sd {sd:.3f} | z {z1:+.1f}, {z2:+.1f}  ESS {n:.0f} Rhat {rh:.3f}'); assert abs(z1) < 4 and abs(z2) < 4
    print('PASS')
