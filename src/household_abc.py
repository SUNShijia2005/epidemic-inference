"""ABC-MCMC for the household model (household_abc.cpp): learned survey statistics, input files, runs, posterior draws."""
import json, struct, subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn
import household as M, household_vae as V
EXE = M.BUILD / 'household_abc'; H = 64


def build():
    M.BUILD.mkdir(parents=True, exist_ok=True); src = [M.ROOT / 'src' / f for f in ('household_abc.cpp', 'household_model.hpp', 'abc_simd.hpp')]
    if not EXE.exists() or EXE.stat().st_mtime < max(s.stat().st_mtime for s in src): subprocess.run(['c++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-Wno-psabi', str(src[0]), '-o', str(EXE)], check=True)


def statistics(design, y, c): return V.Model(design).statistics(torch.as_tensor(y, dtype=torch.float32), torch.as_tensor(c, dtype=torch.float32)).numpy()


def train_summary(design, seed=1730001, n=200_000, epochs=30):
    """Network that predicts (alpha, SAR, psi) from the survey statistics and the counts around the survey days; its output is the ABC summary of the surveys.
    It needs simulated pairs of parameters and data from the prior, as usual for semi-automatic ABC. Never sees test data."""
    torch.manual_seed(seed); torch.set_num_threads(2); parts = [V.simulate(8192, seed + k, design) for k in range(-(-n // 8192))]; x = np.concatenate([statistics(design, p['y'], p['c']) for p in parts]); t = torch.as_tensor(np.concatenate([p['z'][:, 120:] for p in parts]), dtype=torch.float32); mean, sd = x.mean(0), x.std(0); x = torch.as_tensor((x - mean) / sd, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.shape[1], H), nn.SiLU(), nn.Linear(H, H), nn.SiLU(), nn.Linear(H, 3)); cut = len(x) - 8192; opt = torch.optim.Adam(net.parameters(), lr=2e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (cut // 512))
    for _ in range(epochs):
        for ix in torch.randperm(cut).split(512)[:cut // 512]: opt.zero_grad(); ((net(x[ix]) - t[ix]) ** 2).mean().backward(); opt.step(); sch.step()
    with torch.no_grad(): r2 = 1 - ((net(x[cut:]) - t[cut:]) ** 2).mean(0) / t[cut:].var(0)
    return {'mean': mean, 'sd': sd, 'r2': r2.numpy(), **{f'{a}{k + 1}': getattr(net[2 * k], 'weight' if a == 'W' else 'bias').detach().numpy() for k in range(3) for a in 'Wb'}}


def prepare(path, y, c, design, net=None):
    days, _, m = V.DESIGNS[design]; K = len(days); Path(path).parent.mkdir(parents=True, exist_ok=True); f8 = lambda a: np.ascontiguousarray(a, np.float64).tobytes()
    with open(path, 'wb') as f:
        F = len(net['mean']) if K else 0; f.write(struct.pack('5i', len(y), K, m[0] if K else 0, H if K else 0, F) + np.asarray(days, np.int32).tobytes())
        if K: f.write(f8(V.Model(design).stat.numpy()) + b''.join(f8(net[k]) for k in ('mean', 'sd', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3'))); s = statistics(design, y, c)[:, 5 * K + 20:]
        for a in range(len(y)): f.write(f8(y[a]) + (f8(c[a]) + f8(s[a]) if K else b''))


def run(path, out, n, jobs=2, first=0, **k):
    build(); Path(out).mkdir(parents=True, exist_ok=True); ps = [subprocess.Popen([str(EXE), str(path), str(out), str(first + j), str(jobs), str(n), *(f'{a}={b}' for a, b in k.items())], stdout=subprocess.DEVNULL) for j in range(jobs)]; assert all([p.wait() == 0 for p in ps])


def load(out, a): j = json.loads((Path(out) / f'{a:04d}.json').read_text()); q = np.fromfile(Path(out) / f'{a:04d}.bin', np.float32).reshape(j['chains'], j['keep'], j['columns']).astype(float); return q[..., :M.P], q[..., M.P:], j
