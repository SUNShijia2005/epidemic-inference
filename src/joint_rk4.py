"""Accurate-integrator version of the counts-only generative model.

Priors, reporting, dispersion, population and initial infections are those of
brownian_joint_vae.py. Only the SIR integrator changes: one RK4 step per day on
(log S, log I) instead of two Euler steps. See results_brownian/sir_solver_20261224.
Build: python src/joint_rk4.py
"""
import ctypes, math, subprocess, sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import gammaln
ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / 'results_brownian/joint_core_rk4' / ('core.dylib' if sys.platform == 'darwin' else 'core.so')
N_POP, S0, I0, RHO, NB_K = 1e5, 99980., 20., .1, 10.
_lib = None


def build():
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['c++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-shared', '-fPIC', str(ROOT / 'src/joint_core_rk4.cpp'), '-o', str(LIBRARY)], check=True)


def path_and_alpha(w):
    z = math.log(.35) + .25 * w[..., :1] + torch.cat([torch.zeros_like(w[..., :1]), .05 * w[..., 1:120].cumsum(-1)], -1)
    return z.exp(), (math.log(.2) + .2 * w[..., 120]).exp()


def incidence(beta, alpha):
    """Daily new infections, (B, T). Differentiable; positive by construction."""
    s = torch.zeros_like(alpha); i = torch.full_like(alpha, math.log(I0)); out = []
    for t in range(beta.shape[1]):
        b = beta[:, t] / N_POP
        f = lambda s, i: (-b * i.exp(), b * S0 * s.exp() - alpha)
        k1 = f(s, i); k2 = f(s + .5 * k1[0], i + .5 * k1[1]); k3 = f(s + .5 * k2[0], i + .5 * k2[1]); k4 = f(s + k3[0], i + k3[1])
        ds = (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
        out.append(-S0 * s.exp() * torch.expm1(ds)); s = s + ds; i = i + (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
    return torch.stack(out, 1)


def observation_mean(w):
    return (RHO * incidence(*path_and_alpha(w))).clamp_min(1e-6)


@torch.no_grad()
def simulate(n, seed):
    """Same latent and noise streams as brownian_joint_vae.simulate(n, seed)."""
    g = torch.Generator().manual_seed(seed); w = torch.randn(n, 121, generator=g)
    beta, alpha = path_and_alpha(w); mean = observation_mean(w.double()).float()
    with torch.random.fork_rng():
        torch.manual_seed(seed + 999)
        y = torch.distributions.NegativeBinomial(total_count=NB_K, logits=mean.log() - math.log(NB_K)).sample()
    return {'y': y, 'beta': beta, 'alpha': alpha, 'mean': mean}


def compiled(w, y):
    global _lib
    w = np.ascontiguousarray(w, dtype=np.float64); y = np.ascontiguousarray(y, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 121 or y.shape != (len(w), 120) or len(w) == 0: raise ValueError('Expected (N,121) latents and (N,120) counts')
    if not np.isfinite(w).all() or not np.isfinite(y).all() or (y < 0).any(): raise ValueError('Latents and counts must be finite, counts nonnegative')
    if _lib is None:
        if not LIBRARY.exists(): build()
        _lib = ctypes.CDLL(str(LIBRARY)); p = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        _lib.joint_likelihood_batch.argtypes = [ctypes.c_int, p, p, p, p]; _lib.joint_likelihood_batch.restype = None
    lp = np.empty(len(w)); g = np.empty_like(w); _lib.joint_likelihood_batch(len(w), w, y, lp, g)
    return lp + (gammaln(y + 10) - gammaln(y + 1) - gammaln(10) + 10 * np.log(10)).sum(1), g


class Likelihood(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, y):
        lp, g = compiled(w.detach().numpy(), y.detach().numpy()); ctx.save_for_backward(torch.as_tensor(g, dtype=w.dtype))
        return torch.as_tensor(lp, dtype=w.dtype)
    @staticmethod
    def backward(ctx, grad):
        return grad[:, None] * ctx.saved_tensors[0], None


if __name__ == '__main__': build(); print(LIBRARY)
