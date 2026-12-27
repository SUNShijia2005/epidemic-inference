"""The new VAE for the original model (no households): alpha and beta(t) from daily counts. Same network and same two stages as household_vae.py / household_vae2.py;
only the epidemic model (counts_match.cpp) and the number of constants (one, alpha) differ. Prior, data model and ELBO are those of joint_rk4.py; no labels, no HMC."""
import ctypes, math, subprocess, sys
import numpy as np
import torch
import household_vae as V, household_vae2 as W, joint_rk4 as R
from scipy.special import gammaln
T = 120; LIB = R.ROOT / 'results_brownian/joint_core_rk4' / ('match.dylib' if sys.platform == 'darwin' else 'match.so'); _l = None


def lib():
    global _l
    if _l is None:
        src = [R.ROOT / 'src/counts_match.cpp', R.ROOT / 'src/abc_simd.hpp']
        if not LIB.exists() or LIB.stat().st_mtime < max(s.stat().st_mtime for s in src): LIB.parent.mkdir(parents=True, exist_ok=True); subprocess.run(['c++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-Wno-psabi', *([] if sys.platform == 'darwin' else ['-fopenmp']), '-shared', '-fPIC', str(src[0]), '-o', str(LIB)], check=True)
        _l = ctypes.CDLL(str(LIB))
    return _l


class Reference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z): ctx.a, ctx.like = V._arr(z), z; o = np.zeros((len(z), T)); lib().cm_reference(len(o), ctx.a.ctypes, o.ctypes); return V._back(V.tame(o), z)
    @staticmethod
    def backward(ctx, c): c = V._arr(c); g = np.zeros_like(ctx.a); lib().cm_reference_back(len(g), ctx.a.ctypes, c.ctypes, g.ctypes); return V._back(V.tame(g), ctx.like)


class Match(torch.autograd.Function):
    @staticmethod
    def forward(ctx, th, f): ctx.a, ctx.b, ctx.like = V._arr(th), V._arr(f), th; o = np.zeros((len(th), T)); lib().cm_match(len(o), ctx.a.ctypes, ctx.b.ctypes, o.ctypes); return V._back(V.tame(o), th)
    @staticmethod
    def backward(ctx, c): c = V._arr(c); g, h = np.zeros_like(ctx.a), np.zeros_like(ctx.b); lib().cm_match_back(len(g), ctx.a.ctypes, ctx.b.ctypes, c.ctypes, g.ctypes, h.ctypes); return V._back(V.tame(g), ctx.like), V._back(V.tame(h), ctx.like)


class LogLik(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, y):
        a, b, need = V._arr(z), V._arr(y), ctx.needs_input_grad[0]; lp, g = np.zeros(len(a)), np.zeros_like(a) if need else None; lib().cm_loglik(len(a), a.ctypes, b.ctypes, lp.ctypes, g.ctypes if need else None, None)
        lp += (gammaln(b + 10) - gammaln(b + 1) - gammaln(10) + 10 * np.log(10)).sum(1); ok = np.isfinite(lp) & (lp > -1e5)
        if need: ok &= (np.abs(g) < 1e8).all(1); ctx.save_for_backward(V._back(np.where(ok[:, None], g, 0.), z))
        return V._back(np.where(ok, lp, -1e5), z)
    @staticmethod
    def backward(ctx, w): return w[:, None] * ctx.saved_tensors[0], None


class Alpha(V.Constants):
    """Distribution of alpha (prior units): a normal with learned skewness and tails, four numbers per outbreak."""
    N, SHAPE, PARTS = 4, 3, ('m', 'g', 's', 'd')
    def __init__(self, o): self.m, self.g, self.s, self.d = o[:, :1], (o[:, 1:2] - .5).clamp(-6, 1).exp(), .8 * torch.tanh(o[:, 2:3]), .95 + .55 * torch.sigmoid(o[:, 3:] - 2.3)
    def _copy(self, **k): r = Alpha.__new__(Alpha); [setattr(r, n, k.get(n, getattr(self, n))) for n in self.PARTS]; return r
    def shape(self): return torch.cat([self.g.log(), self.s, self.d], 1)
    def moved(self, k): return self._copy(m=self.m + self.g * k[:, :1], g=self.g * torch.exp(.5 * k[:, 1:2]), s=(self.s + .5 * k[:, 2:3]).clamp(-1.2, 1.2), d=(self.d + .2 * k[:, 3:]).clamp(.95, 1.6))
    def draw(self, e): return self.m + self.g * V.bend(e, self.s, self.d), (-.5 * e ** 2 - .5 * math.log(2 * math.pi) - torch.log(self.g) - V.log_slope(e, self.s, self.d)).sum(-1)
    def density(self, x, back=False): e = V.unbend((x - self.m) / self.g, self.s, self.d); lq = (-.5 * e ** 2 - .5 * math.log(2 * math.pi) - torch.log(self.g) - V.log_slope(e, self.s, self.d)).sum(-1); return (lq, e) if back else lq


class Model(V.Model):
    constants, C, fixes = Alpha, 1, 2
    def __init__(self, design='A', width=48): super().__init__('A', width)
    def reference(self, lb): return Reference.apply(V.latents(lb, torch.zeros(len(lb), 1, dtype=lb.dtype)).double())
    def match(self, th, f): return Match.apply(th.double(), f)
    def loglik(self, z, y, c): return LogLik.apply(z, y)
    @staticmethod
    def basis(u): return torch.cat([u, u ** 2], -1)


def simulate(n, seed, design='A'): s = R.simulate(n, seed); return {'y': s['y'], 'c': torch.zeros(n, 0, V.M.J), 'z': None}


def load(path):
    ck = torch.load(path, weights_only=False); m = Model()
    if any(k.startswith('first.') for k in ck['model']): m = W.Model(m)
    m.load_state_dict(ck['model']); return m.eval()
