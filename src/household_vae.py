"""VAE for the household model. Input: daily counts and, optionally, household surveys. Trained on simulated data with the ELBO only:
no parameter labels, no HMC, no calibration; the decoder is the household model itself and has no trainable parts.

Posterior for one outbreak
  constants  th = (alpha, SAR, psi) in prior units: a flexible three-dimensional distribution, computed in one pass from the data
  path       log beta_c(t) given th: normal. The network gives the path for the standard constants (prior medians), hence an infection curve;
             the mean for other constants is the path that keeps this infection curve
             (household_match.cpp) + a small learned correction; the covariance is built from a linearised epidemic
The first part of the mean carries the strong, curved relation between the constants and beta_c(t) that counts alone cannot break.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import household as M
T, P, D = 120, 123, 3
LM, S0, S1 = math.log(.35), .25, .05; ROUNDS = list(range(15, 121, 15))
DESIGNS = {'A': ([], [], []), 'B': ([120], [M.BLOOD], [2000]), 'C': (ROUNDS, [M.PCR] * 8, [250] * 8), 'D': (ROUNDS, [M.BOTH] * 8, [250] * 8)}


FAST = ('-DSUB=2',)                                                                                   # two RK4 steps a day (more on fast days): log-likelihood error below 0.01, half the time of four
def _lib(): return M.library('household_match', *FAST)
def _arr(x): return np.ascontiguousarray(x.detach().numpy(), dtype=np.float64)
def _back(x, like): return torch.as_tensor(x, dtype=like.dtype)
def tame(x): x[~(np.abs(x) < 1e8).all(1)] = 0.; return x                                             # absurd values early in training: no information, no slope


class Reference(torch.autograd.Function):
    """z -> log of the total infection rate at the start of every day."""
    @staticmethod
    def forward(ctx, z): a = _arr(z); o = np.zeros((len(a), T)); _lib().hh_reference(len(a), a.ctypes, o.ctypes); o = np.where(np.isfinite(o), np.maximum(o, 1e-12), 1e-12); ctx.a, ctx.o, ctx.like = a, o, z; return _back(np.log(o), z)
    @staticmethod
    def backward(ctx, c): c = np.ascontiguousarray(_arr(c) / ctx.o); g = np.zeros_like(ctx.a); _lib().hh_reference_back(len(g), ctx.a.ctypes, c.ctypes, g.ctypes); return _back(tame(g), ctx.like)


class Match(torch.autograd.Function):
    """constants, log infection rate -> log beta_c(t) that reproduces it."""
    @staticmethod
    def forward(ctx, th, f): a, b = _arr(th), np.exp(_arr(f)); o = np.zeros((len(a), T)); _lib().hh_match(len(a), a.ctypes, b.ctypes, o.ctypes); ctx.a, ctx.b, ctx.like = a, b, th; return _back(tame(o), th)
    @staticmethod
    def backward(ctx, c): c = _arr(c); g, h = np.zeros_like(ctx.a), np.zeros_like(ctx.b); _lib().hh_match_back(len(g), ctx.a.ctypes, ctx.b.ctypes, c.ctypes, g.ctypes, h.ctypes); return _back(tame(g), ctx.like), _back(tame(h * ctx.b), ctx.like)


class LogLik(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, y, c, design):
        days, kinds, _ = DESIGNS[design]; need = ctx.needs_input_grad[0]; q = M.loglik(_arr(z), _arr(y), days, kinds, _arr(c) if days else None, need, True, FAST); lp = q[0] if need else q; ok = np.isfinite(lp) & (lp > -1e5)
        if need: ok &= (np.abs(q[1]) < 1e8).all(1); ctx.save_for_backward(_back(np.where(ok[:, None], q[1], 0.), z))
        return _back(np.where(ok, lp, -1e5), z)                                                          # absurd draws early in training: very low likelihood, no slope
    @staticmethod
    def backward(ctx, w): return w[:, None] * ctx.saved_tensors[0], None, None, None


def latents(lb, th): return torch.cat([(lb[..., :1] - LM) / S0, lb.diff(dim=-1) / S1, th], -1)


def simulate(n, seed, design):
    rng = np.random.default_rng(seed); z = rng.normal(size=(n, P)); days, kinds, m = DESIGNS[design]; x, Y, _ = M.curve(z, days); y = M.report(x, rng); c = M.survey(Y, m, kinds, rng) if days else np.zeros((n, 0, M.J)); return {'y': torch.as_tensor(y, dtype=torch.float32), 'c': torch.as_tensor(c, dtype=torch.float32), 'z': z}


def bend(e, s, d): return torch.sinh((torch.asinh(e) + s) / d)                                       # sinh-arcsinh: s skews, d changes the tails
def unbend(x, s, d): return torch.sinh(torch.asinh(x) * d - s)
def log_slope(e, s, d): return torch.log(torch.cosh((torch.asinh(e) + s) / d)) - torch.log(d) - .5 * torch.log1p(e * e)


class Constants:
    """Distribution of the three constants: a triangular, invertible map of standard normals with 22 parameters per outbreak."""
    N, SHAPE = 22, 14
    def __init__(self, o): self.m, ls, self.c, self.q, self.v, self.s, ld = o[:, :3], o[:, 3:6], o[:, 6:9], o[:, 9:13], .5 * torch.tanh(o[:, 13:16]), .8 * torch.tanh(o[:, 16:19]), o[:, 19:22]; self.g = (ls - 1.).clamp(-6, 1).exp(); self.d = .95 + .55 * torch.sigmoid(ld - 2.3)      # tails like a normal distribution or lighter
    PARTS = ('m', 'g', 'c', 'q', 'v', 's', 'd')
    def _copy(self, **k): r = Constants.__new__(Constants); [setattr(r, n, k.get(n, getattr(self, n))) for n in self.PARTS]; return r
    def detach(self): return self._copy(**{n: getattr(self, n).detach() for n in self.PARTS})
    def shape(self): return torch.cat([self.g.log(), self.c, self.q, self.s, self.d], 1)[:, :14]
    def moved(self, k):
        """Correction in units of the current spread: centre, scale, dependence, curvature, skewness, tails."""
        C = self.cholesky(); g = self.g * torch.exp(.5 * k[:, 3:6]); s = lambda j: g[:, j, None]
        return self._copy(m=self.m + (C @ k[:, :3, None])[:, :, 0], g=g, c=self.c + torch.cat([s(1), s(2), s(2)], 1) * k[:, 6:9], q=self.q + .5 * torch.cat([s(1), s(2), s(2), s(2)], 1) * k[:, 9:13], v=(self.v + .5 * k[:, 13:16]).clamp(-.7, .7), s=(self.s + .5 * k[:, 16:19]).clamp(-1.2, 1.2), d=(self.d + .2 * k[:, 19:22]).clamp(.95, 1.6))
    def cholesky(self): C = torch.diag_embed(self.g).clone(); C[:, 1, 0], C[:, 2, 0], C[:, 2, 1] = self.c[:, 0], self.c[:, 1], self.c[:, 2]; return C
    def _shift(self, k, e):
        if k == 0: return self.m[:, 0], self.g[:, 0]
        if k == 1: return self.m[:, 1] + self.c[:, 0] * e[0] + self.q[:, 0] * (e[0] ** 2 - 1), self.g[:, 1] * torch.exp(self.v[:, 0] * torch.tanh(e[0]))
        return self.m[:, 2] + self.c[:, 1] * e[0] + self.c[:, 2] * e[1] + self.q[:, 1] * (e[0] ** 2 - 1) + self.q[:, 2] * e[0] * e[1] + self.q[:, 3] * (e[1] ** 2 - 1), self.g[:, 2] * torch.exp(self.v[:, 1] * torch.tanh(e[0]) + self.v[:, 2] * torch.tanh(e[1]))
    def draw(self, e):                                                                                 # e: draws x outbreaks x 3 -> values, log density
        x, lq, es = [], -.5 * (e ** 2).sum(-1) - 1.5 * math.log(2 * math.pi), [e[..., k] for k in range(3)]
        for k in range(3): a, b = self._shift(k, es); x.append(a + b * bend(es[k], self.s[:, k], self.d[:, k])); lq = lq - torch.log(b) - log_slope(es[k], self.s[:, k], self.d[:, k])
        return torch.stack(x, -1), lq
    def density(self, x, back=False):
        es, lq = [], -1.5 * math.log(2 * math.pi)
        for k in range(3): a, b = self._shift(k, es); e = unbend((x[..., k] - a) / b, self.s[:, k], self.d[:, k]); lq = lq - .5 * e ** 2 - torch.log(b) - log_slope(e, self.s[:, k], self.d[:, k]); es.append(e)
        return (lq, torch.stack(es, -1)) if back else lq


class Model(nn.Module):
    constants, C, fixes = Constants, 3, 9                                                              # number of constants, terms in the path correction; counts_vae.py overrides these and the four functions below
    def reference(self, lb): return Reference.apply(latents(lb, torch.zeros(len(lb), self.C, dtype=lb.dtype)).double())
    def match(self, th, f): return Match.apply(th.double(), f)
    def loglik(self, z, y, c): return LogLik.apply(z, y, c, self.design)
    @staticmethod
    def basis(u): return torch.cat([u, u ** 2, u[..., :1] * u[..., 1:], u[..., 1:2] * u[..., 2:]], -1)

    def __init__(self, design, width=48):
        super().__init__(); self.design = design; self.rounds = DESIGNS[design][0]; R = len(self.rounds); W = width
        self.register_buffer('center', torch.zeros(T)); self.register_buffer('scale', torch.ones(T)); A = torch.tril(torch.ones(T, T)) * S1; A[:, 0] = S0; self.register_buffer('A', A); k = torch.exp(-.5 * (torch.arange(-6, 7) / 2.) ** 2); self.register_buffer('kernel', (k / k.sum())[None, None])
        n, s, i = M.states(); self.register_buffer('size', torch.as_tensor(n, dtype=torch.long) - 1); u = [i, n - s, i > 0, s < n, s * i]; self.register_buffer('stat', torch.as_tensor(np.stack(u + [q * (n == k) for q in u[:4] for k in range(2, 7)]), dtype=torch.float32)); K = 5 * R + 20 + 2 * R if R else 0
        self.register_buffer('stat_center', torch.zeros(K)); self.register_buffer('stat_scale', torch.ones(K))
        self.survey = nn.Sequential(nn.Linear(R * (M.J + 6) + K, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU()) if R else None; G = 128 * bool(R)
        self.wide = nn.Sequential(nn.Linear(T + G, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU()); self.wide_path = nn.Linear(256, T)
        self.inp = nn.Conv1d(6, W, 1); self.film = nn.Linear(256, W); self.conv = nn.ModuleList([nn.Conv1d(W, W, 7, padding=3 * d, dilation=d, padding_mode='replicate') for d in (1, 2, 4, 8)]); self.norm = nn.ModuleList([nn.GroupNorm(1, W) for _ in range(4)])
        self.att_norm = nn.LayerNorm(W); self.att = nn.MultiheadAttention(W, 4, batch_first=True)
        self.day = nn.Conv1d(W, 1 + 5 + self.fixes, 1)                                                           # path, 5 coefficients of the linearised epidemic, 9 coefficients of the correction
        self.const = nn.Sequential(nn.Linear(256 + 2 * W + G, 128), nn.SiLU(), nn.Linear(128, self.constants.N + 2 * R))
        self.inp2 = nn.Conv1d(6, W, 1); self.conv2 = nn.ModuleList([nn.Conv1d(W, W, 7, padding=3 * d, dilation=d, padding_mode='replicate') for d in (1, 3, 9)]); self.norm2 = nn.ModuleList([nn.GroupNorm(1, W) for _ in range(3)])
        self.day2 = nn.Conv1d(W, 1 + 5 + self.fixes, 1); self.const2 = nn.Sequential(nn.Linear(256 + 2 * W + G, 128), nn.SiLU(), nn.Linear(128, self.constants.N + 2 * R))
        for l in (self.wide_path, self.day, self.const[-1], self.day2, self.const2[-1]): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)

    def fit_scaler(self, y, c):
        x = y.log1p(); self.center.copy_(x.mean(0)); self.scale.copy_(x.std(0))
        if self.rounds: x = self.statistics(y, c); self.stat_center.copy_(x.mean(0)); self.stat_scale.copy_(x.std(0).clamp_min(.01))        # a statistic can be constant: a blood test never shows who is infectious
    def statistics(self, y, c):
        """Survey totals per round (infectious, ever infected, households with each, susceptible-infectious pairs) and per household size over all rounds, with the case counts around the same days."""
        d = torch.tensor(self.rounds) - 1; x = c @ self.stat.T; return (torch.cat([x[:, :, :5].flatten(1), x[:, :, 5:].sum(1), self.smooth(y)[:, d], y.cumsum(1)[:, d]], 1) + .5).log()
    def smooth(self, x): return F.conv1d(F.pad(x.reshape(-1, 1, T), (6, 6), mode='replicate'), self.kernel).reshape(x.shape)

    def forward(self, y, c):
        logy = y.log1p(); s = (logy - self.center) / self.scale; ys = self.smooth(y); cum = y.cumsum(1) / 1e4; day = torch.linspace(-1, 1, T).expand_as(y); tot = (y.sum(1, keepdim=True).log1p() / 10).expand_as(y)
        g = [s]
        if self.survey is not None:
            m = torch.zeros(*c.shape[:2], 6).index_add_(2, self.size, c); g.append(self.survey(torch.cat([torch.cat([c / (m[:, :, self.size] + 1), m.log1p() / 5], 2).flatten(1), (self.statistics(y, c) - self.stat_center) / self.stat_scale], 1)))
        w = self.wide(torch.cat(g, 1)); h = self.inp(torch.stack([s, F.pad(logy.diff(dim=1), (1, 0)), self.smooth(logy) / 5, cum, day, tot], 1)) + self.film(w)[:, :, None]
        for conv, norm in zip(self.conv, self.norm): h = h + F.silu(conv(norm(h)))
        x = self.att_norm(h.transpose(1, 2)); h = h + self.att(x, x, x, need_weights=False)[0].transpose(1, 2); o = self.day(h)
        lb0 = LM + .25 * self.smooth(o[:, 0] + self.wide_path(w)); k = self.const(torch.cat([w, h.mean(2), h.amax(2)] + g[1:], 1))
        # second look: run the epidemic model once at the first guess and show the network how the expected counts differ from the data
        mu = .1 * self.reference(lb0).to(y.dtype).clamp(max=12).exp(); r = ((y - mu) / (mu + mu ** 2 / 10 + .1).sqrt()).clamp(-4, 4); near = self.smooth(r)
        h = h + self.inp2(torch.stack([r, near, self.smooth(self.smooth(near)), (self.smooth(mu) + .1).log() / 5, (lb0 - LM) * 2, ((ys + .1) / (self.smooth(mu) + .1)).log().clamp(-3, 3)], 1))
        for conv, norm in zip(self.conv2, self.norm2): h = h + F.silu(conv(norm(h)))
        o2 = self.day2(h); o = o + o2; lb0 = lb0 + .25 * self.smooth(o2[:, 0]); k = k + self.const2(torch.cat([w, h.mean(2), h.amax(2)] + g[1:], 1))
        N = self.constants.N; return lb0, self.constants(k[:, :N]), self.precision(o[:, 1:6], ys, cum, k[:, N:]), .1 * self.smooth(o[:, 6:])

    def precision(self, o, ys, cum, ks):
        """Cholesky factor of the posterior precision of the 120 path latents. A change p(t) of log beta_c changes the log incidence X, log prevalence E,
        the household part H and log susceptibles S by a linear recursion; counts inform X, surveys inform E and S."""
        B = len(o); mu = ys + .1; share, a, b = torch.sigmoid(o[:, 0] + 1.4), .5 * torch.sigmoid(o[:, 1]), torch.sigmoid(o[:, 2]); d = (10 * ys / 1e5 / (1 - cum).clamp_min(.02) * torch.exp(.3 * o[:, 3])).clamp(max=.5); k = torch.exp(.5 * o[:, 4]) / (1 / mu + .1)
        eye = torch.eye(T); E = H = S = torch.zeros(B, T); X, extra = [], []
        for t in range(T):
            x = share[:, t, None] * (eye[t] + E + S) + (1 - share[:, t, None]) * H; X.append(x); E, H, S = E + a[:, t, None] * (x - E), H + b[:, t, None] * (x - H), S - d[:, t, None] * x
            if t + 1 in self.rounds: j = self.rounds.index(t + 1); extra += [E * torch.exp(.5 * ks[:, 2 * j, None] + .5), S * torch.exp(.5 * ks[:, 2 * j + 1, None] + .5)]
        G = (torch.stack(X, 1) * k.sqrt()[:, :, None]) @ self.A
        if extra: G = torch.cat([G, torch.stack(extra, 1) @ self.A], 1)
        return torch.linalg.cholesky(eye + G.transpose(1, 2) @ G)

    def path_mean(self, lb0, th0, fix, th, e=None):
        """Mean of log beta_c(t) for given constants th (draws x outbreaks x C); e: the standard normals behind th, used by the second stage."""
        n, k = len(th), self.fixes; lb = self.match(th.reshape(-1, self.C), self.reference(lb0).repeat(n, 1)).to(th.dtype).reshape(n, -1, T) + torch.einsum('sbj,bjt->sbt', self.basis(torch.tanh(th - th0)), fix[:, :k])
        if fix.shape[1] > k: u = torch.tanh(e); lb = lb + torch.einsum('sbj,bjt->sbt', torch.cat([u, u ** 2], -1), fix[:, k:])
        return lb

    def centre(self, q): return q.draw(torch.zeros(1, len(q.m), self.C, dtype=q.m.dtype))[0][0]

    def sample(self, y, c, n, params=None, antithetic=True):
        """n draws per outbreak: latents z (draws x outbreaks x (120 + C)) and their log density."""
        lb0, q, L, fix = params or self(y, c); B, C = len(y), self.C; e = torch.randn(n // 2 if antithetic else n, B, T + C); e = torch.cat([e, -e]) if antithetic else e; th, lq = q.draw(e[..., :C])
        w = latents(self.path_mean(lb0, self.centre(q), fix, th, e[..., :C]), th); w = torch.cat([w[..., :T] + torch.linalg.solve_triangular(L.transpose(1, 2), e[..., C:].permute(1, 2, 0), upper=True).permute(2, 0, 1), th], -1)
        return w, lq - .5 * (e[..., C:] ** 2).sum(-1) - T / 2 * math.log(2 * math.pi) + L.diagonal(dim1=1, dim2=2).log().sum(1)

    def density(self, z, params):
        lb0, q, L, fix = params; th = z[..., T:]; lq, e = q.density(th, True); r = z[..., :T] - latents(self.path_mean(lb0, self.centre(q), fix, th, e), th)[..., :T]; e = torch.einsum('bij,sbi->sbj', L, r)
        return lq - .5 * (e ** 2).sum(-1) - T / 2 * math.log(2 * math.pi) + L.diagonal(dim1=1, dim2=2).log().sum(1)

    def joint(self, z, y, c): n, P = len(z), z.shape[-1]; return self.loglik(z.reshape(-1, P), y.repeat(n, 1), c.repeat(n, 1, 1)).reshape(n, -1) - .5 * (z ** 2).sum(-1) - P / 2 * math.log(2 * math.pi)


def elbo(model, y, c, draws=16): z, lq = model.sample(y, c, draws); return (lq - model.joint(z, y, c)).mean()


def wake(model, y, c, draws=64):
    """Reweighted wake update: draws and their weights are fixed; the network moves towards the reweighted draws. Same objective as in the counts-only VAE."""
    params = model(y, c)
    with torch.no_grad(): z, lq = model.sample(y, c, draws, params, False); w = (model.joint(z, y, c) - lq).softmax(0)
    return -(w * model.density(z, params)).sum(0).mean()


@torch.no_grad()
def bound(model, y, c, draws=128, seed=1420002):
    """Negative importance-weighted bound (used to choose checkpoints, on simulated validation data without labels), negative ELBO, effective sample fraction."""
    with torch.random.fork_rng():
        torch.manual_seed(seed); o = []
        for i in torch.arange(len(y)).split(32): z, lq = model.sample(y[i], c[i], draws, None, False); lw = model.joint(z, y[i], c[i]) - lq; o.append(torch.stack([-(torch.logsumexp(lw, 0) - math.log(draws)), -lw.mean(0), 1 / (lw.softmax(0) ** 2).sum(0) / draws]))
    return torch.cat(o, 1)
