"""VAE for the household model with two age groups. Same two stages, objectives and training as household_vae.py / household_vae2.py (ELBO, then reweighted wake for
stage 2): no parameter labels, no HMC, no calibration, no weighting of draws at inference. New here: five constants, and the ages of cases and household members as input.

Data y (outbreaks x 240): daily reports of all ages, then daily reports in children. c: visited households per round and state (age.py)."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import age as A, household_vae as V, household_vae2 as W
T, C, P = A.T, A.C, A.P; ROUNDS = list(range(15, 121, 15)); FAST = ('-DSUB=2',)
DESIGNS = {'G': ([], [], []), 'GD': (ROUNDS, [A.BOTH] * 8, [250] * 8)}                                    # counts by age; the same plus PCR and blood tests in 250 households every 15 days
_lib = lambda: A.library('age_match', *FAST); _arr, _back, tame = V._arr, V._back, V.tame


class Reference(torch.autograd.Function):
    """z -> logs of the infection rates of children and of adults at the start of every day."""
    @staticmethod
    def forward(ctx, z): a = _arr(z); o = np.zeros((len(a), 2 * T)); _lib().ag_reference(len(a), a.ctypes, o.ctypes); o = np.where(np.isfinite(o), np.maximum(o, 1e-12), 1e-12); ctx.a, ctx.o, ctx.like = a, o, z; return _back(np.log(o), z)
    @staticmethod
    def backward(ctx, c): c = np.ascontiguousarray(_arr(c) / ctx.o); g = np.zeros_like(ctx.a); _lib().ag_reference_back(len(g), ctx.a.ctypes, c.ctypes, g.ctypes); return _back(tame(g), ctx.like)


class Match(torch.autograd.Function):
    """constants, log total infection rate -> log beta_c(t) that reproduces it."""
    @staticmethod
    def forward(ctx, th, f): a, b = _arr(th), np.exp(_arr(f)); o = np.zeros((len(a), T)); _lib().ag_match(len(a), a.ctypes, b.ctypes, o.ctypes); ctx.a, ctx.b, ctx.like = a, b, th; return _back(tame(o), th)
    @staticmethod
    def backward(ctx, c): c = _arr(c); g, h = np.zeros_like(ctx.a), np.zeros_like(ctx.b); _lib().ag_match_back(len(g), ctx.a.ctypes, ctx.b.ctypes, c.ctypes, g.ctypes, h.ctypes); return _back(tame(g), ctx.like), _back(tame(h * ctx.b), ctx.like)


class LogLik(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, y, c, design):
        days, kinds, _ = DESIGNS[design]; need = ctx.needs_input_grad[0]; q = A.loglik(_arr(z), _arr(y), True, days, kinds, _arr(c) if days else None, need, True, FAST); lp = q[0] if need else q; ok = np.isfinite(lp) & (lp > -1e5)
        if need: ok &= (np.abs(q[1]) < 1e8).all(1); ctx.save_for_backward(_back(np.where(ok[:, None], q[1], 0.), z))
        return _back(np.where(ok, lp, -1e5), z)
    @staticmethod
    def backward(ctx, w): return w[:, None] * ctx.saved_tensors[0], None, None, None


def simulate(n, seed, design):
    rng = np.random.default_rng(seed); z = rng.normal(size=(n, P)); days, kinds, m = DESIGNS[design]; x, Y, _ = A.curve(z, days); y = A.report(x, rng); c = A.survey(Y, m, kinds, rng) if days else np.zeros((n, 0, A.library('age_core').ag_size())); return {'y': torch.as_tensor(y, dtype=torch.float32), 'c': torch.as_tensor(c, dtype=torch.float32), 'z': z}


class Constants(V.Constants):
    """Distribution of the five constants: a triangular, invertible map of standard normals, in the order alpha, SAR, psi, eps, q (q last, because the ages of
    the cases tie it to the others). Each constant: centre + linear and quadratic terms in the earlier normals + scale(earlier) * bend(own normal)."""
    ORDER = [0, 1, 2, 4, 3]; BACK = [0, 1, 2, 4, 3]; LIN = [(k, i) for k in range(C) for i in range(k)]; QUAD = [(k, i, j) for k in range(C) for i in range(k) for j in range(i, k)]
    SIZES = {'m': C, 'g': C, 'c': len(LIN), 'q': len(QUAD), 'v': len(LIN), 's': C, 'd': C}; PARTS = tuple(SIZES); N = sum(SIZES.values()); SHAPE = 3 * C + len(LIN) + len(QUAD)
    def __init__(self, o): p = dict(zip(self.PARTS, o.split(list(self.SIZES.values()), 1))); self.m, self.g, self.c, self.q, self.v, self.s, self.d = p['m'], (p['g'] - 1.).clamp(-6, 1).exp(), p['c'], p['q'], .5 * torch.tanh(p['v']), .8 * torch.tanh(p['s']), .95 + .55 * torch.sigmoid(p['d'] - 2.3)
    def _copy(self, **k): r = Constants.__new__(Constants); [setattr(r, n, k.get(n, getattr(self, n))) for n in self.PARTS]; return r
    def shape(self): return torch.cat([self.g.log(), self.c, self.q, self.s, self.d], 1)
    def cholesky(self): L = torch.diag_embed(self.g).clone(); k, i = zip(*self.LIN); L[:, k, i] = self.c; return L
    def moved(self, k):
        """Correction in units of the current spread."""
        p = dict(zip(self.PARTS, k.split(list(self.SIZES.values()), 1))); own = lambda t: self.g[:, [a[0] for a in t]]
        return self._copy(m=self.m + (self.cholesky() @ p['m'][:, :, None])[:, :, 0], g=self.g * torch.exp(.5 * p['g']), c=self.c + own(self.LIN) * p['c'], q=self.q + .5 * own(self.QUAD) * p['q'], v=(self.v + .5 * p['v']).clamp(-.7, .7), s=(self.s + .5 * p['s']).clamp(-1.2, 1.2), d=(self.d + .2 * p['d']).clamp(.95, 1.6))
    def _shift(self, k, e):
        a, b = self.m[:, k], self.g[:, k]
        if k:
            u = [torch.tanh(x) for x in e[:k]]; a = a + sum(self.c[:, n] * e[i] for n, (r, i) in enumerate(self.LIN) if r == k) + sum(self.q[:, n] * (e[i] * e[j] - float(i == j)) for n, (r, i, j) in enumerate(self.QUAD) if r == k); b = b * torch.exp(sum(self.v[:, n] * u[i] for n, (r, i) in enumerate(self.LIN) if r == k))
        return a, b
    def draw(self, e):                                                                                 # e: draws x outbreaks x 5 -> constants in the order of age.py, log density
        x, lq, es = [], -.5 * (e ** 2).sum(-1) - C / 2 * math.log(2 * math.pi), [e[..., k] for k in range(C)]
        for k in range(C): a, b = self._shift(k, es); x.append(a + b * V.bend(es[k], self.s[:, k], self.d[:, k])); lq = lq - torch.log(b) - V.log_slope(es[k], self.s[:, k], self.d[:, k])
        return torch.stack([x[k] for k in self.BACK], -1), lq
    def density(self, x, back=False):
        es, lq = [], -C / 2 * math.log(2 * math.pi)
        for k in range(C): a, b = self._shift(k, es); e = V.unbend((x[..., self.ORDER[k]] - a) / b, self.s[:, k], self.d[:, k]); lq = lq - .5 * e ** 2 - torch.log(b) - V.log_slope(e, self.s[:, k], self.d[:, k]); es.append(e)
        return (lq, torch.stack(es, -1)) if back else lq


class Model(V.Model):
    constants, C, fixes = Constants, C, 20
    def reference(self, lb): return Reference.apply(V.latents(lb, torch.zeros(len(lb), C, dtype=lb.dtype)).double())
    def total(self, lb): r = self.reference(lb); return torch.logaddexp(r[:, :T], r[:, T:])
    def match(self, th, f): return Match.apply(th.double(), f)
    def loglik(self, z, y, c): return LogLik.apply(z, y, c, self.design)
    @staticmethod
    def basis(u): return torch.cat([u, u ** 2, *(u[..., i:i + 1] * u[..., i + 1:] for i in range(C - 1))], -1)

    def __init__(self, design, width=48):
        nn.Module.__init__(self); self.design = design; self.rounds = DESIGNS[design][0]; R = len(self.rounds); W_ = width; J = A.library('age_core').ag_size()
        for n in ('center', 'kid_center'): self.register_buffer(n, torch.zeros(T))
        for n in ('scale', 'kid_scale'): self.register_buffer(n, torch.ones(T))
        B = torch.tril(torch.ones(T, T)) * V.S1; B[:, 0] = V.S0; self.register_buffer('A', B); k = torch.exp(-.5 * (torch.arange(-6, 7) / 2.) ** 2); self.register_buffer('kernel', (k / k.sum())[None, None])
        t, s0, s1, i = A.states(); kid, ad, _ = A.types(); c, a = kid[t], ad[t]; n = c + a; self.register_buffer('kind_of', torch.as_tensor(t, dtype=torch.long)); u = [i, n - s0 - s1, c - s0, a - s1, i > 0, s0 + s1 < n, (s0 + s1) * i, (c - s0) * (a - s1), (c - s0) * s1, (a - s1) * s0]; self.many = len(u)
        self.register_buffer('stat', torch.as_tensor(np.stack(u + [q * (n == k) for q in (u[0], u[1], u[4], u[5], u[6]) for k in range(2, 7)] + [q * (c > 0) for q in (u[1], u[2], u[3], u[7])]), dtype=torch.float32)); K = self.many * R + len(self.stat) - self.many + 2 * R if R else 0
        self.register_buffer('stat_center', torch.zeros(K)); self.register_buffer('stat_scale', torch.ones(K))
        self.survey = nn.Sequential(nn.Linear(R * (J + 12) + K, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU()) if R else None; H = 128 * bool(R)
        self.wide = nn.Sequential(nn.Linear(2 * T + H, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU()); self.wide_path = nn.Linear(256, T)
        self.inp = nn.Conv1d(8, W_, 1); self.film = nn.Linear(256, W_); self.conv = nn.ModuleList([nn.Conv1d(W_, W_, 7, padding=3 * d, dilation=d, padding_mode='replicate') for d in (1, 2, 4, 8)]); self.norm = nn.ModuleList([nn.GroupNorm(1, W_) for _ in range(4)])
        self.att_norm = nn.LayerNorm(W_); self.att = nn.MultiheadAttention(W_, 4, batch_first=True); self.day = nn.Conv1d(W_, 1 + 5 + self.fixes, 1); self.const = nn.Sequential(nn.Linear(256 + 2 * W_ + H, 160), nn.SiLU(), nn.Linear(160, self.constants.N + 2 * R))
        self.inp2 = nn.Conv1d(8, W_, 1); self.conv2 = nn.ModuleList([nn.Conv1d(W_, W_, 7, padding=3 * d, dilation=d, padding_mode='replicate') for d in (1, 3, 9)]); self.norm2 = nn.ModuleList([nn.GroupNorm(1, W_) for _ in range(3)])
        self.day2 = nn.Conv1d(W_, 1 + 5 + self.fixes, 1); self.const2 = nn.Sequential(nn.Linear(256 + 2 * W_ + H, 160), nn.SiLU(), nn.Linear(160, self.constants.N + 2 * R))
        for l in (self.wide_path, self.day, self.const[-1], self.day2, self.const2[-1]): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)

    def odds(self, y): a, b = self.smooth(y[:, T:]), self.smooth(y[:, :T] - y[:, T:]); return ((a + .3) / (b + .9)).log()                      # smoothed log ratio of reported children to adults
    def fit_scaler(self, y, c):
        x = y[:, :T].log1p(); self.center.copy_(x.mean(0)); self.scale.copy_(x.std(0)); x = self.odds(y); self.kid_center.copy_(x.mean(0)); self.kid_scale.copy_(x.std(0).clamp_min(.05))
        if self.rounds: x = self.statistics(y, c); self.stat_center.copy_(x.mean(0)); self.stat_scale.copy_(x.std(0).clamp_min(.01))
    def statistics(self, y, c): d = torch.tensor(self.rounds) - 1; x = c @ self.stat.T; y = y[:, :T]; return (torch.cat([x[:, :, :self.many].flatten(1), x[:, :, self.many:].sum(1), self.smooth(y)[:, d], y.cumsum(1)[:, d]], 1) + .5).log()

    def forward(self, y, c):
        kid = self.odds(y); ks = ((kid - self.kid_center) / self.kid_scale).clamp(-6, 6); y2 = y; y = y[:, :T]; logy = y.log1p(); s = (logy - self.center) / self.scale; ys = self.smooth(y); cum = y.cumsum(1) / 1e4; day = torch.linspace(-1, 1, T).expand_as(y); tot = (y.sum(1, keepdim=True).log1p() / 10).expand_as(y); sure = (ys + .1).log() / 5; g = [s, ks]
        if self.survey is not None: m = torch.zeros(*c.shape[:2], 12).index_add_(2, self.kind_of, c); g.append(self.survey(torch.cat([torch.cat([c / (m[:, :, self.kind_of] + 1), m.log1p() / 5], 2).flatten(1), (self.statistics(y2, c) - self.stat_center) / self.stat_scale], 1)))
        w = self.wide(torch.cat(g, 1)); h = self.inp(torch.stack([s, F.pad(logy.diff(dim=1), (1, 0)), self.smooth(logy) / 5, cum, day, tot, ks, sure], 1)) + self.film(w)[:, :, None]
        for conv, norm in zip(self.conv, self.norm): h = h + F.silu(conv(norm(h)))
        x = self.att_norm(h.transpose(1, 2)); h = h + self.att(x, x, x, need_weights=False)[0].transpose(1, 2); o = self.day(h); lb0 = V.LM + .25 * self.smooth(o[:, 0] + self.wide_path(w)); k = self.const(torch.cat([w, h.mean(2), h.amax(2)] + g[2:], 1))
        # second look: run the epidemic model once at the first guess and show the network how expected counts and ages differ from the data
        e = self.reference(lb0).to(y.dtype); mu = .1 * torch.logaddexp(e[:, :T], e[:, T:]).clamp(max=12).exp(); r = ((y - mu) / (mu + mu ** 2 / 10 + .1).sqrt()).clamp(-4, 4); near = self.smooth(r); gap = (kid - (e[:, :T] - e[:, T:])).clamp(-3, 3)
        h = h + self.inp2(torch.stack([r, near, self.smooth(self.smooth(near)), (self.smooth(mu) + .1).log() / 5, (lb0 - V.LM) * 2, ((ys + .1) / (self.smooth(mu) + .1)).log().clamp(-3, 3), gap, gap * torch.tanh(ys / 5)], 1))
        for conv, norm in zip(self.conv2, self.norm2): h = h + F.silu(conv(norm(h)))
        o2 = self.day2(h); o = o + o2; lb0 = lb0 + .25 * self.smooth(o2[:, 0]); k = k + self.const2(torch.cat([w, h.mean(2), h.amax(2)] + g[2:], 1)); N = self.constants.N; return lb0, self.constants(k[:, :N]), self.precision(o[:, 1:6], ys, cum, k[:, N:]), .1 * self.smooth(o[:, 6:])

    def path_mean(self, lb0, th0, fix, th, e=None):
        n, k = len(th), self.fixes; lb = self.match(th.reshape(-1, C), self.total(lb0).repeat(n, 1)).to(th.dtype).reshape(n, -1, T) + torch.einsum('sbj,bjt->sbt', self.basis(torch.tanh(th - th0)), fix[:, :k])
        if fix.shape[1] > k: u = torch.tanh(e); lb = lb + torch.einsum('sbj,bjt->sbt', torch.cat([u, u ** 2], -1), fix[:, k:])
        return lb


def load(path):
    ck = torch.load(path, weights_only=False); m = Model(ck['design'])
    if any(k.startswith('first.') for k in ck['model']): m = W.Model(m)
    m.load_state_dict(ck['model']); return m.eval()
