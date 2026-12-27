"""Second stage of the household VAE: check the first answer, then correct it.

Stage 1 (household_vae.py) reads the data once and proposes a posterior. Stage 2 evaluates the model at a few fixed points of that proposal (its centre
and one step up and down along each constant: seven points for three constants), and sees how far log p(z, data) - log q(z) is from being constant - it would be constant if the proposal were exact.
A small network turns these differences into corrections of the centre, the spread and the path. Trained with the same ELBO: no labels, no HMC, no weighting of
draws; the correction uses the observed data only and costs a few model runs per outbreak."""
import math
import torch
from torch import nn
import household_vae as V
from household_vae import T, P, LogLik, latents, elbo, wake, bound, simulate      # same objectives and data
STEP = 1.3


class Model(nn.Module):
    def __init__(self, first, rounds=2):
        super().__init__(); self.first, self.rounds, self.design = first, rounds, first.design
        for p in first.parameters(): p.requires_grad_(False)
        C, N = first.C, first.constants.N; self.J = J = 1 + 2 * C; self.register_buffer('points', torch.cat([torch.zeros(1, C), STEP * torch.eye(C), -STEP * torch.eye(C)])); F_ = J * (2 + C) + first.constants.SHAPE
        self.nets = nn.ModuleList([nn.Sequential(nn.Linear(F_, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, N + J + 2 * C + 1)) for _ in range(rounds)])
        for n in self.nets: nn.init.zeros_(n[-1].weight); nn.init.zeros_(n[-1].bias)

    def train(self, mode=True): super().train(mode); self.first.eval(); return self

    def probe(self, y, c, params):
        lb0, q, L, fix = params; B = len(y)
        with torch.enable_grad():
            e = self.points[:, None].repeat(1, B, 1).requires_grad_(True); off = torch.zeros(self.J, B, T, dtype=y.dtype, requires_grad=True); th, lq = q.draw(e); w = latents(self.first.path_mean(lb0, self.first.centre(q), fix, th, e), th); z = torch.cat([w[..., :T] + off, th], -1); d = self.first.joint(z, y, c) - lq; ge, gw = torch.autograd.grad(d.sum(), (e, off))
        gw = gw.permute(1, 2, 0); step = torch.cholesky_solve(gw, L); return d.detach(), ge, (gw * step).sum(1).clamp_min(0).sqrt().T, (step.transpose(1, 2) @ self.first.A.T).clamp(-.5, .5)      # differences, slopes, size of the path misfit (in posterior SDs), suggested path changes

    def forward(self, y, c, every=False):
        with torch.no_grad(): lb0, q, L, fix = self.first(y, c)
        C, N, J, K = self.first.C, self.first.constants.N, self.J, self.first.fixes; fix = torch.cat([fix, torch.zeros(len(y), 2 * C, T, dtype=y.dtype)], 1)
        out = [(lb0, q, L, fix)]
        for net in self.nets:
            lb0, q, L, fix = (x.detach() for x in out[-1]); d, ge, size, step = self.probe(y, c, (lb0, q, L, fix)); squash = lambda x: torch.asinh(x) / 2
            f = torch.cat([squash(d - d[:1]).T, squash(ge).permute(1, 0, 2).flatten(1), squash(size).T, q.shape()], 1); o = net(f); k, gate, tilt, scale = o.split([N, J, 2 * C, 1], 1)
            lb0 = lb0 + torch.einsum('bj,bjt->bt', gate, step); up, dn, mid = step[:, 1:1 + C], step[:, 1 + C:], step[:, :1]; u = torch.tanh(torch.tensor(STEP)); new = torch.cat([(up - dn) / (2 * u), (up + dn - 2 * mid) / (2 * u ** 2)], 1); fix = torch.cat([fix[:, :K], fix[:, K:] + tilt[:, :, None] * new], 1)
            out.append((lb0, q.moved(k), L * torch.exp(.5 * scale)[:, :, None], fix))
        return out if every else out[-1]

    @torch.no_grad()
    def guarded(self, y, c, draws=64, margin=1., seed=0):
        """Safeguard, added after one answer in 4,096 went wrong in the original model (results_brownian/two_stage_vae_20261226/REPORT.md): estimate the ELBO of the
        answer before and after every correction from the observed data; if an earlier answer is better by more than `margin`, use it. Returns the answer and the round used."""
        every = self(y, c, True); state = torch.random.get_rng_state(); E = []
        for par in every: torch.manual_seed(seed); z, lq = self.sample(y, c, draws, par); E.append((self.joint(z, y, c) - lq).mean(0))
        torch.random.set_rng_state(state); E = torch.stack(E).nan_to_num(-math.inf); last = len(every) - 1; k = torch.where(E.max(0).values > E[last] + margin, E.argmax(0), torch.full((len(y),), last)); b = torch.arange(len(y)); pick = lambda f: torch.stack([f(x) for x in every])[k, b]
        return (pick(lambda x: x[0]), every[-1][1]._copy(**{n: pick(lambda x: getattr(x[1], n)) for n in every[-1][1].PARTS}), pick(lambda x: x[2]), pick(lambda x: x[3])), k

    def sample(self, y, c, n, params=None, antithetic=True): return self.first.sample(y, c, n, params or self(y, c), antithetic)
    def density(self, z, params): return self.first.density(z, params)
    def joint(self, z, y, c): return self.first.joint(z, y, c)


def loss(model, y, c, draws=8):
    """ELBO of the answer after every correction, summed: each round is trained on its own result."""
    return sum(-(model.joint(z, y, c) - lq).mean() for z, lq in (model.sample(y, c, draws, p) for p in model(y, c, True)[1:])) / model.rounds


def wake_loss(model, y, c, draws=64):
    """Reweighted wake update for both rounds: draws of the final answer and their weights are fixed; each round moves towards the reweighted draws."""
    every = model(y, c, True)[1:]
    with torch.no_grad(): z, lq = model.sample(y, c, draws, every[-1], False); w = (model.joint(z, y, c) - lq).softmax(0)
    return sum(-(w * model.density(z, p)).sum(0).mean() for p in every) / model.rounds


def load(path):
    """A trained network from its checkpoint (stage1.pt or model.pt)."""
    ck = torch.load(path, weights_only=False); m = V.Model(ck['design'])
    if any(k.startswith('first.') for k in ck['model']): m = Model(m)
    m.load_state_dict(ck['model']); return m.eval()
