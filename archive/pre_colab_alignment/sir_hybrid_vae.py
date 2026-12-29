"""
Hybrid VAE: the decoder contains the SIR model (differentiable, mechanistic) + an NN residual
================================================================================
Follows the direction discussed with my supervisor. It works in the **opposite direction** to the existing vae_full.py:

    vae_full.py (old)  encoder q(z|θ,x) -> decoder returns θ        reconstructs the parameters
    this file (new)    encoder q(β,α,ρ|x) -> decoder returns x      reconstructs the data

Three key points:

  1. **The low-dimensional latent space is the parameters themselves**: the latent vector has two parts
         z_phys (3 dimensions) --one-to-one map--> (β, α, ρ)    ← interpretable; the encoder output is the posterior
         z_res  (d dimensions)                             ← latent variables of the black-box residual
     All priors are N(0,1); parameter = exp(μ + σ·z_phys) is a lognormal prior (the simulated data
     use the same prior, so the KL in the ELBO is the standard closed-form Gaussian KL, without approximation).

  2. **decoder = two parts in one model**
         mechanistic part: differentiable SIR (unrolled Euler, differentiable in β,α) → mechanistic incidence curve λ^SIR_t
         black-box part: MLP(z_res) → a smooth correction curve over time f_t
     Two ways to combine them (--residual_mode):
         obs  : log λ_t = log λ^SIR_t + s·f_t          (corrects the observation layer/misspecification, default)
         beta : β_t = β·exp(s·f_t) goes into the SIR          (corrects a transmission rate that changes over time)
     s = --nn_scale; 0 gives the **purely mechanistic VAE** (control group).

  3. **Training needs no θ labels**: the loss uses only the observations x. So the same weights can be applied directly to real
     data (the old architecture needs ~10 hours of simulation first to create (θ,x) pairs).

The simplest SIR (as my supervisor said, start with the simplest one): one homogeneous population, no age and no household structure:
    dS/dt = -β S I / N,   dI/dt = β S I / N - α I

Observation model (added in step two; necessary for real data, and the key to a well calibrated posterior):
    y_t ~ NegBin(mean = ρ · new infections on that day, dispersion k)
    ρ  = reporting rate (a nuisance parameter to be inferred; part of the latent vector, marginalized out in the report)
    k  = overdispersion (a global learnable parameter, not one per sample)
  With a pure Poisson model and a fully observed population, one curve holds tens of thousands of events -> the true posterior is about a thousandth wide,
  so amortization errors always fall outside the interval (measured cover90 ≈ 10%). With ρ and overdispersion, the width of the true posterior
  is back to a reasonable size, and only then does the coverage mean something.

Training objective (--iwae K):
    K=1 -> ordinary ELBO; K>1 -> IWAE (importance weighted), the standard way to reduce the amortization gap
    and to keep q from being too narrow. The cost is that the SIR model is unrolled K times.

Usage (output goes to results_hybrid/ by default):
  # baseline with the correct model (16 minutes on a CPU, cover90 ≈ 89%)
  python sir_hybrid_vae.py --n_train 16000 --epochs 200 --iwae 5 --patience 30 \
      --out results_hybrid/sir_final2
  # misspecified baseline: intervention in the true β, the black box makes up for it (cover90 ≈ 69%)
  python sir_hybrid_vae.py --n_train 8000 --epochs 150 --iwae 5 --patience 25 \
      --misspec 1 --residual_mode beta --free_bits 0.5 \
      --out results_hybrid/mis_fb
  # purely mechanistic control (black box off)
  python sir_hybrid_vae.py --nn_scale 0 --out results_hybrid/sir_pure
"""

import argparse
import copy
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

# ============================================================================
# 0) Priors and fixed settings (population, initial infections, and number of observed days are fixed inputs)
# ============================================================================
LOG_BETA_M, LOG_BETA_S = float(np.log(0.35)), 0.25      # β  median 0.35 per day
LOG_ALPHA_M, LOG_ALPHA_S = float(np.log(0.20)), 0.20    # α  median 0.20 (5-day infectious period)
LOG_RHO_M, LOG_RHO_S = float(np.log(0.10)), 0.30        # ρ  median 10% reporting rate
NB_K = 10.0                                              # overdispersion used to simulate data
N_POP = 100_000.0
I0 = 20.0
T_DAYS = 120
SUBSTEP = 2                                              # 2 Euler substeps per day
PHYS_NAMES = ["beta", "alpha", "rho"]


def phys_from_z(z_phys):
    """Standardized latent variables (B,3) -> (β, α, ρ). One-to-one map from the lognormal priors, differentiable."""
    beta = torch.exp(LOG_BETA_M + LOG_BETA_S * z_phys[:, 0])
    alpha = torch.exp(LOG_ALPHA_M + LOG_ALPHA_S * z_phys[:, 1])
    rho = torch.exp(LOG_RHO_M + LOG_RHO_S * z_phys[:, 2])
    return beta, alpha, rho


# ============================================================================
# 1) Differentiable SIR: the mechanistic half of the decoder
# ============================================================================
def sir_incidence(beta, alpha, beta_mod=None, T=T_DAYS, substep=SUBSTEP):
    """Unrolled Euler solution of the SIR model; returns daily new infections (B, T). Differentiable in beta/alpha/beta_mod throughout.

    beta_mod: (B, T) daily multiplicative correction, used for --residual_mode beta; None means that β is constant.
    """
    B = beta.shape[0]
    dev, dt = beta.device, 1.0 / substep
    S = torch.full((B,), N_POP - I0, device=dev)
    I = torch.full((B,), I0, device=dev)
    daily = []
    for t in range(T):
        b_t = beta if beta_mod is None else beta * beta_mod[:, t]
        acc = torch.zeros(B, device=dev)
        for _ in range(substep):
            new_inf = (b_t * S * I / N_POP * dt).clamp(min=0.0)
            new_inf = torch.minimum(new_inf, S)          # cannot infect more people than the remaining susceptibles
            S = S - new_inf
            I = (I + new_inf - alpha * I * dt).clamp(min=0.0)
            acc = acc + new_inf
        daily.append(acc)
    return torch.stack(daily, dim=1)


def nb_log_prob(y, mean, k):
    """NegBin(mean, dispersion k) log pmf. k -> ∞ reduces to the Poisson distribution."""
    mean = mean.clamp(min=1e-6)
    return torch.distributions.NegativeBinomial(
        total_count=k, logits=torch.log(mean) - torch.log(k)).log_prob(y)


# ============================================================================
# 2) Simulated training data: draw z from the prior -> SIR -> observation model
#    The prior is exactly the one inside the model, so the KL term is exact (not an approximation)
# ============================================================================
def make_data(n, seed=0, misspec=0.0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 3, generator=g)
    beta, alpha, rho = phys_from_z(z)

    beta_mod = None
    if misspec > 0:                                      # Misspecified case: in the true data β decreases over time
        t = torch.arange(T_DAYS).float()
        drop = torch.sigmoid((t - 55.0) / 8.0)           # an "intervention" around day 55
        amp = misspec * (0.5 + 0.5 * torch.rand(n, 1, generator=g))
        beta_mod = torch.exp(-amp * drop.unsqueeze(0))   # (n, T)

    with torch.no_grad():
        lam = sir_incidence(beta, alpha, beta_mod) * rho.unsqueeze(1)
        k = torch.tensor(NB_K)
        dist = torch.distributions.NegativeBinomial(
            total_count=k, logits=torch.log(lam.clamp(min=1e-6)) - torch.log(k))
        # NegativeBinomial does not accept a generator; a global stream with a fixed seed makes it reproducible
        torch.manual_seed(seed + 12345)
        y = dist.sample()
    # beta_mod is returned as well: inspect_patterns.py compares this "true pattern" with the one that the NN learned
    return y, z, torch.stack([beta, alpha, rho], 1), beta_mod


# ============================================================================
# 3) encoder: x -> q(z_phys | x) and q(z_res | x)
# ============================================================================
class Encoder(nn.Module):
    """full_cov=True makes q(z_phys|x) a full-covariance Gaussian (Cholesky).

    (β,α,ρ) has a posterior that is strongly correlated along R0, and a diagonal Gaussian gives the conditional variance, not the marginal
    variance: measured 3.5 times narrower than the true posterior (see check_posterior_vs_grid.py). In a 3-dimensional latent space
    the full covariance adds only 3 degrees of freedom, at almost no cost.
    """

    def __init__(self, z_res_dim, hidden=128, full_cov=True):
        super().__init__()
        self.full_cov = full_cov
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),        # keep features for 8 time segments: α is identified from the shape of the curve,
        )                                   # and pooling to a single point would erase the shape
        self.mlp = nn.Sequential(nn.Linear(64 * 8, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        # mu(3) + Cholesky lower triangle (3 diagonal + 3 off-diagonal); the diagonal mode uses the first 6 only
        self.head_phys = nn.Linear(hidden, 9 if full_cov else 6)
        self.z_res_dim = z_res_dim
        if z_res_dim > 0:
            self.head_res = nn.Linear(hidden, 2 * z_res_dim)
        tril = torch.tril_indices(3, 3, offset=-1)
        self.register_buffer("tril_i", tril[0])
        self.register_buffer("tril_j", tril[1])

    def forward(self, x_std):
        h = self.conv(x_std.unsqueeze(1)).flatten(1)
        h = self.mlp(h)
        o = self.head_phys(h)
        mu_p = o[:, :3]
        L = torch.diag_embed(torch.exp(0.5 * o[:, 3:6].clamp(-8, 4)))
        if self.full_cov:
            L = L.clone()
            L[:, self.tril_i, self.tril_j] = o[:, 6:9]
        if self.z_res_dim > 0:
            r = self.head_res(h)
            mu_r, lv_r = r[:, :self.z_res_dim], r[:, self.z_res_dim:].clamp(-8, 4)
        else:
            mu_r = lv_r = torch.zeros(h.shape[0], 0, device=h.device)
        return mu_p, L, mu_r, lv_r


# ============================================================================
# 4) decoder: mechanistic SIR + black-box NN residual
# ============================================================================
class ResidualNet(nn.Module):
    """z_res -> a smooth correction curve f_t over time. A low-order cosine basis keeps it smooth (so that it does not fit noise)."""

    def __init__(self, z_res_dim, n_basis=8, T=T_DAYS, anchor=True):
        super().__init__()
        # anchor: forces f(0)=0. Otherwise the constant part of the correction would be fully collinear with β
        # (β·exp(c) and β cannot be told apart), which would bias the estimate of β as a whole.
        self.anchor = anchor
        self.net = nn.Sequential(nn.Linear(z_res_dim, 64), nn.ReLU(),
                                 nn.Linear(64, n_basis))
        t = torch.linspace(0, np.pi, T)
        basis = torch.stack([torch.cos(k * t) for k in range(n_basis)], 0)  # (K, T)
        self.register_buffer("basis", basis)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)                # start from "no correction"

    def forward(self, z_res):
        f = torch.tanh(self.net(z_res) @ self.basis)     # (B, T), range (-1,1)
        return f - f[:, :1] if self.anchor else f


class HybridVAE(nn.Module):
    def __init__(self, z_res_dim=4, nn_scale=0.3, residual_mode="obs",
                 full_cov=True, anchor=True):
        super().__init__()
        self.z_res_dim = z_res_dim if nn_scale > 0 else 0
        self.nn_scale = nn_scale
        self.residual_mode = residual_mode
        self.enc = Encoder(self.z_res_dim, full_cov=full_cov)
        self.res = ResidualNet(self.z_res_dim, anchor=anchor) \
            if self.z_res_dim > 0 else None
        self.log_k = nn.Parameter(torch.tensor(float(np.log(NB_K))))  # global overdispersion

    @staticmethod
    def reparam(mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    @staticmethod
    def q_phys(mu, L):
        return torch.distributions.MultivariateNormal(mu, scale_tril=L)

    def decode(self, z_phys, z_res):
        """The two models meet here: the SIR model gives the mechanistic curve, the NN gives the correction, and ρ scales to the observed level."""
        beta, alpha, rho = phys_from_z(z_phys)
        f = self.res(z_res) if self.res is not None else None
        if f is not None and self.residual_mode == "beta":
            lam = sir_incidence(beta, alpha, beta_mod=torch.exp(self.nn_scale * f))
        else:
            lam = sir_incidence(beta, alpha)
            if f is not None:
                lam = lam * torch.exp(self.nn_scale * f)
        return (lam * rho.unsqueeze(1)).clamp(min=1e-6)


def kl_std_normal(mu, logvar):
    if mu.shape[1] == 0:
        return torch.zeros(mu.shape[0], device=mu.device)
    return (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).sum(1)


def kl_per_dim(mu, logvar):
    """KL( q ‖ N(0,1) ) for each latent dimension, (B, d). Used for free bits."""
    return -0.5 * (1 + logvar - mu ** 2 - logvar.exp())


def kl_mvn_std(mu, L):
    """KL( N(mu, LLᵀ) ‖ N(0, I) ), closed form with full covariance."""
    d = mu.shape[1]
    tr = (L ** 2).sum([1, 2])
    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
    return 0.5 * (tr + (mu ** 2).sum(1) - d - logdet)


def log_normal(x, mu, logvar):
    if x.shape[-1] == 0:
        return torch.zeros(x.shape[:-1], device=x.device)
    return (-0.5 * (np.log(2 * np.pi) + logvar + (x - mu) ** 2 / logvar.exp())).sum(-1)


# ============================================================================
# 5) Training objective: K=1 -> ELBO; K>1 -> IWAE
# ============================================================================
def objective(model, x_b, y_b, beta_kl, K, free_bits=0.0):
    """Returns (loss, log reconstruction for each sample). IWAE: -log(1/K Σ w_i), w_i = p(y,z)/q(z|x)."""
    B = x_b.shape[0]
    mu_p, L_p, mu_r, lv_r = model.enc(x_b)
    dR = model.z_res_dim

    def rep(v):
        return v.unsqueeze(0).expand(K, *v.shape).reshape(K * B, *v.shape[1:])

    # z_res is drawn once for each data point and shared by the K samples of z_phys: this keeps the z_res part of the
    # KL in closed form, so free bits can be applied (against collapse), while the z_phys part is importance weighted as usual. By the Jensen
    # inequality, this is still a valid lower bound of log p(y|x).
    z_r = model.reparam(mu_r, lv_r) if dR > 0 else mu_r
    q_p = model.q_phys(rep(mu_p), rep(L_p))
    z_p = q_p.rsample()
    lam = model.decode(z_p, z_r.repeat(K, 1))
    k = model.log_k.exp()
    log_lik = nb_log_prob(y_b.repeat(K, 1), lam, k).sum(1)          # (K*B,)

    # free-bits: each residual latent dimension has an allowance of free_bits nats that is not penalized.
    # Without it, z_res collapses straight back to the prior and the black box learns only one average correction curve
    # that cannot vary between samples (observed: in misspecified data with interventions of different strength, all series were fitted by the same curve).
    kl_r = torch.clamp(kl_per_dim(mu_r, lv_r).mean(0), min=free_bits).sum() \
        if dR > 0 else torch.zeros((), device=x_b.device)

    if K == 1:                                                       # standard ELBO
        kl_p = kl_mvn_std(mu_p, L_p).mean()
        return -log_lik.mean() + beta_kl * (kl_p + kl_r), log_lik.mean()

    log_prior = log_normal(z_p, torch.zeros_like(z_p), torch.zeros_like(z_p))
    log_w = (log_lik + beta_kl * (log_prior - q_p.log_prob(z_p))).reshape(K, B)
    iwae = (torch.logsumexp(log_w, 0) - np.log(K)).mean()
    return -iwae + beta_kl * kl_r, log_lik.mean()


def train(model, x_tr, y_tr, x_va, y_va, args, device):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Cosine annealing: the bottleneck is now the amortization bias of the encoder (not the width of q), and a small learning rate at the end reduces it
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                       eta_min=args.lr * 0.02)
    n = x_tr.shape[0]
    hist = {"train": [], "val": []}
    best_val, best_state, best_ep, since = float("inf"), None, -1, 0

    for ep in range(1, args.epochs + 1):
        beta_kl = args.beta_kl * min(1.0, ep / max(1, args.kl_warmup))
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for b in range(0, n, args.batch):
            idx = perm[b:b + args.batch]
            loss, _ = objective(model, x_tr[idx], y_tr[idx], beta_kl, args.iwae,
                                 args.free_bits)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(idx)
        tr_loss = tot / n
        sched.step()

        model.eval()
        with torch.no_grad():
            va_loss = objective(model, x_va, y_va, beta_kl, args.iwae,
                              args.free_bits)[0].item()
        hist["train"].append(tr_loss)
        hist["val"].append(va_loss)

        tag = ""
        if ep >= args.kl_warmup:                          # warmup: the objective is still changing, so no early stopping
            if va_loss < best_val:
                best_val, best_ep, since = va_loss, ep, 0
                best_state = copy.deepcopy(model.state_dict())
                tag = "  <- best"
            else:
                since += 1
        if ep % 10 == 0 or ep == 1 or tag:
            print(f"  epoch {ep:3d}/{args.epochs}  beta={beta_kl:.2f}  "
                  f"train {tr_loss:10.1f}  val {va_loss:10.1f}  "
                  f"k={model.log_k.exp().item():5.1f}"
                  f"  (patience {since}/{args.patience}){tag}")
        if ep >= args.kl_warmup and since >= args.patience:
            print(f"[early-stop] epoch {ep} stopped, going back to epoch {best_ep}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[restore] loading the best weights from epoch {best_ep} (val={best_val:.1f})")
    return hist, best_ep


# ============================================================================
# 6) Inference: the encoder output is the posterior q(β,α,ρ|x)
# ============================================================================
@torch.no_grad()
def posterior_phys(model, x_std, n_draws=500):
    mu_p, L_p, _, _ = model.enc(x_std)
    B = mu_p.shape[0]
    z = model.q_phys(mu_p, L_p).sample((n_draws,))           # (n_draws, B, 3)
    phys = torch.stack(phys_from_z(z.reshape(-1, 3)), 1)
    return phys.reshape(n_draws, B, 3).cpu().numpy()


def summarize(draws, truth, name):
    pm = draws.mean(0)
    lo, hi = np.percentile(draws, [5, 95], axis=0)
    return dict(name=name, post_mean=pm, truth=truth,
                corr=float(np.corrcoef(pm, truth)[0, 1]),
                rmse=float(np.sqrt(((pm - truth) ** 2).mean())),
                post_sd=float(draws.std(0).mean()),      # posterior width, used to diagnose coverage
                bias=float((pm - truth).mean()),
                cover=float(((lo <= truth) & (truth <= hi)).mean()),
                sbc=(draws < truth[None, :]).mean(0))


def main():
    global N_POP, I0
    ap = argparse.ArgumentParser(description="Hybrid VAE: decoder = differentiable SIR + NN residual")
    ap.add_argument("--n_train", type=int, default=4000)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--beta_kl", type=float, default=1.0)
    ap.add_argument("--kl_warmup", type=int, default=10)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--iwae", type=int, default=1,
                    help="number of importance samples K; 1 = ordinary ELBO, >1 = IWAE (reduces the amortization gap)")
    ap.add_argument("--full_cov", type=int, default=1,
                    help="q(z_phys|x) as a full-covariance Gaussian; 0 = diagonal (mean field, clearly underestimates marginal variances)")
    ap.add_argument("--free_bits", type=float, default=0.0,
                    help="minimum KL allowance (nats) of each residual latent dimension, against collapse of z_res. Default 0: "
                         "when the data follow the SIR model, the black box should not be forced to encode noise. After systematic misspecification is confirmed "
                         "(see the size of the correction in figure 3a of inspect_patterns.py), raise it to ~0.5")
    ap.add_argument("--anchor", type=int, default=1,
                    help="force the residual curve to start at f(0)=0, which removes the collinearity with β")
    ap.add_argument("--z_res_dim", type=int, default=4)
    ap.add_argument("--nn_scale", type=float, default=0.3,
                    help="NN residual strength; 0 = purely mechanistic VAE (control group)")
    ap.add_argument("--residual_mode", choices=["obs", "beta"], default="obs")
    ap.add_argument("--misspec", type=float, default=0.0,
                    help=">0 makes the true β decrease over time in the simulated data (misspecified model), to test the value of the hybrid")
    ap.add_argument("--n_pop", type=float, default=N_POP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results_hybrid/sir_run",
                    help="output prefix (including the folder, created automatically)")
    args = ap.parse_args()

    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    N_POP = args.n_pop
    I0 = max(2.0, round(N_POP * 2e-4))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={device}  residual_mode={args.residual_mode} "
          f"nn_scale={args.nn_scale} iwae_K={args.iwae} misspec={args.misspec}")

    # ---- data ----
    n_va = args.n_train // 8
    n_all = args.n_train + args.n_test + n_va
    y, z_true, phys_true, _ = make_data(n_all, seed=args.seed, misspec=args.misspec)
    y_te, y_va, y_tr = y[:args.n_test], y[args.n_test:args.n_test + n_va], \
        y[args.n_test + n_va:]
    ph_te = phys_true[:args.n_test].numpy()
    print(f"[data] train={len(y_tr)} val={len(y_va)} test={len(y_te)}  T={T_DAYS}  "
          f"observed peak (median)={y_tr.max(1).values.median():.0f}  "
          f"observed total (median)={y_tr.sum(1).median():.0f}")

    log_y = torch.log1p(y_tr)
    m, s = log_y.mean(), log_y.std()

    def std(v):
        return ((torch.log1p(v) - m) / s).to(device)

    x_tr, x_va, x_te = std(y_tr), std(y_va), std(y_te)
    y_tr, y_va, y_te = y_tr.to(device), y_va.to(device), y_te.to(device)

    # ---- training ----
    model = HybridVAE(args.z_res_dim, args.nn_scale, args.residual_mode,
                      full_cov=bool(args.full_cov),
                      anchor=bool(args.anchor)).to(device)
    hist, best_ep = train(model, x_tr, y_tr, x_va, y_va, args, device)

    # ---- evaluation ----
    model.eval()
    draws = posterior_phys(model, x_te)                       # (n_draws, B, 3)
    res = [summarize(draws[:, :, j], ph_te[:, j], PHYS_NAMES[j]) for j in range(3)]
    r0_draws = draws[:, :, 0] / draws[:, :, 1]
    res.append(summarize(r0_draws, ph_te[:, 0] / ph_te[:, 1], "R0"))

    print(f"\n  learned overdispersion k = {model.log_k.exp().item():.2f} (truth {NB_K})")
    print("\n  param        RMSE     post_sd     bias     corr    cover90")
    for r in res:
        print(f"  {r['name']:8s} {r['rmse']:8.4f} {r['post_sd']:8.4f} "
              f"{r['bias']:+8.4f}  {r['corr']:6.3f}   {r['cover']:6.1%}")
    print("  [how to read] the target of cover90 is 90%. post_sd << RMSE => q too narrow or encoder biased; "
          "bias clearly not 0 => amortization bias; IWAE cannot fix it, the encoder needs more capacity")

    # ---- Figure 1: training curve + recovery ----
    fig, axes = plt.subplots(1, 5, figsize=(21, 3.8))
    axes[0].plot(hist["train"], label="train")
    axes[0].plot(hist["val"], label="val")
    if best_ep > 0:
        axes[0].axvline(best_ep - 1, color="green", ls=":", label=f"best ep {best_ep}")
    axes[0].set_title("Training curve (-ELBO/-IWAE)")
    axes[0].set_xlabel("epoch")
    axes[0].set_yscale("symlog")
    axes[0].legend()
    for ax, r in zip(axes[1:], res):
        ax.scatter(r["truth"], r["post_mean"], s=8, alpha=0.4, color="#d95f0e")
        lim = [r["truth"].min(), r["truth"].max()]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_title(f"{r['name']}  RMSE={r['rmse']:.3f}  r={r['corr']:.2f}  "
                     f"cov={r['cover']:.0%}", fontsize=10)
        ax.set_xlabel("true")
        ax.set_ylabel("posterior mean")
    plt.rcParams["axes.unicode_minus"] = False
    plt.tight_layout()
    plt.savefig(f"{args.out}_recovery.png", dpi=120)
    plt.close()

    # ---- Figure 2: parts of the decoder + histogram for the SBC calibration ----
    with torch.no_grad():
        mu_p, _, mu_r, _ = model.enc(x_te[:3])
        lam_full = model.decode(mu_p, mu_r)
        b, a, rho = phys_from_z(mu_p)
        lam_mech = sir_incidence(b, a) * rho.unsqueeze(1)
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.6))
    for j in range(3):
        ax = axes[j]
        ax.plot(y_te[j].cpu().numpy(), color="#666", lw=1, label="observed y")
        ax.plot(lam_mech[j].cpu().numpy(), color="#2c7fb8", lw=1.6,
                label="SIR only (mechanistic)")
        if model.res is not None:
            ax.plot(lam_full[j].cpu().numpy(), color="#d95f0e", lw=1.6, ls="--",
                    label="SIR + NN residual")
        ax.set_title(f"test #{j}  true β={ph_te[j,0]:.2f} α={ph_te[j,1]:.2f} "
                     f"ρ={ph_te[j,2]:.2f}", fontsize=9)
        ax.set_xlabel("day")
        if j == 0:
            ax.set_ylabel("reported cases / day")
            ax.legend(fontsize=7)
    ax = axes[3]
    for r in res[:3]:
        ax.hist(r["sbc"], bins=20, histtype="step", lw=1.5, density=True,
                label=r["name"])
    ax.axhline(1.0, color="k", ls="--", lw=1, label="uniform = calibrated")
    ax.set_xlabel("SBC rank  P(draw < truth)")
    ax.set_title("SBC calibration (flat = good)", fontsize=10)
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{args.out}_fit.png", dpi=120)
    plt.close()

    torch.save({"model": model.state_dict(), "args": vars(args),
                "x_scaler": (float(m), float(s))}, f"{args.out}_model.pt")
    print(f"\n[done] {args.out}_model.pt / {args.out}_recovery.png / {args.out}_fit.png")


if __name__ == "__main__":
    main()
