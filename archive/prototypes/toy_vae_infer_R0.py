"""
A conditional VAE that takes toy SIR curves and estimates R0
================================================================================
This is the minimal experiment that my supervisor suggested: toy SIR + VAE to estimate R0. The aim is not a complete study but to
**check whether the method itself works**: given one epidemic curve, can the VAE recover the R0 that generated it.

Follows the conditional VAE for SBI in proposal §3.5 and Nautiyal et al. [26], cut down to the minimum:
  - target of inference θ = the single number R0
  - data x     = one curve of total infections new_inf (the toy version has no age groups and no households)
  - cVAE has three parts: encoder q(z|θ,x) -> latent variable z -> decoder p(θ|x,z)
  - loss = reconstruction term + KL term (L(φ) in proposal §3.5, here in the most common β-VAE form)
  - inference: for one x_obs, draw many z from p(z), the decoder returns many R0 -> approximate posterior

Steps (as in Fig.2 of the proposal: train once, then one forward pass per inference):
  1. draw from the prior: R0            -> sample_prior
  2. toy SIR simulates a curve x   -> uses sir_tauleap.tau_leap_sir
  3. many (R0, x) pairs as the training set
  4. train cVAE
  5. on test curves with known truth, see whether the posterior covers the true value

Depends on: sir_tauleap.py (same folder), numpy, torch, matplotlib.
A CPU is enough; the network is small and trains in a few minutes.

Usage:
  python vae_infer_R0.py                 # run all steps with the default settings
  python vae_infer_R0.py --n 4000 --epochs 60
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sir_tauleap import tau_leap_sir


# ============================================================================
# Fixed settings (toy version: fixed inputs, not inferred)
# ============================================================================
N_POP = 10_000          # total population
I0 = 10                 # initial infections
TAU = 0.5               # tau-leap step
T_MAX = 120.0           # total number of simulated days
ALPHA_FIXED = 0.2       # fixed recovery rate (mean infectious period 5 days); only this is inferred: R0 -> beta = R0 * alpha
T_FIXED = int(round(T_MAX / TAU)) + 1   # length of the curve (fixed, as the network needs)

# R0 prior range (as in the proposal: influenza-like, mostly 1.2–2.3 in Boëlle [37], slightly wider here)
R0_MIN, R0_MAX = 1.2, 3.0


# ============================================================================
# 1) prior + simulation: turn one R0 into one curve x
# ============================================================================
def sample_R0(rng):
    """Draws one R0 from the (uniform) prior."""
    return float(rng.uniform(R0_MIN, R0_MAX))


def simulate_curve(R0, rng):
    """R0 -> one curve of total infections x (length T_FIXED).
    Only R0 is inferred, so alpha is fixed and beta = R0 * alpha."""
    beta = R0 * ALPHA_FIXED
    t, S, I, R, new_inf = tau_leap_sir(
        beta, ALPHA_FIXED, N_POP, I0, tau=TAU, t_max=T_MAX, rng=rng
    )
    # new_inf should have length T_FIXED; aligned here to be safe
    x = np.zeros(T_FIXED, dtype=np.float32)
    nd = min(len(new_inf), T_FIXED)
    x[:nd] = new_inf[:nd]
    return x


def make_dataset(n_samples, seed):
    """Generates n_samples pairs (R0, x). Returns R0 array (n,1), x array (n, T_FIXED)."""
    rng = np.random.default_rng(seed)
    R0s = np.zeros((n_samples, 1), dtype=np.float32)
    X = np.zeros((n_samples, T_FIXED), dtype=np.float32)
    for i in range(n_samples):
        r0 = sample_R0(rng)
        R0s[i, 0] = r0
        X[i] = simulate_curve(r0, rng)
        if (i + 1) % max(1, n_samples // 10) == 0:
            print(f"  simulated {i+1}/{n_samples} ...")
    return R0s, X


# ============================================================================
# 2) standardize the data: curve values can be in the thousands, R0 is in 1~3; the network trains well only after both are normalized
# ============================================================================
class Scaler:
    """Keeps the mean/standard deviation of the training set and applies the same standardization to all data afterwards."""
    def __init__(self, arr):
        self.mean = arr.mean(axis=0, keepdims=True)
        self.std = arr.std(axis=0, keepdims=True) + 1e-6

    def fwd(self, arr):     # original -> standardized
        return (arr - self.mean) / self.std

    def inv(self, arr):     # standardized -> original
        return arr * self.std + self.mean


# ============================================================================
# 3) conditional VAE
#    encoder: (θ, x) -> z with (mu, logvar)          == q_φ(z | θ, x)
#    decoder: (x, z) -> θ with (mu, logvar)          == p(θ | x, z)
#    x first goes through a small embedding to a low dimension (the shared embedding of the proposal)
# ============================================================================
class Embedding(nn.Module):
    """Compresses a curve of length T_FIXED to emb_dim dimensions (the shared embedding of the proposal, simplified to an MLP)."""
    def __init__(self, t_len, emb_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(t_len, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, emb_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class CVAE(nn.Module):
    def __init__(self, theta_dim=1, emb_dim=32, z_dim=8, hidden=64):
        super().__init__()
        self.theta_dim = theta_dim
        self.z_dim = z_dim
        self.embed = Embedding(T_FIXED, emb_dim)

        # encoder q(z | θ, x): takes [θ, embed(x)] -> mu/logvar of z
        self.enc = nn.Sequential(
            nn.Linear(theta_dim + emb_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.enc_mu = nn.Linear(hidden, z_dim)
        self.enc_logvar = nn.Linear(hidden, z_dim)

        # decoder p(θ | x, z): takes [embed(x), z] -> mu/logvar of θ
        self.dec = nn.Sequential(
            nn.Linear(emb_dim + z_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.dec_mu = nn.Linear(hidden, theta_dim)
        self.dec_logvar = nn.Linear(hidden, theta_dim)

    def encode(self, theta, emb):
        h = self.enc(torch.cat([theta, emb], dim=1))
        return self.enc_mu(h), self.enc_logvar(h)

    def decode(self, emb, z):
        h = self.dec(torch.cat([emb, z], dim=1))
        return self.dec_mu(h), self.dec_logvar(h)

    @staticmethod
    def reparam(mu, logvar):
        """reparameterization trick: z = mu + sigma * eps, so that gradients pass through the draw."""
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, theta, x):
        emb = self.embed(x)
        z_mu, z_logvar = self.encode(theta, emb)
        z = self.reparam(z_mu, z_logvar)
        th_mu, th_logvar = self.decode(emb, z)
        return th_mu, th_logvar, z_mu, z_logvar


def gaussian_nll(target, mu, logvar):
    """Gaussian negative log-likelihood (reconstruction term): -log p(θ | x, z), makes the Gaussian of the decoder cover the true value."""
    return 0.5 * (logvar + (target - mu) ** 2 / torch.exp(logvar)).sum(dim=1)


def kl_standard_normal(mu, logvar):
    """KL( q(z|·) ‖ N(0,I) ): pulls the latent variable back to the standard normal prior."""
    return -0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)).sum(dim=1)


# ============================================================================
# 4) train
# ============================================================================
def train(model, th_tr, x_tr, th_va, x_va, epochs, batch, lr, beta_kl):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = th_tr.shape[0]
    hist = {"train": [], "val": []}

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for b in range(0, n, batch):
            idx = perm[b:b + batch]
            th_b, x_b = th_tr[idx], x_tr[idx]
            th_mu, th_logvar, z_mu, z_logvar = model(th_b, x_b)
            rec = gaussian_nll(th_b, th_mu, th_logvar)
            kl = kl_standard_normal(z_mu, z_logvar)
            loss = (rec + beta_kl * kl).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        tr_loss = tot / n

        # Validation
        model.eval()
        with torch.no_grad():
            th_mu, th_logvar, z_mu, z_logvar = model(th_va, x_va)
            rec = gaussian_nll(th_va, th_mu, th_logvar)
            kl = kl_standard_normal(z_mu, z_logvar)
            va_loss = (rec + beta_kl * kl).mean().item()

        hist["train"].append(tr_loss); hist["val"].append(va_loss)
        if ep % max(1, epochs // 10) == 0 or ep == 1:
            print(f"  epoch {ep:3d}/{epochs}  train {tr_loss:8.3f}  val {va_loss:8.3f}")
    return hist


# ============================================================================
# 5) inference: for one x_obs, draw many z -> the decoder returns many R0 -> posterior
#    As in the proposal: latent draws from p(z), single forward pass per draw
# ============================================================================
@torch.no_grad()
def posterior_samples(model, x_row, n_draws, th_scaler):
    """x_row: one standardized curve, (1, T_FIXED) tensor. Returns n_draws values of R0 (original scale)."""
    model.eval()
    emb = model.embed(x_row).repeat(n_draws, 1)          # n_draws copies of the same x
    z = torch.randn(n_draws, model.z_dim)                # z ~ p(z) = N(0, I)
    th_mu, th_logvar = model.decode(emb, z)              # one Gaussian of θ for each z
    std = torch.exp(0.5 * th_logvar)
    draws = th_mu + std * torch.randn_like(std)          # draw once more from the Gaussian to get the complete posterior
    draws = draws.numpy()                                # standardized scale
    return th_scaler.inv(draws)[:, 0]                    # undo the standardization -> original R0


# ============================================================================
def main():
    ap = argparse.ArgumentParser(description="toy SIR + cVAE to estimate R0 (minimal check)")
    ap.add_argument("--n", type=int, default=3000, help="total number of samples, training + validation")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta_kl", type=float, default=1.0, help="KL term weight (β-VAE)")
    ap.add_argument("--z_dim", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_test", type=int, default=8, help="number of test curves for which to draw the posterior")
    ap.add_argument("--n_draws", type=int, default=2000, help="number of posterior draws for each x")
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    # ---- Generate the data ----
    print(f"[1/4] generating {args.n} pairs (R0, curve) ...")
    R0s, X = make_dataset(args.n, seed=args.seed)

    # Split into training/validation (9:1)
    n_val = max(1, args.n // 10)
    R0_tr, X_tr = R0s[:-n_val], X[:-n_val]
    R0_va, X_va = R0s[-n_val:], X[-n_val:]

    # ---- Standardize (with statistics of the training set)----
    xs = Scaler(X_tr); ths = Scaler(R0_tr)
    Xtr_s = xs.fwd(X_tr); Xva_s = xs.fwd(X_va)
    Rtr_s = ths.fwd(R0_tr); Rva_s = ths.fwd(R0_va)

    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    th_tr, x_tr = to_t(Rtr_s), to_t(Xtr_s)
    th_va, x_va = to_t(Rva_s), to_t(Xva_s)

    # ---- train ----
    print(f"[2/4] training the cVAE (epochs={args.epochs}, z_dim={args.z_dim}, "
          f"beta_kl={args.beta_kl})...")
    model = CVAE(theta_dim=1, z_dim=args.z_dim)
    hist = train(model, th_tr, x_tr, th_va, x_va,
                 epochs=args.epochs, batch=args.batch, lr=args.lr,
                 beta_kl=args.beta_kl)

    # ---- Evaluate on the validation set: scatter plot of the posterior mean against the truth + coverage ----
    print(f"[3/4] evaluation: posterior mean vs truth on the validation set ...")
    post_means = np.zeros(n_val)
    inside_90 = 0
    for j in range(n_val):
        draws = posterior_samples(model, x_va[j:j+1], args.n_draws, ths)
        post_means[j] = draws.mean()
        lo, hi = np.percentile(draws, [5, 95])
        if lo <= R0_va[j, 0] <= hi:
            inside_90 += 1
    truth = R0_va[:, 0]
    rmse = float(np.sqrt(np.mean((post_means - truth) ** 2)))
    corr = float(np.corrcoef(post_means, truth)[0, 1])
    cover90 = inside_90 / n_val
    print(f"    RMSE(posterior mean vs truth) = {rmse:.3f}")
    print(f"    correlation corr               = {corr:.3f}")
    print(f"    90% credible interval coverage   = {cover90:.2%}  (ideal ~90%)")

    # ---- drawing ----
    print(f"[4/4] drawing ...")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # (a) training curve
    ax = axes[0]
    ax.plot(hist["train"], label="train")
    ax.plot(hist["val"], label="val")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss (rec + KL)")
    ax.set_title("Training curve"); ax.legend()

    # (b) posterior mean vs truth on the validation set: points near the diagonal = accurate
    ax = axes[1]
    ax.scatter(truth, post_means, s=14, alpha=0.5, color="#d95f0e")
    lim = [R0_MIN - 0.1, R0_MAX + 0.1]
    ax.plot(lim, lim, "k--", lw=1, label="y = x (perfect)")
    ax.set_xlabel("true R0"); ax.set_ylabel("posterior mean R0")
    ax.set_title(f"Recovery on validation set\nRMSE={rmse:.3f}, corr={corr:.3f}")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.legend()

    # (c) complete posterior for a few test curves: the vertical line is the truth; inside the distribution = covered
    ax = axes[2]
    colors = plt.cm.viridis(np.linspace(0, 0.9, args.n_test))
    for k in range(min(args.n_test, n_val)):
        draws = posterior_samples(model, x_va[k:k+1], args.n_draws, ths)
        ax.hist(draws, bins=40, density=True, alpha=0.35,
                color=colors[k], histtype="stepfilled")
        ax.axvline(R0_va[k, 0], color=colors[k], lw=1.5, ls="--")
    ax.set_xlabel("R0"); ax.set_ylabel("posterior density")
    ax.set_title(f"{args.n_test} test posteriors\n(dashed line = true R0)")

    plt.rcParams["axes.unicode_minus"] = False
    plt.tight_layout()
    plt.savefig("vae_infer_R0_demo.png", dpi=130)
    print("figure saved as vae_infer_R0_demo.png")

    print("\n[how to read it]")
    print("  - if the points in the middle panel lie near the diagonal and the true vertical lines in the right panel lie inside their posteriors,")
    print("    the VAE can recover R0, and the minimal check that my supervisor asked for has passed.")
    print("  - coverage near 90% means that the uncertainty is calibrated well too (neither overconfident nor too cautious).")
    print("  - after that, add step by step: age structure -> households + hh_finalsize -> ψ_H -> real data.")


if __name__ == "__main__":
    main()
