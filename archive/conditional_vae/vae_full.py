"""
Full cVAE (autoregressive decoder + free bits): aimed at q and its posterior collapse
================================================================================
The baseline vae_full.py showed that the method works (mean corr(ϑ)≈0.57, coverage≈89%), but in the recovery
figure q[20-39]/q[40-59]/q[60+] are flat clouds: for these weakly informed dimensions the decoder simply returns the prior
mean (posterior collapse). Experiments also showed that a lower beta_kl diverges, so that is not a solution.

This version has two structural upgrades; everything else (data, embedding, encoder, evaluation, figures) is identical to the baseline:

  1. Autoregressive decoder (follows the chain factorization of the proposal p(q,α,βc,βh|x,z)·p(ψM|x,z)·p(ψH|ψM,·))
     Baseline: one Gaussian head returns all 14 dimensions at once, conditionally independent → weak dimensions collapse to the prior.
     This version: generated one dimension at a time in a fixed order; dimension k, p(θ_k | x, z, θ_{<k}), sees the earlier ones.
           The order is chosen on purpose: well identified parameters (beta_c,beta_h,alpha,psi_H) → chain of q (each q sees the
           earlier q and the strong parameters) → psi_M → nuisance (rho,delay,nb) last.
           The susceptibilities q of neighboring age groups are strongly correlated, so the difficult q[60+] can use its well inferred neighbors,
           which should pull it out of the flat cloud. Training uses teacher forcing (conditions on the true θ_{<k}),
           inference draws one dimension at a time (conditions on the θ_{<k} already drawn).

  2. free-bits KL (instead of the wrong path of tuning beta_kl)
     ------------------------------------------------------------------------
     Each latent dimension keeps a minimum KL allowance (free_bits, in nats) that is not penalized.
     This prevents collapse of the latent variables without the divergence caused by cutting beta_kl. beta_kl stays fixed at 1.0.

Usage:
  python vae_full_ar.py --data simulate_data/training_data/training_data.npz --epochs 120
  # To change the strength of free bits: --free_bits 0.2
"""

import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ============================================================================
# 0) Read the data + assemble the 14-dimensional target (without the fixed reference group of q), as in the baseline
# ============================================================================
def load_data(path):
    d = np.load(path, allow_pickle=True)
    inc = d["incidence"].astype(np.float32)
    hh  = d["hh_finalsize"].astype(np.float32)
    scal = d["theta_targets_scalar"].astype(np.float32)
    q    = d["q"].astype(np.float32)
    psiM = d["psi_M"].astype(np.float32)
    scal_names = list(map(str, d["theta_targets_scalar_names"]))
    age_labels = list(map(str, d["age_labels"]))

    keep = q.std(0) > 1e-8
    ref_idx = int(np.where(~keep)[0][0]) if (~keep).any() else -1
    q_free = q[:, keep]
    q_free_names = [f"q[{age_labels[i]}]" for i in range(len(age_labels)) if keep[i]]

    theta = np.concatenate([scal, q_free, psiM], axis=1)
    names = scal_names + q_free_names + ["psiM_assort", "psiM_inter"]
    nuisance = np.array([n in ("rho", "delay_mean", "nb_size") for n in names])

    print(f"[data] N={inc.shape[0]}  incidence{inc.shape}  hh{hh.shape}  theta{theta.shape}")
    if ref_idx >= 0:
        print(f"[data] fixed reference group q[{age_labels[ref_idx]}]=1.0 removed -> target dimension {theta.shape[1]}")
    return inc, hh, theta, names, nuisance


# ============================================================================
# 1) Standardization, as in the baseline
# ============================================================================
class Scaler:
    def __init__(self, arr, axis, log1p=False):
        self.log1p = log1p
        a = np.log1p(arr) if log1p else arr
        self.mean = a.mean(axis=axis, keepdims=True)
        self.std = a.std(axis=axis, keepdims=True) + 1e-6

    def fwd(self, arr):
        a = np.log1p(arr) if self.log1p else arr
        return ((a - self.mean) / self.std).astype(np.float32)

    def inv(self, arr):
        a = arr * self.std + self.mean
        return np.expm1(a) if self.log1p else a


# ============================================================================
# 2) shared embedding, as in the baseline
# ============================================================================
class Embedding(nn.Module):
    def __init__(self, t_len=180, n_age=6, hh_len=27, emb_dim=64, dropout=0.0):
        super().__init__()
        self.inc_conv = nn.Sequential(
            nn.Conv1d(n_age, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.inc_head = nn.Linear(64, 64)
        self.hh_mlp = nn.Sequential(
            nn.Linear(hh_len, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.fuse = nn.Sequential(nn.Linear(64 + 32, emb_dim), nn.ReLU(),
                                  nn.Dropout(dropout))

    def forward(self, inc, hh):
        c = self.inc_conv(inc.transpose(1, 2)).squeeze(-1)
        c = torch.relu(self.inc_head(c))
        h = self.hh_mlp(hh)
        return self.fuse(torch.cat([c, h], dim=1))


# ============================================================================
# 3) Autoregressive decoder: p(θ_k | x, z, θ_{<k}), one dimension at a time
#    Shared context = base([emb, z]); one small head per dimension, with input [context, θ_{<k}].
# ============================================================================
class ARDecoder(nn.Module):
    def __init__(self, theta_dim, emb_dim, z_dim, hidden=128, head_hidden=64,
                 dropout=0.0):
        super().__init__()
        self.theta_dim = theta_dim
        self.base = nn.Sequential(
            nn.Linear(emb_dim + z_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        # Head k: input [context(hidden), θ_{<k}(k dimensions)] -> (mu_k, logvar_k)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden + k, head_hidden), nn.ReLU(),
                          nn.Linear(head_hidden, 2))
            for k in range(theta_dim)
        ])

    def forward_teacher(self, emb, z, theta_ar):
        """Training: teacher forcing; dimension k conditions on the true values theta_ar[:, :k] in AR order."""
        h = self.base(torch.cat([emb, z], dim=1))
        mus, lvs = [], []
        for k, head in enumerate(self.heads):
            inp = torch.cat([h, theta_ar[:, :k]], dim=1) if k > 0 else h
            out = head(inp)
            mus.append(out[:, 0:1]); lvs.append(out[:, 1:2])
        mu = torch.cat(mus, dim=1)
        lv = torch.cat(lvs, dim=1).clamp(-8, 6)
        return mu, lv                                    # AR order

    @torch.no_grad()
    def sample(self, emb, z):
        """Inference: draws one dimension at a time; dimension k conditions on the θ_{<k} already drawn (AR order, standardized scale)."""
        h = self.base(torch.cat([emb, z], dim=1))
        theta = torch.zeros(h.shape[0], 0, device=h.device)
        for k, head in enumerate(self.heads):
            inp = torch.cat([h, theta], dim=1) if k > 0 else h
            out = head(inp)
            mu, lv = out[:, 0:1], out[:, 1:2].clamp(-8, 6)
            xk = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
            theta = torch.cat([theta, xk], dim=1)
        return theta                                     # AR order


class CVAE(nn.Module):
    def __init__(self, theta_dim, ar_order, emb_dim=64, z_dim=16, hidden=128,
                 inc_shape=(180, 6), hh_len=27, use_data_dec=True, dropout=0.0):
        super().__init__()
        self.theta_dim, self.z_dim = theta_dim, z_dim
        self.ar_order = list(ar_order)
        inv = [0] * theta_dim
        for k, i in enumerate(self.ar_order):
            inv[i] = k
        self.inv_order = inv                             # AR order -> original order
        self.inc_shape = inc_shape
        self.hh_len = hh_len
        self.use_data_dec = use_data_dec

        self.embed = Embedding(emb_dim=emb_dim, dropout=dropout)
        self.enc = nn.Sequential(
            nn.Linear(theta_dim + emb_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.enc_mu = nn.Linear(hidden, z_dim)
        self.enc_logvar = nn.Linear(hidden, z_dim)
        self.dec = ARDecoder(theta_dim, emb_dim, z_dim, hidden, dropout=dropout)

        # ---- Data decoder p(x|z): third term of the objective in the proposal (auxiliary, keeps z informative) ----
        # Reconstructs the standardized x = [flattened incidence, hh_finalsize] from z, diagonal Gaussian.
        self.x_dim = inc_shape[0] * inc_shape[1] + hh_len
        if use_data_dec:
            self.data_dec = nn.Sequential(
                nn.Linear(z_dim, 256), nn.ReLU(),
                nn.Linear(256, 256), nn.ReLU(),
            )
            self.data_mu = nn.Linear(256, self.x_dim)
            self.data_logvar = nn.Linear(256, self.x_dim)

    def decode_data(self, z):
        h = self.data_dec(z)
        return self.data_mu(h), self.data_logvar(h).clamp(-8, 6)

    def encode(self, theta, emb):
        h = self.enc(torch.cat([theta, emb], dim=1))
        return self.enc_mu(h), self.enc_logvar(h).clamp(-8, 6)

    @staticmethod
    def reparam(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, theta, inc, hh):
        emb = self.embed(inc, hh)
        z_mu, z_logvar = self.encode(theta, emb)
        z = self.reparam(z_mu, z_logvar)
        theta_ar = theta[:, self.ar_order]               # teacher forcing uses the true values in AR order
        th_mu, th_lv = self.dec.forward_teacher(emb, z, theta_ar)
        if self.use_data_dec:                            # p(x|z) auxiliary reconstruction
            x_mu, x_lv = self.decode_data(z)
        else:
            x_mu, x_lv = None, None
        return th_mu, th_lv, z_mu, z_logvar, x_mu, x_lv  # th_* in AR order


def gaussian_nll(target, mu, logvar):
    return 0.5 * (logvar + (target - mu) ** 2 / torch.exp(logvar)).sum(dim=1)


def kl_per_dim(mu, logvar):
    """KL( q(z_i|·) ‖ N(0,1) ) for each latent dimension, returns (B, z_dim)."""
    return -0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar))


# ============================================================================
# 4) Training: free-bits KL (minimum allowance per latent dimension)+ beta warmup
# ============================================================================
def train(model, tr, va, epochs, batch, lr, beta_kl, kl_warmup, free_bits,
          patience, min_delta, recon_x, device, weight_decay=0.0):
    """Training + early stopping.

    Early stopping follows the three rules of the earthquake NPP code: watch the val loss, stop after patience epochs without improvement, go back to the best weights.
    Key difference: this script has a KL warmup. beta changes during the first kl_warmup epochs, so the val loss of a changing objective
    is not comparable (it falls to -6~-10, which is not real). Early stopping is therefore judged only after the warmup (beta at its full value),
    otherwise a false optimum from the warmup would be saved.

    Objective as in the proposal: L = KL(free-bits) - E[log p(ϑ|x,z)] - recon_x·E[log p(x|z)]
    The third term is the data decoder (auxiliary, marked optional in the proposal); recon_x=0 turns it off.
    """
    th_tr, inc_tr, hh_tr = tr
    th_va, inc_va, hh_va = va
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = th_tr.shape[0]
    hist = {"train": [], "val": []}
    ar = model.ar_order

    def batch_loss(th_b, inc_b, hh_b, beta):
        th_mu, th_lv, z_mu, z_lv, x_mu, x_lv = model(th_b, inc_b, hh_b)
        target_ar = th_b[:, ar]                                  # targets in AR order as well
        rec = gaussian_nll(target_ar, th_mu, th_lv).mean()      # -E[log p(ϑ|x,z)]
        kld = kl_per_dim(z_mu, z_lv).mean(0)                    # (z_dim,) batch mean
        kld_fb = torch.clamp(kld, min=free_bits).sum()         # free-bits
        loss = rec + beta * kld_fb
        if recon_x > 0 and x_mu is not None:                   # -recon_x·E[log p(x|z)]
            B = th_b.shape[0]
            x_target = torch.cat([inc_b.reshape(B, -1), hh_b], dim=1)  # standardized scale
            data_nll = gaussian_nll(x_target, x_mu, x_lv).mean()
            loss = loss + recon_x * data_nll
        return loss

    best_val = float("inf")
    best_state = None
    best_epoch = -1
    since_improve = 0

    for ep in range(1, epochs + 1):
        beta = beta_kl * min(1.0, ep / max(1, kl_warmup))
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for b in range(0, n, batch):
            idx = perm[b:b + batch]
            loss = batch_loss(th_tr[idx], inc_tr[idx], hh_tr[idx], beta)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        tr_loss = tot / n

        model.eval()
        with torch.no_grad():
            va_loss = batch_loss(th_va, inc_va, hh_va, beta).item()
        hist["train"].append(tr_loss); hist["val"].append(va_loss)

        # ---- Early stopping: judged only after the warmup (beta fixed at its full value)----
        tag = ""
        if ep >= kl_warmup:
            if va_loss < best_val - min_delta:
                best_val = va_loss
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = ep
                since_improve = 0
                tag = "  <- best"
            else:
                since_improve += 1

        if ep % 10 == 0 or ep == 1 or tag:
            print(f"  epoch {ep:3d}/{epochs}  beta={beta:.2f}  "
                  f"train {tr_loss:8.3f}  val {va_loss:8.3f}"
                  f"  (patience {since_improve}/{patience}){tag}")

        if ep >= kl_warmup and since_improve >= patience:
            print(f"[early-stop] val loss did not improve for {patience} epochs, "
                  f"stopped at epoch {ep}; going back to the best epoch {best_epoch}(val={best_val:.3f})")
            break

    # ---- Go back to the best weights (restore_best_weights)----
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[restore] loaded the best weights from epoch {best_epoch}(val={best_val:.3f})")
    else:
        print("[warn] early stopping was never judged (epochs <= kl_warmup?), using the last weights")
    return hist, best_epoch


# ============================================================================
# 5) Inference: autoregressive draws, one dimension at a time -> back to the original order -> undo the standardization
# ============================================================================
@torch.no_grad()
def posterior_samples(model, inc_row, hh_row, n_draws, th_scaler, device):
    model.eval()
    emb = model.embed(inc_row.to(device), hh_row.to(device)).repeat(n_draws, 1)
    z = torch.randn(n_draws, model.z_dim, device=device)
    draws_ar = model.dec.sample(emb, z)                        # (n_draws, D) AR order
    draws = draws_ar[:, model.inv_order].cpu().numpy()         # -> original order
    return th_scaler.inv(draws)


# ============================================================================
def main():
    ap = argparse.ArgumentParser(description="Full cVAE (autoregressive decoder + free bits)")
    ap.add_argument("--data", type=str, default="training_data.npz")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300, help="upper limit; early stopping usually ends the training sooner")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta_kl", type=float, default=1.0)
    ap.add_argument("--kl_warmup", type=int, default=30)
    ap.add_argument("--free_bits", type=float, default=0.1, help="minimum KL allowance per latent dimension (nat)")
    ap.add_argument("--patience", type=int, default=10, help="val loss: stop after this many epochs without improvement")
    ap.add_argument("--min_delta", type=float, default=0.0, help="smallest decrease that counts as an improvement")
    ap.add_argument("--recon_x", type=float, default=0.1,
                    help="weight of the data decoder p(x|z) (third term in the proposal, optional); 0 turns it off")
    ap.add_argument("--weight_decay", type=float, default=0.0,
                    help="Adam L2 regularization (optional); off by default. Experiments show that with restore-best in this framework "
                         "the overfitting is already handled, and regularization lowers corr (dropout in particular harms q)")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="encoder/decoder/embedding dropout (optional); off by default, for the reason above")
    ap.add_argument("--z_dim", type=int, default=16)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--n_draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="vae_ar")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={device}")

    inc, hh, theta, names, nuisance = load_data(args.data)
    if args.subset and args.subset < len(inc):
        inc, hh, theta = inc[:args.subset], hh[:args.subset], theta[:args.subset]
        print(f"[data] subset -> {len(inc)}")

    # ---- Builds the autoregressive order, exactly as in the factorization of the proposal ----
    #   p(ϑ|x,z) = p(q,α,βc,βh | x,z) · p(ψM | x,z) · p(ψH | ψM, x,z)
    #   i.e. block1 (βc,βh,α + chain of q) first -> ψM(assort,inter) -> ψH conditions on ψM (placed after ψM)
    #       -> observation nuisance (rho,delay,nb) last (so that it does not disturb the chain above)
    #   Note: psi_H must come after psi_M, so that the decoder sees the generated ψM when it generates ψH;
    #   this is the p(ψH|ψM,·) that the proposal asks for. Having psi_H first, as before, was wrong: the direction was reversed.
    block1 = ["beta_c", "beta_h", "alpha"] + [nm for nm in names if nm.startswith("q[")]
    psim = ["psiM_assort", "psiM_inter"]
    psih = ["psi_H"]
    nuis = ["rho", "delay_mean", "nb_size"]
    desired = [nm for nm in (block1 + psim + psih + nuis) if nm in names]
    for nm in names:                                     # fallback: anything missing goes to the end
        if nm not in desired:
            desired.append(nm)
    ar_order = [names.index(nm) for nm in desired]
    print(f"[AR] decoder order of generation (follows proposal p(ψH|ψM)): {desired}")

    # ---- Split ----
    n = len(inc)
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(n)
    n_test = min(args.n_eval, n // 10)
    n_cal, n_val = n // 10, n // 10
    te, ca, va, tr = idx[:n_test], idx[n_test:n_test+n_cal], \
                     idx[n_test+n_cal:n_test+n_cal+n_val], idx[n_test+n_cal+n_val:]
    print(f"[split] train={len(tr)} val={len(va)} cal={len(ca)} test={len(te)}")

    # ---- Standardize ----
    inc_sc = Scaler(inc[tr], axis=(0, 1), log1p=True)
    hh_sc  = Scaler(hh[tr],  axis=0,      log1p=True)
    th_sc  = Scaler(theta[tr], axis=0,    log1p=False)

    def pack(ix):
        return (torch.tensor(th_sc.fwd(theta[ix])).to(device),
                torch.tensor(inc_sc.fwd(inc[ix])).to(device),
                torch.tensor(hh_sc.fwd(hh[ix])).to(device))
    tr_t, va_t = pack(tr), pack(va)

    # ---- training ----
    print(f"[train] epochs<={args.epochs} z_dim={args.z_dim} "
          f"beta_kl={args.beta_kl} free_bits={args.free_bits} "
          f"recon_x={args.recon_x} patience={args.patience}(applies after the warmup) "
          f"weight_decay={args.weight_decay} dropout={args.dropout}")
    model = CVAE(theta_dim=theta.shape[1], ar_order=ar_order, z_dim=args.z_dim,
                 inc_shape=inc.shape[1:], hh_len=hh.shape[1],
                 use_data_dec=(args.recon_x > 0), dropout=args.dropout).to(device)
    hist, best_epoch = train(model, tr_t, va_t, args.epochs, args.batch, args.lr,
                             args.beta_kl, args.kl_warmup, args.free_bits,
                             args.patience, args.min_delta, args.recon_x, device,
                             weight_decay=args.weight_decay)

    # ---- Evaluation (identical to the baseline)----
    print(f"[eval] test={len(te)} series, {args.n_draws} posterior draws each ...")
    inc_te = torch.tensor(inc_sc.fwd(inc[te]))
    hh_te  = torch.tensor(hh_sc.fwd(hh[te]))
    truth = theta[te]
    D = theta.shape[1]
    post_mean = np.zeros((len(te), D)); cover90 = np.zeros(D)
    sbc_ranks = np.zeros((len(te), D))
    for j in range(len(te)):
        draws = posterior_samples(model, inc_te[j:j+1], hh_te[j:j+1],
                                  args.n_draws, th_sc, device)
        post_mean[j] = draws.mean(0)
        lo, hi = np.percentile(draws, [5, 95], axis=0)
        cover90 += ((lo <= truth[j]) & (truth[j] <= hi)).astype(float)
        sbc_ranks[j] = (draws < truth[j]).mean(0)
    cover90 /= len(te)

    rmse = np.sqrt(((post_mean - truth) ** 2).mean(0))
    corr = np.array([np.corrcoef(post_mean[:, k], truth[:, k])[0, 1] for k in range(D)])

    print("\n  param           RMSE     corr    cover90   type")
    for k in range(D):
        tag = "nuisance" if nuisance[k] else "ϑ target"
        print(f"  {names[k]:14s} {rmse[k]:7.4f}  {corr[k]:5.3f}   {cover90[k]:5.1%}   {tag}")
    print(f"\n  [summary] mean corr(ϑ target only) = {corr[~nuisance].mean():.3f}   "
          f"mean cover90(all) = {cover90.mean():.1%}  (ideal ~90%)")

    # ---- Figure 1 ----
    ncol = 4; nrow = int(np.ceil((D + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.4 * nrow)); axes = axes.ravel()
    ax = axes[0]; ax.plot(hist["train"], label="train"); ax.plot(hist["val"], label="val")
    if best_epoch > 0:
        ax.axvline(best_epoch - 1, color="green", ls=":", lw=1.5,
                   label=f"best (ep {best_epoch})")
    ax.set_title("Training curve"); ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend()
    for k in range(D):
        ax = axes[k + 1]
        col = "#7f7f7f" if nuisance[k] else "#d95f0e"
        ax.scatter(truth[:, k], post_mean[:, k], s=8, alpha=0.4, color=col)
        lim = [truth[:, k].min(), truth[:, k].max()]; ax.plot(lim, lim, "k--", lw=1)
        ax.set_title(f"{names[k]}\nRMSE={rmse[k]:.3f} r={corr[k]:.2f}", fontsize=9)
        ax.set_xlabel("true"); ax.set_ylabel("post mean")
    for k in range(D + 1, len(axes)):
        axes[k].axis("off")
    plt.rcParams["axes.unicode_minus"] = False
    plt.tight_layout(); plt.savefig(f"{args.out}_recovery.png", dpi=120); plt.close()

    # ---- Figure 2 ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5))
    colors = ["#7f7f7f" if nuisance[k] else "#d95f0e" for k in range(D)]
    a1.bar(range(D), cover90, color=colors)
    a1.axhline(0.9, color="k", ls="--", lw=1, label="target 0.90")
    a1.set_xticks(range(D)); a1.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    a1.set_ylabel("90% CI coverage"); a1.set_title("Per-parameter coverage"); a1.legend()
    a2.hist(sbc_ranks.ravel(), bins=20, density=True, color="#2c7fb8", alpha=0.8)
    a2.axhline(1.0, color="k", ls="--", lw=1, label="uniform (calibrated)")
    a2.set_xlabel("SBC rank (P(draw < truth))"); a2.set_ylabel("density")
    a2.set_title("SBC rank histogram (flat = calibrated)"); a2.legend()
    plt.tight_layout(); plt.savefig(f"{args.out}_coverage_sbc.png", dpi=120); plt.close()

    torch.save({"model": model.state_dict(), "ar_order": ar_order,
                "names": names, "nuisance": nuisance,
                "inc_sc": vars(inc_sc), "hh_sc": vars(hh_sc), "th_sc": vars(th_sc),
                "args": vars(args)}, f"{args.out}_model.pt")
    print(f"\n[done] saved: {args.out}_model.pt / {args.out}_recovery.png / {args.out}_coverage_sbc.png")
    print("[compare] look at q[20-39]~q[60+] in vae_full_recovery.png: if the flat clouds tilt up and r rises => AR works.")


if __name__ == "__main__":
    main()