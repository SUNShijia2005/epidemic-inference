"""
Gold-standard comparison: amortized posterior of the VAE vs exact posterior on a grid
================================================================================
The simplest SIR has only 3 unknowns (β, α, ρ), so a grid over z space gives the **exact posterior**
(the likelihood is exactly the model that generated the data, so this is the true posterior, not an approximation). Only with it can
the two causes of low coverage be told apart:

    (a) q itself is too narrow  -> grid posterior wider than the VAE posterior         -> change the objective (IWAE)/add regularization
    (b) encoder has amortization bias -> mean of the grid posterior right, mean of the VAE biased -> more encoder capacity/data

Key to efficiency: the curves λ(β,α,ρ) on the grid do not depend on the observed data, so they are **computed once and shared by all test samples**.
64000 grid points × 120 days are unrolled once; after that each series needs only one sum of NB log-pmf values.

Usage:
  python check_posterior_vs_grid.py --ckpt results_hybrid/sir_final2_model.pt
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

import sir_hybrid_vae as H


def build_grid(n_beta, n_alpha, n_rho, span, device):
    """Builds a grid in standardized z space, returns (z_grid, log_prior, λ curves)."""
    g = [torch.linspace(-span, span, n, device=device)
         for n in (n_beta, n_alpha, n_rho)]
    zz = torch.stack(torch.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    log_prior = (-0.5 * zz ** 2).sum(1)                       # N(0,1), constant terms dropped
    with torch.no_grad():
        beta, alpha, rho = H.phys_from_z(zz)
        lam = H.sir_incidence(beta, alpha) * rho.unsqueeze(1)  # (G, T)
    return zz, log_prior, lam.clamp(min=1e-6), [x.cpu().numpy() for x in g]


def grid_posterior(y, lam, log_prior, k):
    """For one observed series y (T,), returns the normalized posterior weights on the grid (G,)."""
    ll = H.nb_log_prob(y.unsqueeze(0).expand(lam.shape[0], -1), lam, k).sum(1)
    logw = ll + log_prior
    return torch.softmax(logw, 0)


def marginal_stats(w, shape, axis, values):
    """Marginalizes the weights over one axis and returns (mean, standard deviation, 5%, 95%) on that axis, on the z scale."""
    wm = w.reshape(shape).sum(dim=[d for d in range(3) if d != axis]).cpu().numpy()
    wm = wm / wm.sum()
    mean = (wm * values).sum()
    sd = np.sqrt((wm * (values - mean) ** 2).sum())
    c = np.cumsum(wm)
    lo, hi = np.interp([0.05, 0.95], c, values)
    return mean, sd, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str,
                    default="results_hybrid/sir_final2_model.pt")
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--span", type=float, default=3.5)
    ap.add_argument("--out", type=str,
                    default="results_hybrid/posterior_vs_grid_final")
    args = ap.parse_args()

    device = "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    targs = ck["args"]
    H.N_POP = targs["n_pop"]
    H.I0 = max(2.0, round(H.N_POP * 2e-4))
    print(f"[ckpt] {args.ckpt}  n_pop={H.N_POP} iwae={targs['iwae']} "
          f"nn_scale={targs['nn_scale']}")

    # ---- Rebuild the test set with the same seeds/split as in training ----
    n_va = targs["n_train"] // 8
    n_all = targs["n_train"] + targs["n_test"] + n_va
    y, _, phys_true, _ = H.make_data(n_all, seed=targs["seed"],
                                     misspec=targs["misspec"])
    n_eval = min(args.n_eval, targs["n_test"])
    y_te = y[:n_eval].to(device)
    ph_te = phys_true[:n_eval].numpy()

    model = H.HybridVAE(targs["z_res_dim"], targs["nn_scale"],
                        targs["residual_mode"],
                        full_cov=bool(targs.get("full_cov", 1))).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    k = model.log_k.exp().detach()

    m, s = ck["x_scaler"]
    x_te = (torch.log1p(y_te) - m) / s

    # ---- Grid ----
    shape = (args.grid, args.grid, args.grid)
    print(f"[grid] {args.grid}^3 = {args.grid ** 3} points, unrolling the SIR ...")
    zz, log_prior, lam, axes_z = build_grid(*shape, args.span, device)

    # ---- VAE posterior (Gaussian in z space; with full covariance, marginal sd = sqrt(diag(LLᵀ)) )----
    with torch.no_grad():
        mu_p, L_p, _, _ = model.enc(x_te)
        sd_p = torch.sqrt(torch.diagonal(L_p @ L_p.transpose(1, 2), dim1=1, dim2=2))
    mu_p, sd_p = mu_p.numpy(), sd_p.numpy()

    # ---- Compare one series at a time ----
    stat = {n: {kk: [] for kk in ("g_mean", "g_sd", "g_cov", "v_mean", "v_sd", "v_cov")}
            for n in H.PHYS_NAMES}
    zt = np.stack([(np.log(ph_te[:, j]) - mu) / sg for j, (mu, sg) in enumerate(
        [(H.LOG_BETA_M, H.LOG_BETA_S), (H.LOG_ALPHA_M, H.LOG_ALPHA_S),
         (H.LOG_RHO_M, H.LOG_RHO_S)])], 1)                      # z coordinates of the true values

    examples = []
    for i in range(n_eval):
        w = grid_posterior(y_te[i], lam, log_prior, k)
        for j, name in enumerate(H.PHYS_NAMES):
            gm, gs, glo, ghi = marginal_stats(w, shape, j, axes_z[j])
            stat[name]["g_mean"].append(gm)
            stat[name]["g_sd"].append(gs)
            stat[name]["g_cov"].append(glo <= zt[i, j] <= ghi)
            vm, vs = mu_p[i, j], sd_p[i, j]
            stat[name]["v_mean"].append(vm)
            stat[name]["v_sd"].append(vs)
            stat[name]["v_cov"].append(abs(zt[i, j] - vm) <= 1.645 * vs)
        if i < 3:
            examples.append((i, w.reshape(shape)))

    print("\n  === z scale: comparison (grid = true posterior, VAE = amortized posterior)===")
    print("  param    grid sd  VAE sd   grid cov VAE cov   |VAE mean - grid mean|  truth-grid mean")
    for name in H.PHYS_NAMES:
        d = {kk: np.array(v) for kk, v in stat[name].items()}
        print(f"  {name:7s} {d['g_sd'].mean():7.4f}  {d['v_sd'].mean():7.4f}  "
              f"{d['g_cov'].mean():7.1%}  {d['v_cov'].mean():7.1%}  "
              f"{np.abs(d['v_mean'] - d['g_mean']).mean():14.4f}  "
              f"{np.sqrt(((zt[:len(d['g_mean']), H.PHYS_NAMES.index(name)] - d['g_mean']) ** 2).mean()):13.4f}")
    print("\n  How to read:")
    print("   · coverage of the grid should be ≈90% (this is the true posterior, used as a check)")
    print("   · VAE sd clearly < grid sd  => q too narrow")
    print("   · |VAE mean - grid mean| as large as the grid sd or larger => amortization bias is the main cause")

    # ---- Figure: marginal posterior on the grid vs VAE Gaussian for three test curves ----
    fig, axes = plt.subplots(len(examples), 3, figsize=(13, 3.2 * len(examples)))
    axes = np.atleast_2d(axes)
    for r, (i, W) in enumerate(examples):
        for j, name in enumerate(H.PHYS_NAMES):
            ax = axes[r, j]
            wm = W.sum(dim=tuple(d for d in range(3) if d != j)).numpy()
            wm = wm / wm.sum() / (axes_z[j][1] - axes_z[j][0])
            ax.plot(axes_z[j], wm, color="#2c7fb8", lw=2, label="grid (exact)")
            xs = axes_z[j]
            ax.plot(xs, np.exp(-0.5 * ((xs - mu_p[i, j]) / sd_p[i, j]) ** 2) /
                    (sd_p[i, j] * np.sqrt(2 * np.pi)), color="#d95f0e", lw=2,
                    ls="--", label="VAE q")
            ax.axvline(zt[i, j], color="k", ls=":", lw=1.2, label="truth")
            ax.set_xlabel(f"z_{name}")
            if j == 0:
                ax.set_ylabel(f"test #{i}\ndensity")
            if r == 0 and j == 0:
                ax.legend(fontsize=7)
    plt.rcParams["axes.unicode_minus"] = False
    plt.tight_layout()
    plt.savefig(f"{args.out}.png", dpi=120)
    print(f"\n[done] {args.out}.png")


if __name__ == "__main__":
    main()
