"""
Step 1: prior predictive check of whether ψM is identifiable
================================================================================
Question: in the recovery figure ψM_inter has r=0.22 (almost a flat cloud) and ψM_assort has r=0.50.
Did the model fail to learn, or do the data contain no information about this dimension?

This script looks for the root cause: it fixes the other parameters at one baseline and varies one component of ψM only,
with several random seeds at each level, and checks whether the output data change with that component.
  · change in the data caused by the parameter >> random noise -> identifiable; the problem is the model or the training (fix the overfitting)
  · change in the data caused by the parameter ~ random noise  -> not identifiable by nature; tuning the model cannot help
                                        (the proposal already hedges this; the only remedy is another data channel)

Key design choices (follow the logic of the training distribution, to avoid a wrong verdict):
  1. While varying ψM, **R0 stays fixed**: after M changes, beta_c is computed again so that the community R0 is unchanged.
     Otherwise a change of the overall transmission strength would be mistaken for a signal of inter.
  2. ψM_inter is mixing across ages. It mainly changes the **profile of transmission between ages**, not the total,
     so the attack-rate profile by age group is examined, not only the total curve.
  3. ψM_assort serves as a control: with r=0.50 it is clearly more identifiable and shows what a real signal looks like.

Quantitative measure, for each summary channel:
  separability = Var_between(mean over levels) / Mean(variance across seeds within a level)
  >> 1 means that the signal exceeds the noise (identifiable); ~1 or less means that it is lost in the noise (not identifiable).

Usage:
  python check_identifiability_psiM.py            # default N=20000, 7 levels, 6 seeds per level
  python check_identifiability_psiM.py --n_pop 30000 --levels 9 --reps 8
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "simulate_data"))
import epidemic_simulator as es


# ---------------------------------------------------------------------------
# Takes the mechanistic signal (latent, without observation noise) and the observed signal (with ρ/delay/nb) from one simulation
# ---------------------------------------------------------------------------
def hh_age_coinfection(ever_inf, age, hh, A):
    """Candidate new channel: matrix of joint infection by age within households (6×6, upper triangle + diagonal = 21 dimensions).
    Each pair of infected members (a,b) of the same household adds C[a,b]+=1. Diagonal = joint infection at the same age,
    off-diagonal = joint infection across ages, which is the direct signal of ψM_inter (mixing across ages), without observation noise at the latent level.
    Normalized to frequencies, then the upper triangle is flattened."""
    C = np.zeros((A, A))
    inf_idx = np.where(ever_inf)[0]
    if len(inf_idx) >= 2:
        h = hh[inf_idx]; a = age[inf_idx]
        order = np.argsort(h, kind="stable")
        h = h[order]; a = a[order]
        bounds = np.where(np.diff(h))[0] + 1
        for g in np.split(a, bounds):
            if len(g) < 2:
                continue
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    C[g[i], g[j]] += 1; C[g[j], g[i]] += 1
    s = C.sum()
    if s > 0:
        C = C / s
    iu = np.triu_indices(A)
    return C[iu]                                        # 21 dimensions


def simulate_summaries(theta, pop, M0, rng, tau=0.25, t_max=180.0):
    age, hh, n_k, N_by_age = pop
    M = es.build_M_shape(theta["psi_M"], M0)
    I0_idx = rng.choice(len(age), size=40, replace=False)

    t, new_inf_by_age, ever_inf = es.simulate(
        theta["beta_c"], theta["beta_h"], theta["psi_H"], theta["q"],
        theta["alpha"], M, age, hh, n_k, N_by_age, I0_idx,
        tau=tau, t_max=t_max, rng=rng,
    )

    # (1) mechanistic signal: final attack rate by age group (latent ever_infected / population of that age)
    age_attack = np.bincount(age[ever_inf], minlength=es.A).astype(float) / np.maximum(N_by_age, 1)

    # (2) observed signal: the complete observation model gives the age profile of the reported incidence
    delay_pmf = es.gamma_delay_pmf(theta["delay_mean"])
    _, reported_daily = es.observation_model(
        new_inf_by_age, tau, theta["rho"], delay_pmf, theta["nb_size"], rng
    )
    tot = reported_daily.sum()
    obs_age_profile = reported_daily.sum(axis=0).astype(float) / max(tot, 1)  # share of each age in the total number of reports (6 dimensions)

    # (3) household final-size distribution (latent, 27 dimensions): existing channel, split by household size only, no age information
    hh_vec = es.hh_finalsize_vector(ever_inf, hh, n_k)

    # (4) candidate A: matrix of joint infection by age within households (latent, 21 dimensions)
    hh_coinf = hh_age_coinfection(ever_inf, age, hh, es.A)

    # (5) candidate B: latent incidence curve by age group, peak time + normalized shape
    #     ψM_inter changes transmission between ages in the community -> relative timing of the epidemics by age (which comes first, how synchronous).
    #     daily latent incidence (n_days, A). Peak time by age (6) + center of mass in time of the curve by age (6).
    daily_latent = es._to_daily(new_inf_by_age, tau).astype(float)   # (n_days, A)
    nd = daily_latent.shape[0]
    peak_t = daily_latent.argmax(axis=0).astype(float) / max(nd, 1)          # 6 dimensions: peak times
    tgrid = np.arange(nd)[:, None]
    col = daily_latent.sum(axis=0); col[col == 0] = 1.0
    centroid = (daily_latent * tgrid).sum(axis=0) / col / max(nd, 1)         # 6 dimensions: centers of mass in time
    age_timing = np.concatenate([peak_t, centroid])                         # 12 dimensions

    return dict(age_attack=age_attack, obs_age_profile=obs_age_profile,
                hh_final=hh_vec, hh_coinf=hh_coinf, age_timing=age_timing)


def separability(stacked):
    """stacked: (n_levels, n_reps, dim). Returns the between/within variance ratio for each dimension and one overall scalar."""
    level_means = stacked.mean(axis=1)                 # (n_levels, dim)
    var_between = level_means.var(axis=0)              # (dim,) variance of the means over levels
    var_within = stacked.var(axis=1).mean(axis=0)      # (dim,) variance across seeds within a level (averaged over levels)
    ratio = var_between / (var_within + 1e-12)
    # Overall: aggregated with total sums of squares (over all dimensions of the channel)
    overall = var_between.sum() / (var_within.sum() + 1e-12)
    return ratio, overall


def scan_component(comp, baseline, pop, M0, levels, reps, spread, seed0):
    """Varies psi_M[comp] over the levels baseline±spread, with reps seeds per level.
    R0 stays fixed: beta_c is computed again whenever M changes. Returns (n_levels,n_reps,dim) for each summary."""
    age, hh, n_k, N_by_age = pop
    vals = np.linspace(baseline["psi_M"][comp] - spread,
                       baseline["psi_M"][comp] + spread, levels)
    R0_fixed = baseline["R0"]

    out = None
    for i, v in enumerate(vals):
        th = dict(baseline)
        pm = baseline["psi_M"].copy(); pm[comp] = v
        th["psi_M"] = pm
        # Reproduce the training distribution: M changes -> compute beta_c again so that R0 = R0_fixed
        M = es.build_M_shape(pm, M0)
        th["beta_c"] = es.beta_c_for_target_R0(R0_fixed, th["q"], th["alpha"], M, N_by_age)

        reps_summ = [simulate_summaries(th, pop, M0,
                                        np.random.default_rng(seed0 + 1000 * i + r))
                     for r in range(reps)]
        if out is None:
            out = {k: [] for k in reps_summ[0]}
        for k in out:
            out[k].append(np.array([s[k] for s in reps_summ]))
    return vals, {k: np.array(v) for k, v in out.items()}   # each (levels,reps,dim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_pop", type=int, default=20000)
    ap.add_argument("--levels", type=int, default=7)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--spread", type=float, default=0.60, help="half width of the scan (prior σ=0.30, default ±2σ)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=str, default="identifiability_psiM.png")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    age, hh, n_k = es.build_population(args.n_pop, rng)
    N_by_age = np.bincount(age, minlength=es.A)
    pop = (age, hh, n_k, N_by_age)
    print(f"[pop] N={len(age)}  K={len(n_k)}  mean household size={len(age)/len(n_k):.2f}")

    # baseline: draw one stable θ from the prior, psi_M centered at (0,0), R0 at its median
    base = es.sample_prior(rng, es.M_WALLINGA, N_by_age)
    base["psi_M"] = np.array([0.0, 0.0])
    base["R0"] = 1.7
    base["beta_c"] = es.beta_c_for_target_R0(
        base["R0"], base["q"], base["alpha"],
        es.build_M_shape(base["psi_M"], es.M_WALLINGA), N_by_age)
    print(f"[baseline] R0={base['R0']}  SAR≈{base['SAR']:.1%}  psi_H={base['psi_H']:.2f}  "
          f"q={np.round(base['q'],2)}")
    print(f"[scan] per component: {args.levels} levels × {args.reps} seeds, half width ±{args.spread} (prior σ=0.30)\n")

    comps = {0: "psiM_assort (clustering of the same age / control)", 1: "psiM_inter (mixing across ages / in question)"}
    results = {}
    for c, name in comps.items():
        print(f"[run] scanning {name} ...")
        vals, summ = scan_component(c, base, pop, es.M_WALLINGA,
                                    args.levels, args.reps, args.spread, args.seed + c * 99991)
        results[c] = (vals, summ)

    # ---- Measure: table of separability ----
    print("\n" + "=" * 72)
    print("Identifiability measure: separability = Var_between(mean over levels) / Mean(variance across seeds within a level)")
    print("  >>1 = signal exceeds the noise (identifiable)   ~1 or less = lost in the noise (not identifiable)")
    print("=" * 72)
    chan_names = {"age_attack": "latent attack profile by age",
                  "obs_age_profile": "observed age profile (with noise)",
                  "hh_final": "household final-size (existing, 27 dimensions)",
                  "hh_coinf": "★candidate A, joint infection by age in households (21 dimensions)",
                  "age_timing": "★candidate B, peak timing by age (12 dimensions)"}
    print(f"\n  {'component':28s} {'channel':28s} {'separability':>14s}")
    print("  " + "-" * 72)
    overall_tab = {}
    for c, name in comps.items():
        _, summ = results[c]
        for ch in ("age_attack", "obs_age_profile", "hh_final", "hh_coinf", "age_timing"):
            _, ov = separability(summ[ch])
            overall_tab[(c, ch)] = ov
            print(f"  {name:28s} {chan_names[ch]:28s} {ov:14.2f}")
        print()

    # ---- Figure: two columns (assort/inter) × three rows (three channels), one line of means per level ----
    fig, axes = plt.subplots(4, 2, figsize=(13, 15))
    plt.rcParams["axes.unicode_minus"] = False
    row_chan = [("age_attack", "latent age attack-rate profile"),
                ("obs_age_profile", "observed age profile (reported share)"),
                ("hh_final", "household final-size (EXISTING channel)"),
                ("hh_coinf", "household age co-infection (NEW candidate)")]
    xlabels = {0: "age group", 1: "age group",
               2: "hh final-size bin (size1..6)", 3: "age-pair index (upper-tri)"}

    for col, (c, name) in enumerate(comps.items()):
        vals, summ = results[c]
        for row, (ch, title) in enumerate(row_chan):
            ax = axes[row][col]
            data = summ[ch]                              # (levels,reps,dim)
            level_mean = data.mean(axis=1)               # (levels,dim)
            dim = level_mean.shape[1]
            xs = np.arange(dim)
            cmap = plt.cm.viridis(np.linspace(0, 1, len(vals)))
            for i, v in enumerate(vals):
                ax.plot(xs, level_mean[i], color=cmap[i], lw=1.6,
                        label=f"{v:+.2f}" if (row == 0) else None)
            ov = overall_tab[(c, ch)]
            ax.set_title(f"{name.split(' (')[0]} → {title}\nseparability={ov:.2f}", fontsize=9)
            ax.set_xlabel(xlabels[row]); ax.set_ylabel(ch)
            if row == 0:
                ax.legend(title="ψ value", fontsize=7, ncol=2)
    fig.suptitle("ψM prior-predictive identifiability:  does the data move when the parameter moves?\n"
                 "(left assort = the more-identifiable control r≈0.50;  right inter = the questioned dim r≈0.22)",
                 fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(args.out, dpi=120); plt.close()
    print(f"[done] figure saved: {args.out}")

    # ---- Hint for the conclusion ----
    print("\n[how to read the figure]")
    print("  · check whether the lines in the three rows of the right column (inter) lie on top of each other: if the mean lines for different ψ almost coincide")
    print("    and separability≈1, then inter is not identifiable by nature; tuning the model or fixing the overfitting cannot help.")
    print("  · compare with the left column (assort): if its lines are clearly apart and its separability is clearly larger,")
    print("    this is what a signal looks like, and it shows that inter lacks information.")
    print("  · if the lines of inter are in fact apart as well (separability>>1), the problem lies in the model,")
    print("    so go back to step 2 and fix the overfitting (weight decay/dropout/smaller z_dim).")


if __name__ == "__main__":
    main()
