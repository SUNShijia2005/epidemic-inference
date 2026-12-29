"""
Check: does a larger population in each simulation make q of the older groups more identifiable?
================================================================================
Background: in BASE2, q[60+] has corr=0.29 and q[40-59] has 0.41, which is weak. The suspected root cause is
"few infections in the older groups -> relatively large Poisson noise -> weak signal of the older groups in the data".

If so, more training samples do not help (ceiling of identifiability), but a larger population in each simulation
may help: more cases in the older groups in absolute terms -> relatively smaller random noise -> stronger attack signal of the older groups.

This script does not retrain the VAE. It checks this with the prior predictive signal-to-noise ratio only:
  for each q[k], take several values within the prior range with several seeds each, and see how
    separability = Var_between(mean over levels) / Mean(variance across seeds within a level)
  changes between populations of N=20000 and N=80000.
  · separability clearly rises with the larger population -> a larger population helps and the data are worth generating again.
  · almost no change       -> the older groups cannot be inferred well, and that is final.

Follows the logic of the training distribution: R0 stays fixed while q[k] varies (beta_c is computed again).
Usage:
  python check_pop_size_q.py                       # default q[20-39],q[40-59],q[60+], 20k vs 80k
  python check_pop_size_q.py --pops 20000 120000 --levels 7 --reps 6
"""

import argparse
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "simulate_data"))
import epidemic_simulator as es


def summaries(theta, pop, M0, rng, tau=0.25, t_max=180.0):
    age, hh, n_k, N_by_age = pop
    M = es.build_M_shape(theta["psi_M"], M0)
    I0_idx = rng.choice(len(age), size=40, replace=False)
    t, new_inf_by_age, ever_inf = es.simulate(
        theta["beta_c"], theta["beta_h"], theta["psi_H"], theta["q"],
        theta["alpha"], M, age, hh, n_k, N_by_age, I0_idx, tau=tau, t_max=t_max, rng=rng)
    # Latent attack rate by age (6 dimensions), where q[k] acts most
    age_attack = np.bincount(age[ever_inf], minlength=es.A).astype(float) / np.maximum(N_by_age, 1)
    # Observed profile by age (with noise, 6 dimensions)
    delay_pmf = es.gamma_delay_pmf(theta["delay_mean"])
    _, rep = es.observation_model(new_inf_by_age, tau, theta["rho"], delay_pmf, theta["nb_size"], rng)
    tot = rep.sum()
    obs = rep.sum(axis=0).astype(float) / max(tot, 1)
    return age_attack, obs


def sep_scalar(stacked):
    """stacked (levels,reps,dim) -> one overall separability."""
    lvl_mean = stacked.mean(axis=1)
    vb = lvl_mean.var(axis=0).sum()
    vw = stacked.var(axis=1).mean(axis=0).sum()
    return vb / (vw + 1e-12)


def sep_dim(stacked, d):
    """Looks at dimension d only (changing q[k] mainly moves the attack rate of group k)."""
    lvl_mean = stacked.mean(axis=1)[:, d]
    vb = lvl_mean.var()
    vw = stacked.var(axis=1)[:, d].mean()
    return vb / (vw + 1e-12)


def scan_q(k, baseline, pop, M0, qlo, qhi, levels, reps, seed0):
    age, hh, n_k, N_by_age = pop
    vals = np.linspace(qlo, qhi, levels)
    R0 = baseline["R0"]
    attk, obsv = [], []
    for i, v in enumerate(vals):
        th = dict(baseline); q = baseline["q"].copy(); q[k] = v; th["q"] = q
        M = es.build_M_shape(th["psi_M"], M0)
        th["beta_c"] = es.beta_c_for_target_R0(R0, q, th["alpha"], M, N_by_age)
        pa, po = [], []
        for r in range(reps):
            rng = np.random.default_rng(seed0 + 1000 * i + r)
            a, o = summaries(th, pop, M0, rng)
            pa.append(a); po.append(o)
        attk.append(pa); obsv.append(po)
    return np.array(attk), np.array(obsv)      # (levels,reps,6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pops", type=int, nargs="+", default=[20000, 80000])
    ap.add_argument("--kidx", type=int, nargs="+", default=[3, 4, 5],
                    help="which components of q to vary (0=0-5 reference..5=60+); default q[20-39],q[40-59],q[60+]")
    ap.add_argument("--levels", type=int, default=6)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--qlo", type=float, default=0.20)
    ap.add_argument("--qhi", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    labels = es.AGE_LABELS
    print(f"[setup] pops={args.pops}  scanning q{[labels[k] for k in args.kidx]}  "
          f"{args.levels} levels × {args.reps} seeds  q∈[{args.qlo},{args.qhi}]  R0 fixed\n")

    # One population for each population size + one stable baseline
    results = {}   # (n_pop, k) -> (sep_attack_kdim, sep_obs_kdim, sep_attack_all)
    for n_pop in args.pops:
        rng = np.random.default_rng(args.seed)
        age, hh, n_k = es.build_population(n_pop, rng)
        N_by_age = np.bincount(age, minlength=es.A)
        pop = (age, hh, n_k, N_by_age)
        base = es.sample_prior(rng, es.M_WALLINGA, N_by_age)
        base["psi_M"] = np.array([0.0, 0.0]); base["R0"] = 1.7
        base["beta_c"] = es.beta_c_for_target_R0(
            base["R0"], base["q"], base["alpha"], es.build_M_shape(base["psi_M"], es.M_WALLINGA), N_by_age)
        print(f"[pop N={len(age)}] population by age = {dict(zip(labels, N_by_age))}")
        for k in args.kidx:
            attk, obsv = scan_q(k, base, pop, es.M_WALLINGA, args.qlo, args.qhi,
                                args.levels, args.reps, args.seed + k * 131)
            results[(n_pop, k)] = (sep_dim(attk, k), sep_dim(obsv, k), sep_scalar(attk))
        print()

    # Comparison table
    print("=" * 74)
    print("separability (larger = signal exceeds noise = more identifiable). Check whether q of the older groups rises with the larger population")
    print("=" * 74)
    p0, p1 = args.pops[0], args.pops[-1]
    print(f"\n  {'q component':12s} | {'latent attack rate':>22s} | {'observed share (noisy)':>24s}")
    print(f"  {'':12s} | N={p0:<7d} N={p1:<7d} ratio | N={p0:<7d} N={p1:<7d} ratio")
    print("  " + "-" * 70)
    for k in args.kidx:
        a0, o0, _ = results[(p0, k)]
        a1, o1, _ = results[(p1, k)]
        print(f"  q[{labels[k]:8s}] | {a0:8.2f} {a1:8.2f} {a1/max(a0,1e-9):4.1f}x | "
              f"{o0:8.2f} {o1:8.2f} {o1/max(o0,1e-9):4.1f}x")
    print("\n[how to read] look at the latent attack column for q[40-59]/q[60+]:")
    print("  · if N from %d→%d clearly raises separability (>2x) and brings it into the identifiable range (>~3)," % (p0, p1))
    print("    a larger population helps -> worth generating the training data again with the larger population and retraining.")
    print("  · if it hardly changes or stays <~2, q of the older groups is a hard limit that a larger population cannot remove.")
    print("  · the observed column is usually far below the latent one (suppressed by reporting noise); this is the ceiling that the VAE really faces.")


if __name__ == "__main__":
    main()
