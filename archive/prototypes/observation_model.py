"""
Step 4, observation model: turns true infections into the reported cases that surveillance sees
true infections (seen by nobody) → convolution with the delay (shifted later) → times rho (cut to about 1%) 
→ negative binomial draw (becomes a fluctuating integer) → reported cases (the data that health authorities really receive)
=====================================================
Follows the second half of proposal §3.2. After the simulator has produced latent infections, an explicit observation process is applied:
  (1) reporting rate rho   : each true infection is reported only with some probability (about 1% for influenza, Reed et al. [39]).
  (2) reporting delay      : a few days pass between infection and report (convolution with a delay distribution).
  (3) overdispersion       : the variance of the reports is larger than Poisson, described by a negative binomial distribution (NegBinomial).

In the main study these three are nuisance parameters, inferred together with theta and then marginalized out
(proposal §3.4 / §3.2). Here the mechanism is implemented first to see what it does.

[Sources of the values]
- Reporting rate rho: Reed et al. [39] estimate about 79 infections for each reported case (90% interval 47–148),
  i.e. rho ~ 1/79 ≈ 1.3%. This file uses that order of magnitude.
- Delay and overdispersion: the proposal gives them weakly informative priors (the delay is the usual lag of a few days in influenza surveillance;
  the overdispersion goes from nearly Poisson to clearly overdispersed). This file uses illustrative values and says so.

Depends on sir_age_hh.py in the same folder (this file imports the simulator from it).
"""

import numpy as np
import matplotlib.pyplot as plt

from sir_age_hh import (
    build_population, beta_c_for_target_R0, beta_h_from_SAR, simulate,
    Q_ZHAO, ALPHA, M_WALLINGA, AGE_LABELS,
    TARGET_COMMUNITY_R0,
)


def to_daily(new_inf_by_age, tau):
    """Sums the new infections per step (tau=0.25) to new infections per day. Returns (n_days, A)."""
    spd = int(round(1.0 / tau))                 # steps per day
    rec = new_inf_by_age[1:]                     # drop t=0
    n_full = (len(rec) // spd) * spd
    daily = rec[:n_full].reshape(-1, spd, rec.shape[1]).sum(axis=1)
    return daily


def nb_sample(mean, size, rng):
    """Negative binomial draws with the given mean and dispersion parameter size. Smaller size = more dispersion; size->inf approaches Poisson.
    NegBinomial mean = mean, variance = mean + mean^2/size.
    Turns the expected value into a random integer that fluctuates more"""
    mean = np.asarray(mean, dtype=float)
    out = np.zeros(mean.shape, dtype=np.int64)
    pos = mean > 0
    p = size / (size + mean[pos])               # to the (n=size, p) parameterization of numpy
    out[pos] = rng.negative_binomial(size, p)
    return out


def observation_model(new_inf_by_age, tau, rho, delay_pmf, nb_size, rng):
    """Latent infections per step -> reported cases per day (by age).
    Returns true_daily, reported_daily, both of shape (n_days, A)."""
    true_daily = to_daily(new_inf_by_age, tau)           # true infections per day
    n_days, A = true_daily.shape

    # (2) delay: convolve the true infections per day with the delay distribution to get the expected series by day of report
    delayed = np.zeros_like(true_daily, dtype=float)
    for a in range(A):
        conv = np.convolve(true_daily[:, a], delay_pmf)[:n_days]
        delayed[:, a] = conv

    # (1)+(3) reporting rate and overdispersion: expected reports = rho * delayed, actual reports ~ NegBinomial
    expected_reported = rho * delayed
    reported_daily = np.zeros_like(true_daily, dtype=np.int64)
    for a in range(A):
        reported_daily[:, a] = nb_sample(expected_reported[:, a], nb_size, rng)

    return true_daily, reported_daily


if __name__ == "__main__":
    rng = np.random.default_rng(seed=7)

    # ---- First run the two-layer simulator of step 3 to get the latent infections ----
    age, hh, n_k = build_population(50000, rng)
    N_by_age = np.bincount(age, minlength=len(AGE_LABELS))
    beta_c = beta_c_for_target_R0(TARGET_COMMUNITY_R0, Q_ZHAO, ALPHA, M_WALLINGA, N_by_age)
    beta_h = beta_h_from_SAR(0.15, ALPHA)
    I0_idx = rng.choice(len(age), size=40, replace=False)
    tau = 0.25
    t, new_inf_by_age, ever_inf = simulate(
        beta_c, beta_h, Q_ZHAO, ALPHA, M_WALLINGA, age, hh, n_k, N_by_age,
        I0_idx, tau=tau, t_max=220, rng=rng,
    )

    # ---- Parameters of the observation model ----
    rho = 1.0 / 79.0                                     # reporting rate (Reed [39])
    # Delay distribution (illustrative): PMF of the days from infection to report, mean about 3 days
    delay_pmf = np.array([0.02, 0.10, 0.22, 0.26, 0.20, 0.12, 0.06, 0.02])
    delay_pmf = delay_pmf / delay_pmf.sum()
    nb_size = 5.0                                        # overdispersion (illustrative; smaller = more dispersed)

    true_daily, reported_daily = observation_model(
        new_inf_by_age, tau, rho, delay_pmf, nb_size, rng
    )

    true_total = true_daily.sum(axis=1)
    reported_total = reported_daily.sum(axis=1)
    days = np.arange(len(true_total))

    print(f"reporting rate rho = {rho:.4f}  (1/79, Reed [39])")
    print(f"mean of the delay distribution = {(np.arange(len(delay_pmf))*delay_pmf).sum():.2f} days")
    print(f"overdispersion nb_size = {nb_size} (variance = mean + mean^2/{nb_size:.0f})")
    print(f"\ntrue total infections = {true_total.sum()}")
    print(f"total reported cases = {reported_total.sum()}  (share of the true number: {reported_total.sum()/true_total.sum()*100:.1f}%)")
    print(f"true peak on day {true_total.argmax()}, peak of the reports on day {reported_total.argmax()} (the delay shifts it to the right)")

    # ---- Figure: true vs reported ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(days, true_total, color="#999999", lw=2, label="true infections (latent)")
    ax2 = ax.twinx()
    ax2.bar(days, reported_total, color="#d95f0e", alpha=0.6, label="reported cases")
    ax.set_xlabel("day"); ax.set_ylabel("true infections / day", color="#666666")
    ax2.set_ylabel("reported cases / day", color="#d95f0e")
    ax.set_title("Latent infections vs observed reports (total)\nunder-reported, delayed, overdispersed")
    ax.legend(loc="upper left"); ax2.legend(loc="upper right")

    ax = axes[1]
    colors = ["#1f78b4", "#33a02c", "#ff7f00", "#6a3d9a", "#e31a1c", "#666666"]
    for a, lab in enumerate(AGE_LABELS):
        ax.plot(days, reported_daily[:, a], color=colors[a], label=lab, lw=1)
    ax.set_xlabel("day"); ax.set_ylabel("reported cases / day")
    ax.set_title("Observed reports by age\n(this noisy, sparse series is the real data x)")
    ax.legend(title="age", fontsize=8)

    plt.rcParams["axes.unicode_minus"] = False
    plt.tight_layout()
    plt.savefig("observation_demo.png", dpi=130)
    print("\nfigure saved as observation_demo.png")
