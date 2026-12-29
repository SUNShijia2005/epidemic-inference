"""
Step 3: two layers (age + households), Poisson tau-leaping, stochastic SIR
==========================================================
Adds the household layer on top of step 2 (age). Follows proposal §1, §3.2.

[Two routes of infection] (three events in proposal §1: infection in the community, infection within the household, recovery)
  Total risk of infection of individual j (age a, household k) = community + household:
    community:  lambda^comm_a = beta_c * q_a * sum_b M_ab * I_b / N_b      (as in step 2)
    household:  lambda^hh_k   = beta_h * i_k / (n_k - 1)                   (Barlow [3])
  where i_k is the number of infections in household k, n_k its size, and n_k-1 the number of possible contacts within it.
  Households with n_k = 1 have no contacts within the household, so their household risk = 0.

[Method] Poisson tau-leaping (proposal §3.2) with a small τ=0.25.
  In each step the community infections (by age group), the household infections (by household), and the recoveries are Poisson draws.
  Community infections are applied first, household infections then to the remaining susceptibles, so nobody is infected twice by both routes.
  Recoveries are drawn only from those already infected at the start of the step; new infections do not recover in the same step.

[Anchor of beta_h] Household secondary attack rate (SAR).
  With an exponential infectious period, the probability that 1 primary case in an n=2 household infects the only contact
  SAR = beta_h / (beta_h + alpha)  =>  beta_h = alpha * SAR / (1 - SAR).
  This file uses SAR=0.15 (Martínez-Baz et al., Navarra [32], 14–19%);
  at the other end, MoSAIC [33] gives about 2.3–7.6% (a smaller beta_h).

[Sources of the values] (as before) M: Wallinga06 [6]; q: Zhao26 [8]; alpha: Boelle11 [37];
  target community R0=1.5: Boelle11 [37].
[Illustrative values] household-size distribution (the final version uses UN household data [38]); ages are assigned independently within households
  (a realistic model would correlate the ages in a household, e.g. parents and children; simplified here and stated as such).
"""

import numpy as np
import matplotlib.pyplot as plt


AGE_LABELS = ["0-5", "6-12", "13-19", "20-39", "40-59", "60+"]

# a contacts b: average number of people of age group b met per day by one person of age group a [contact intensity]
M_WALLINGA = np.array([
    [169.14,  31.47,  17.76,  34.50,  15.83,  11.47],
    [ 31.47, 274.51,  32.31,  34.86,  20.61,  11.50],
    [ 17.76,  32.31, 224.25,  50.75,  37.52,  14.96],
    [ 34.50,  34.86,  50.75,  75.66,  49.45,  25.08],
    [ 15.83,  20.61,  37.52,  49.45,  61.26,  32.99],
    [ 11.47,  11.50,  14.96,  25.08,  32.99,  54.23],
])
Q_ZHAO = np.array([1.0, 0.38, 0.38, 0.38, 0.38, 0.38]) # susceptibility of each age group
ALPHA = 1.0 / 3.0 # mean infectious period 3 days
TARGET_COMMUNITY_R0 = 1.5

# Age shares (illustrative; used to assign ages to individuals)
AGE_PROP = np.array([0.06, 0.08, 0.09, 0.30, 0.27, 0.20]) # share of each age group in the population

# Household-size distribution (illustrative; the final version uses UN [38]). size 1..6
HH_SIZES = np.array([1, 2, 3, 4, 5, 6])
HH_SIZE_PROB = np.array([0.28, 0.34, 0.16, 0.13, 0.06, 0.03])


def compute_community_R0(beta_c, q, alpha, M, N):
    A = len(q); Nf = N.astype(float); K = np.empty((A, A))
    for a in range(A):
        for b in range(A):
            K[a, b] = beta_c * q[a] * M[a, b] * (Nf[a] / Nf[b]) / alpha
    return np.max(np.abs(np.linalg.eigvals(K)))


def beta_c_for_target_R0(target, q, alpha, M, N):
    return target / compute_community_R0(1.0, q, alpha, M, N)


def beta_h_from_SAR(SAR, alpha):
    """n=2 household SAR = beta_h/(beta_h+alpha) -> beta_h = alpha*SAR/(1-SAR)."""
    return alpha * SAR / (1.0 - SAR)


def build_population(target_N, rng):
    """Builds households and individuals. Returns age (age group of each individual), hh (household of each individual), n_k (size of each household). Ages within a household are completely random [could be improved]"""
    sizes = []
    total = 0
    while total < target_N:
        s = rng.choice(HH_SIZES, p=HH_SIZE_PROB)
        sizes.append(int(s)); total += int(s)
    n_k = np.array(sizes, dtype=np.int64)
    K = len(n_k)
    hh = np.repeat(np.arange(K), n_k)                       # household of each individual
    N = len(hh)
    age = rng.choice(len(AGE_LABELS), size=N, p=AGE_PROP)   # age group of each individual (assigned independently)
    return age.astype(np.int64), hh.astype(np.int64), n_k   # age(age group of each person), hh(household of each person), n_k(size of each household)


def choose_per_group(cand_idx, groups, k_per_group, rng):
    """Chooses k_per_group candidates at random within each group (vectorized). Returns the indices of the chosen individuals."""
    # Change the state (to infected), update the history (mark as ever infected), add to the statistics (new infections in this step)
    if len(cand_idx) == 0:
        return np.empty(0, dtype=np.int64)
    u = rng.random(len(cand_idx))
    order = np.lexsort((u, groups))            # sort by group, then by a random key
    g_sorted = groups[order]
    pos = np.arange(len(cand_idx))
    change = np.concatenate(([True], g_sorted[1:] != g_sorted[:-1]))
    group_start = np.maximum.accumulate(np.where(change, pos, 0))
    rank_in_group = pos - group_start          # rank within the group 0,1,2,...
    chosen = rank_in_group < k_per_group[g_sorted]
    return cand_idx[order][chosen]


def simulate(beta_c, beta_h, q, alpha, M, age, hh, n_k, N_by_age,
             I0_idx, tau=0.25, t_max=220.0, rng=None):
    """Two-layer Poisson tau-leaping. Returns t, new_inf_by_age (new infections by age in each step), ever_infected (whether each individual was ever infected)."""
    if rng is None:
        rng = np.random.default_rng()
    N = len(age); K = len(n_k)
    A = len(N_by_age)
    n_steps = int(round(t_max / tau)) # total number of steps

    st = np.zeros(N, dtype=np.int8)            # current state of each person: 0=S, 1=I, 2=R
    st[I0_idx] = 1                             # initial infections
    ever_inf = np.zeros(N, dtype=bool)         #"ever infected" history
    ever_inf[I0_idx] = True

    nk_minus1 = np.maximum(n_k - 1, 1)         # avoids division by zero for n=1 (for n=1 the household risk is set to 0)
    is_size1 = (n_k == 1)

    t = np.arange(n_steps + 1) * tau
    new_inf_by_age = np.zeros((n_steps + 1, A), dtype=np.int64) # rows: time points, columns: age groups

    for step in range(1, n_steps + 1):
        S_mask = (st == 0); I_mask = (st == 1)
        S_idx = np.where(S_mask)[0]
        I_idx_start = np.where(I_mask)[0]
        if len(I_idx_start) == 0:
            break                              # end of the epidemic

        # Infections overall and by household at the start of this step (tau-leaping: rates are treated as constant within τ), i.e. "current infections by age group and by household"
        I_by_age = np.bincount(age[I_idx_start], minlength=A)
        i_k = np.bincount(hh[I_idx_start], minlength=K)

        # --- Route 1: infection in the community (by age group)---
        comm_haz = beta_c * q * (M @ (I_by_age / N_by_age))   # community risk of each susceptible (length A)
        S_age = age[S_idx]
        S_a = np.bincount(S_age, minlength=A)                  # current susceptibles by age
        mean_comm = comm_haz * S_a * tau                       # expected new community infections by age
        n_comm = np.minimum(rng.poisson(mean_comm), S_a)       # new community infections by age
        new_comm_idx = choose_per_group(S_idx, S_age, n_comm, rng)

        # Apply the community infections: mark these individuals as infected and add them to the history
        st[new_comm_idx] = 1
        ever_inf[new_comm_idx] = True

        # --- Route 2: infection within the household (among the remaining susceptibles, by household)---
        S_mask2 = (st == 0)
        S_idx2 = np.where(S_mask2)[0]
        hh_haz_k = np.where(is_size1, 0.0, beta_h * i_k / nk_minus1)  # household risk of each susceptible (length K)
        s_k_now = np.bincount(hh[S_idx2], minlength=K)               # remaining susceptibles (by household)
        mean_hh = hh_haz_k * s_k_now * tau
        n_hh = np.minimum(rng.poisson(mean_hh), s_k_now)            # new infections in each household
        new_hh_idx = choose_per_group(S_idx2, hh[S_idx2], n_hh, rng)

        st[new_hh_idx] = 1
        ever_inf[new_hh_idx] = True

        # Record the new infections of this step (both routes together, by age) = the observed incidence
        all_new = np.concatenate([new_comm_idx, new_hh_idx])
        if len(all_new):
            new_inf_by_age[step] = np.bincount(age[all_new], minlength=A)

        # --- Recovery: drawn only from those already infected at the start of the step, number from a Poisson distribution---
        mean_rec = alpha * len(I_idx_start) * tau
        n_rec = min(rng.poisson(mean_rec), len(I_idx_start))
        if n_rec > 0:
            rec_idx = rng.choice(I_idx_start, size=n_rec, replace=False)
            st[rec_idx] = 2

    return t[:step + 1], new_inf_by_age[:step + 1], ever_inf


def household_final_size_distribution(ever_inf, hh, n_k):
    """Distribution of the final number of infections for each household size. Returns dict: size -> probability vector (0..size)."""
    inf_per_hh = np.bincount(hh[ever_inf], minlength=len(n_k))   # final number of infections in each household
    dist = {}
    for size in sorted(set(n_k.tolist())): # separate count for each household size
        mask = (n_k == size)
        counts = np.bincount(inf_per_hh[mask], minlength=size + 1)[:size + 1]
        dist[size] = counts / counts.sum()
    return dist


if __name__ == "__main__":
    rng = np.random.default_rng(seed=7)

    age, hh, n_k = build_population(50000, rng)
    N = len(age); K = len(n_k)
    N_by_age = np.bincount(age, minlength=len(AGE_LABELS))

    beta_c = beta_c_for_target_R0(TARGET_COMMUNITY_R0, Q_ZHAO, ALPHA, M_WALLINGA, N_by_age)
    SAR_target = 0.15
    beta_h = beta_h_from_SAR(SAR_target, ALPHA)

    print(f"population N={N}, number of households K={K}, mean household size={N/K:.2f}")
    print(f"method = two-layer Poisson tau-leaping (follows proposal §3.2), tau=0.25")
    print(f"community R0 = {compute_community_R0(beta_c, Q_ZHAO, ALPHA, M_WALLINGA, N_by_age):.3f}  (beta_c={beta_c:.5f})")
    print(f"beta_h = {beta_h:.4f}  (anchored at the n=2 household SAR={SAR_target:.0%}, Navarra [32])")

    # Seed about 40 initial infections in proportion to the population
    I0_idx = rng.choice(N, size=40, replace=False)

    t, new_inf_by_age, ever_inf = simulate(
        beta_c, beta_h, Q_ZHAO, ALPHA, M_WALLINGA, age, hh, n_k, N_by_age,
        I0_idx, tau=0.25, t_max=220, rng=rng,
    )

    # Final attack rate by age
    final_inf_by_age = np.array([ever_inf[age == a].sum() for a in range(len(AGE_LABELS))])
    print("\nfinal attack rate by age group:")
    for a, lab in enumerate(AGE_LABELS):
        print(f"  {lab:>6}: {final_inf_by_age[a]/N_by_age[a]*100:5.1f}%")

    # Household final-size distribution
    dist = household_final_size_distribution(ever_inf, hh, n_k)
    print("\nhousehold final-size distribution (share of final numbers of infections for each household size):")
    for size, pv in dist.items():
        s = "  ".join(f"{j}:{pv[j]*100:4.1f}%" for j in range(len(pv)))
        print(f"  size {size}: {s}")

    # ---- Figure: left = incidence by age; right = household final-size distribution ----
    colors = ["#1f78b4", "#33a02c", "#ff7f00", "#6a3d9a", "#e31a1c", "#666666"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for a, lab in enumerate(AGE_LABELS):
        ax.plot(t, new_inf_by_age[:, a], color=colors[a], label=lab)
    ax.set_xlabel("time (days)"); ax.set_ylabel("new infections per step")
    ax.set_title("Community incidence by age (data component 1)\ntwo-layer Poisson tau-leap")
    ax.legend(title="age", fontsize=8)

    ax = axes[1]
    sizes = sorted(dist.keys())
    width = 0.8 / max(len(sizes), 1)
    for si, size in enumerate(sizes):
        pv = dist[size]
        xs = np.arange(len(pv)) + (si - len(sizes)/2) * width
        ax.bar(xs, pv, width=width, label=f"size {size}")
    ax.set_xlabel("number ever infected in household")
    ax.set_ylabel("probability")
    ax.set_title("Household final-size distribution (data component 2)\n*the key info that resolves identifiability*")
    ax.legend(fontsize=8, ncol=2)

    plt.rcParams["axes.unicode_minus"] = False
    plt.tight_layout()
    plt.savefig("sir_age_hh_demo.png", dpi=130)
    print("\nfigure saved as sir_age_hh_demo.png")
