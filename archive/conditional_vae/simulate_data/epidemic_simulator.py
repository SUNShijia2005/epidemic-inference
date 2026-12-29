"""
Stochastic SIR model with two layers (age + households), Poisson tau-leaping + observation model + prior + simulate(θ)→x
================================================================================
This file merges the content of three earlier files (sir_age_hh / observation_model / simulate_interface)
into one simulator module that follows proposal §1, §3.2, §3.3. It provides:

  1. Population        build_population
  2. Two-layer tau-leaping   simulate   (community layer M/βc/q + household layer βh/ψH)
  3. Observation model   observation_model   (reporting rate ρ, reporting delay, overdispersion)
  4. Prior               sample_prior        (anchored in the literature; draws all of ϑ + observation nuisance parameters)
  5. Clean interface     simulate_theta      (θ → x = {incidence, hh_finalsize})

================================================================================

  · ψH (contact structure within households): the risk of each susceptible household member is
        λ^hh = βh · i_k / (n_k - 1)**ψH
    ψH=1 → purely frequency-dependent (behavior of the old version);
    ψH=0 → purely density-dependent; continuous interpolation in between.
    ψH is identified from the distribution of household final sizes: near density dependence, large households are more often fully infected.
    This is the mechanism behind the statement "ψH is identified from the household final-size data" in the proposal,
    and it matches the discussion of the two mixing mechanisms within households in House-Keeling [1] / Barlow [3].

  · ψM (shape of the contact matrix by age): extended from 1 to 2 dimensions, closer to the proposal, which uses "a small set
    of parameters for the shape of the contact matrix, inferred together with its uncertainty" [7]:
        ψM = (ψM_assort, ψM_inter)
        ψM_assort : strength of clustering within the same age (scales the diagonal)
        ψM_inter  : strength of mixing across generations/ages (scales the elements far from the diagonal)
    The matrix stays symmetric and its largest eigenvalue is normalized to 1 (the scale is locked, see proposal §3.2
    on the collinearity between βc and the scale of M).

  · Reporting delay: changed from a fixed constant to a nuisance parameter that can be inferred. The delay follows a Gamma PMF
    whose mean delay_mean is drawn from the prior (proposal §3.2/§3.3 lists the delay as one of three
    observation nuisance parameters that are inferred and then marginalized).

  · R0 / SAR: still recorded, but clearly marked as diagnostic/derived quantities, not regression targets of the VAE
    (they correspond one-to-one to βc / βh and are fully collinear; use βc/βh as regression targets, see
     generate_training_data.py for the definitions of THETA_TARGETS_*).

[Sources of the values] M: Wallinga06 [6]; q: Zhao26 [8]; α: Boelle11 [37];
  community R0∈[1.2,2.3]: Boelle11 [37]; household SAR: MoSAIC [33] ~ Navarra [32];
  reporting rate ρ~1%: Reed11 [39]. Household-size distribution (illustrative; the final version uses UN [38]).
"""

import numpy as np


# ============================================================================
# Fixed inputs: age groups, reference contact matrix, population structure (proposal §3.2: the population is a fixed input)
# ============================================================================

AGE_LABELS = ["0-5", "6-12", "13-19", "20-39", "40-59", "60+"]
A = len(AGE_LABELS)

# a contacts b: average number of people of age group b met per day by one person of age group a (contact intensity; Wallinga [6])
M_WALLINGA = np.array([
    [169.14,  31.47,  17.76,  34.50,  15.83,  11.47],
    [ 31.47, 274.51,  32.31,  34.86,  20.61,  11.50],
    [ 17.76,  32.31, 224.25,  50.75,  37.52,  14.96],
    [ 34.50,  34.86,  50.75,  75.66,  49.45,  25.08],
    [ 15.83,  20.61,  37.52,  49.45,  61.26,  32.99],
    [ 11.47,  11.50,  14.96,  25.08,  32.99,  54.23],
])

ALPHA = 1.0 / 3.0                                    # mean infectious period 3 days (illustrative baseline)
TARGET_COMMUNITY_R0 = 1.5                            # baseline of the community R0 (Boelle [37])

AGE_PROP = np.array([0.06, 0.08, 0.09, 0.30, 0.27, 0.20])   # population share by age (illustrative)

# Household-size distribution (illustrative; the final version uses UN [38]). size 1..6
HH_SIZES_FIXED = [1, 2, 3, 4, 5, 6]
HH_SIZE_PROB = np.array([0.28, 0.34, 0.16, 0.13, 0.06, 0.03])

# x constants related to the shape
T_FIXED = 180                                        # number of days of incidence, fixed
HH_VEC_LEN = sum(s + 1 for s in HH_SIZES_FIXED)      # = 27


# ============================================================================
# 1. Community layer: conversion R0 ↔ βc (used to get βc from the prior of R0)
# ============================================================================

def compute_community_R0(beta_c, q, alpha, M, N):
    """Dominant eigenvalue of the next-generation matrix of the community layer."""
    Nf = N.astype(float)
    K = np.empty((A, A))
    for a in range(A):
        for b in range(A):
            K[a, b] = beta_c * q[a] * M[a, b] * (Nf[a] / Nf[b]) / alpha
    return np.max(np.abs(np.linalg.eigvals(K)))


def beta_c_for_target_R0(target, q, alpha, M, N):
    return target / compute_community_R0(1.0, q, alpha, M, N)


# ============================================================================
# 2. Household layer: conversion SAR ↔ βh
# ============================================================================

def beta_h_from_SAR(SAR, alpha):
    """n=2 household SAR = βh/(βh+α)  ->  βh = α·SAR/(1-SAR).
    Note: this conversion takes ψH=1 (frequency dependence; for n=2 the denominator (n-1)**ψH = 1) as the
    anchor scale of βh. ψH≠1 only changes how the risk depends on household size, not the definition of SAR for n=2."""
    return alpha * SAR / (1.0 - SAR)


# ============================================================================
# 3. Shape of the contact matrix by age M(ψM): 2-dimensional parameterization
# ============================================================================

def build_M_shape(psi_M, M0):
    """2-dimensional shape parameter ψM = (assort, inter):
        assort : strength of clustering within the same age: scales the diagonal   diag *= exp(assort)
        inter  : strength of mixing across ages: scales the off-diagonal elements   offdiag *= exp(inter * d_norm)
                 where d_norm is the distance between age blocks (the farther apart, the stronger the effect of inter)
    Then symmetrized, with the largest eigenvalue normalized to 1 (scale locked, proposal §3.2).
    ψM = (0, 0) → shape of the reference matrix."""
    assort, inter = float(psi_M[0]), float(psi_M[1])
    M = M0.copy().astype(float)

    # Matrix of distances between age blocks (|a-b|, normalized to 0..1)
    idx = np.arange(A)
    dist = np.abs(idx[:, None] - idx[None, :]) / (A - 1)   # diagonal=0, farthest=1

    # Off-diagonal: the larger the distance, the larger the effect of inter
    off_scale = np.exp(inter * dist)
    np.fill_diagonal(off_scale, 1.0)
    M = M * off_scale

    # Diagonal: clustering within the same age
    np.fill_diagonal(M, np.diag(M0) * np.exp(assort))

    # Symmetrize (contacts are reciprocal; proposal §3.2) + normalize the dominant eigenvalue to 1
    M = 0.5 * (M + M.T)
    ev = np.max(np.abs(np.linalg.eigvals(M)))
    return M / ev


# ============================================================================
# 4. Population
# ============================================================================

def build_population(target_N, rng):
    """Builds households and individuals. Returns age (age group of each individual), hh (household of each individual), n_k (size of each household).
    Ages within a household are assigned independently (a simplification; in a realistic model the ages in a household are correlated, e.g. parents and children)."""
    sizes, total = [], 0
    hh_sizes_arr = np.array(HH_SIZES_FIXED)
    while total < target_N:
        s = rng.choice(hh_sizes_arr, p=HH_SIZE_PROB)
        sizes.append(int(s)); total += int(s)
    n_k = np.array(sizes, dtype=np.int64)
    hh = np.repeat(np.arange(len(n_k)), n_k)
    N = len(hh)
    age = rng.choice(A, size=N, p=AGE_PROP)
    return age.astype(np.int64), hh.astype(np.int64), n_k


# ============================================================================
# 5. Simulator with two-layer Poisson tau-leaping
# ============================================================================

def _choose_per_group(cand_idx, groups, k_per_group, rng):
    """Chooses k_per_group candidates at random within each group (vectorized)."""
    if len(cand_idx) == 0:
        return np.empty(0, dtype=np.int64)
    u = rng.random(len(cand_idx))
    order = np.lexsort((u, groups))
    g_sorted = groups[order]
    pos = np.arange(len(cand_idx))
    change = np.concatenate(([True], g_sorted[1:] != g_sorted[:-1]))
    group_start = np.maximum.accumulate(np.where(change, pos, 0))
    rank_in_group = pos - group_start
    chosen = rank_in_group < k_per_group[g_sorted]
    return cand_idx[order][chosen]


def simulate(beta_c, beta_h, psi_H, q, alpha, M, age, hh, n_k, N_by_age,
             I0_idx, tau=0.25, t_max=220.0, rng=None):
    """Two-layer Poisson tau-leaping.

    Community layer: λ^comm_a = βc · q_a · Σ_b M_ab · I_b / N_b
    Household layer: λ^hh_k = βh · i_k / (n_k - 1)**ψH        ← ψH controls frequency ↔ density dependence

    Returns t, new_inf_by_age (new infections by age in each step), ever_infected (whether each individual was ever infected)."""
    if rng is None:
        rng = np.random.default_rng()
    N = len(age); K = len(n_k)
    n_steps = int(round(t_max / tau))

    st = np.zeros(N, dtype=np.int8)            # 0=S, 1=I, 2=R
    st[I0_idx] = 1
    ever_inf = np.zeros(N, dtype=bool)
    ever_inf[I0_idx] = True

    # Denominator of contacts within households (n_k-1)**ψH; households with n=1 have no such contacts
    nk_minus1 = np.maximum(n_k - 1, 1)
    hh_denom = np.power(nk_minus1.astype(float), psi_H)
    is_size1 = (n_k == 1)

    t = np.arange(n_steps + 1) * tau
    new_inf_by_age = np.zeros((n_steps + 1, A), dtype=np.int64)

    step = 0
    for step in range(1, n_steps + 1):
        S_mask = (st == 0); I_mask = (st == 1)
        S_idx = np.where(S_mask)[0]
        I_idx_start = np.where(I_mask)[0]
        if len(I_idx_start) == 0:
            break

        I_by_age = np.bincount(age[I_idx_start], minlength=A)
        i_k = np.bincount(hh[I_idx_start], minlength=K)

        # --- Route 1: infection in the community (by age group)---
        comm_haz = beta_c * q * (M @ (I_by_age / N_by_age))
        S_age = age[S_idx]
        S_a = np.bincount(S_age, minlength=A)
        mean_comm = comm_haz * S_a * tau
        n_comm = np.minimum(rng.poisson(mean_comm), S_a)
        new_comm_idx = _choose_per_group(S_idx, S_age, n_comm, rng)
        st[new_comm_idx] = 1
        ever_inf[new_comm_idx] = True

        # --- Route 2: infection within the household (among the remaining susceptibles, by household)---
        S_idx2 = np.where(st == 0)[0]
        hh_haz_k = np.where(is_size1, 0.0, beta_h * i_k / hh_denom)
        s_k_now = np.bincount(hh[S_idx2], minlength=K)
        mean_hh = hh_haz_k * s_k_now * tau
        n_hh = np.minimum(rng.poisson(mean_hh), s_k_now)
        new_hh_idx = _choose_per_group(S_idx2, hh[S_idx2], n_hh, rng)
        st[new_hh_idx] = 1
        ever_inf[new_hh_idx] = True

        # Record the new infections of this step (both routes together, by age)
        all_new = np.concatenate([new_comm_idx, new_hh_idx])
        if len(all_new):
            new_inf_by_age[step] = np.bincount(age[all_new], minlength=A)

        # --- Recovery: drawn only from those already infected at the start of the step ---
        mean_rec = alpha * len(I_idx_start) * tau
        n_rec = min(rng.poisson(mean_rec), len(I_idx_start))
        if n_rec > 0:
            rec_idx = rng.choice(I_idx_start, size=n_rec, replace=False)
            st[rec_idx] = 2

    return t[:step + 1], new_inf_by_age[:step + 1], ever_inf


# ============================================================================
# 6. Observation model: latent infections → reported cases (reporting rate ρ, delay, overdispersion)
# ============================================================================

def _to_daily(new_inf_by_age, tau):
    """New infections per step (tau) → new infections per day. Returns (n_days, A)."""
    spd = int(round(1.0 / tau))
    rec = new_inf_by_age[1:]
    n_full = (len(rec) // spd) * spd
    return rec[:n_full].reshape(-1, spd, rec.shape[1]).sum(axis=1)


def gamma_delay_pmf(delay_mean, length=15, shape=2.0):
    """Parameterizes the reporting delay as a discrete Gamma PMF (mean = delay_mean).
    The delay is one of the observation nuisance parameters that the proposal infers, so its mean is drawn from the prior."""
    scale = max(delay_mean, 1e-6) / shape
    xs = np.arange(length)
    # The discrete PMF comes from differences of the Gamma CDF (a simple numerical approximation, which avoids a dependency on scipy)
    from math import gamma as _gammafn
    # Unnormalized values of the Gamma pdf, then normalized to a PMF
    pdf = np.where(xs > 0,
                   (xs ** (shape - 1)) * np.exp(-xs / scale), 0.0)
    if pdf.sum() == 0:
        pdf[0] = 1.0
    return pdf / pdf.sum()


def _nb_sample(mean, size, rng):
    """Negative binomial draws: mean=mean, variance=mean+mean^2/size. The smaller size, the larger the dispersion."""
    mean = np.asarray(mean, dtype=float)
    out = np.zeros(mean.shape, dtype=np.int64)
    pos = mean > 0
    p = size / (size + mean[pos])
    out[pos] = rng.negative_binomial(size, p)
    return out


def observation_model(new_inf_by_age, tau, rho, delay_pmf, nb_size, rng):
    """Latent infections per step → reported cases per day (by age).
    Returns true_daily, reported_daily, both (n_days, A)."""
    true_daily = _to_daily(new_inf_by_age, tau)
    n_days, A_ = true_daily.shape

    delayed = np.zeros_like(true_daily, dtype=float)
    for a in range(A_):
        delayed[:, a] = np.convolve(true_daily[:, a], delay_pmf)[:n_days]

    expected_reported = rho * delayed
    reported_daily = np.zeros_like(true_daily, dtype=np.int64)
    for a in range(A_):
        reported_daily[:, a] = _nb_sample(expected_reported[:, a], nb_size, rng)
    return true_daily, reported_daily


# ============================================================================
# 7. Prior π(ϑ): draws all of ϑ = (q, α, βc, βh, ψM, ψH) + observation nuisance (ρ, delay, nb)
# ============================================================================

def sample_prior(rng, M0, N_by_age):
    """Draws one θ from the prior anchored in the literature. Returns a dict with:
      targets of inference   : beta_c, beta_h, alpha, q(A,), psi_M(2,), psi_H
      observation nuisance: rho, delay_mean, nb_size
      derived/diagnostic  : R0, SAR   (one-to-one with βc/βh, not regression targets)
    """
    # --- Community layer ---
    R0 = rng.uniform(1.2, 2.3)                              # Boelle [37]
    q = np.ones(A)
    q[1:] = np.exp(rng.normal(np.log(0.38), 0.25, A - 1))  # centered at 0.38 (Zhao [8])
    infectious_period = rng.lognormal(np.log(3.0), 0.18)   # ~3 days (Boelle [37])
    alpha = 1.0 / infectious_period
    psi_M = np.array([rng.normal(0.0, 0.30),               # assort (clustering within the same age)
                      rng.normal(0.0, 0.30)])              # inter (mixing across ages)
    M = build_M_shape(psi_M, M0)
    beta_c = beta_c_for_target_R0(R0, q, alpha, M, N_by_age)

    # --- Household layer ---
    SAR = rng.uniform(0.02, 0.19)                          # MoSAIC [33] ~ Navarra [32]
    beta_h = beta_h_from_SAR(SAR, alpha)
    psi_H = rng.uniform(0.0, 1.5)                          # 0=density dependence, 1=frequency dependence, >1 steeper

    # --- Observation nuisance parameters (proposal §3.2: all three are inferred and then marginalized)---
    rho = np.exp(rng.uniform(np.log(0.005), np.log(0.05)))   # ~1% order of magnitude (Reed [39])
    delay_mean = rng.uniform(2.0, 6.0)                       # reporting delay of a few days (weakly informative)
    nb_size = np.exp(rng.uniform(np.log(2.0), np.log(40.0))) # overdispersion (from Poisson-like to clearly overdispersed)

    return dict(
        # targets of inference ϑ
        beta_c=beta_c, beta_h=beta_h, alpha=alpha, q=q, psi_M=psi_M, psi_H=psi_H,
        # observation nuisance
        rho=rho, delay_mean=delay_mean, nb_size=nb_size,
        # Derived/diagnostic quantities (not regression targets)
        R0=R0, SAR=SAR,
    )


# ============================================================================
# 8. Clean interface simulate_theta: θ → x = {incidence, hh_finalsize}
# ============================================================================

def hh_finalsize_vector(ever_inf, hh, n_k):
    """Final-size distributions for household sizes 1..6, joined into one vector of fixed length (27)."""
    inf_per_hh = np.bincount(hh[ever_inf], minlength=len(n_k))
    parts = []
    for size in HH_SIZES_FIXED:
        mask = (n_k == size)
        if mask.sum() == 0:
            counts = np.zeros(size + 1)
        else:
            counts = np.bincount(inf_per_hh[mask], minlength=size + 1)[:size + 1].astype(float)
            counts = counts / counts.sum()
        parts.append(counts)
    return np.concatenate(parts)


def hh_index(size, k_infected, hh_sizes=HH_SIZES_FIXED):
    """Index in the hh_finalsize vector for households of the given size with exactly k_infected infections."""
    offset = sum(s + 1 for s in hh_sizes if s < size)
    return offset + k_infected


def simulate_theta(theta, pop, M0, rng, tau=0.25, t_max=180.0):
    """θ → x. Build the model → two-layer simulation → observation model → pack x."""
    age, hh, n_k, N_by_age = pop
    M = build_M_shape(theta['psi_M'], M0)
    I0_idx = rng.choice(len(age), size=40, replace=False)

    t, new_inf_by_age, ever_inf = simulate(
        theta['beta_c'], theta['beta_h'], theta['psi_H'], theta['q'],
        theta['alpha'], M, age, hh, n_k, N_by_age, I0_idx,
        tau=tau, t_max=t_max, rng=rng,
    )

    delay_pmf = gamma_delay_pmf(theta['delay_mean'])
    _, reported_daily = observation_model(
        new_inf_by_age, tau, theta['rho'], delay_pmf, theta['nb_size'], rng
    )

    incidence = np.zeros((T_FIXED, A))
    nd = min(len(reported_daily), T_FIXED)
    incidence[:nd] = reported_daily[:nd]
    hh_vec = hh_finalsize_vector(ever_inf, hh, n_k)
    return {'incidence': incidence, 'hh_finalsize': hh_vec}


# ============================================================================
# Self-test: run one θ and print the shapes and key values
# ============================================================================
if __name__ == "__main__":
    import time
    rng = np.random.default_rng(seed=11)

    age, hh, n_k = build_population(20000, rng)
    N_by_age = np.bincount(age, minlength=A)
    pop = (age, hh, n_k, N_by_age)
    print(f"fixed population N={len(age)}, number of households K={len(n_k)}, mean household size={len(age)/len(n_k):.2f}")

    th = sample_prior(rng, M_WALLINGA, N_by_age)
    print("\ndrawn θ (targets of inference + nuisance):")
    print(f"  ϑ: R0={th['R0']:.2f}  SAR={th['SAR']:.1%}  alpha={th['alpha']:.3f}")
    print(f"     beta_c={th['beta_c']:.5f}  beta_h={th['beta_h']:.4f}")
    print(f"     q={np.round(th['q'],2)}")
    print(f"     psi_M={np.round(th['psi_M'],3)} (assort, inter)   psi_H={th['psi_H']:.3f}")
    print(f"  nuisance: rho={th['rho']:.4f}  delay_mean={th['delay_mean']:.2f}d  nb_size={th['nb_size']:.1f}")

    t0 = time.time()
    x = simulate_theta(th, pop, M_WALLINGA, rng)
    print(f"\none run of simulate(θ)->x takes ≈ {time.time()-t0:.2f}s")
    print(f"  x['incidence'].shape    = {x['incidence'].shape}  (T_FIXED={T_FIXED}, A={A})")
    print(f"  x['hh_finalsize'].shape = {x['hh_finalsize'].shape}  (HH_VEC_LEN={HH_VEC_LEN})")
    print(f"  total reported cases = {int(x['incidence'].sum())}")
