"""
Step 5: Simulation-Based Inference
simulate(θ) → x clean interface + draws from the prior + generation of (θ, x) training data in batches
================================================================
Wraps the simulator of step 3 + the observation model of step 4 in one function, draws θ from the prior anchored in the literature,
and produces (θ, x) pairs in batches, as the training set of the VAE / material for comparison with ABC.

Follows proposal §1, §3.2, §3.3.

θ (targets of inference + nuisance parameters):
  beta_c  transmission rate in the community (derived from the prior of R0)
  beta_h  transmission rate within households (derived from the prior of SAR)
  alpha   recovery rate (infectious period ~3 days)
  q       vector of susceptibility by age, reference group (0-5) fixed = 1
  psi_M   M shape parameter (1 dimension, strength of clustering within the same age; largest eigenvalue of M fixed at 1)
  rho     reporting rate (nuisance parameter)
  nb_size overdispersion (nuisance parameter)

x (data, fixed shape, ready for the network):
  incidence    : (T_fixed, A) reported cases per day by age
  hh_finalsize : vector of length 27, final-size distributions for household sizes 1..6 joined together

Depends on: sir_age_hh.py, observation_model.py in the same folder.
"""

import numpy as np
import matplotlib.pyplot as plt

from sir_age_hh import (
    build_population, beta_c_for_target_R0, beta_h_from_SAR, simulate,
    M_WALLINGA, AGE_LABELS,
)
from observation_model import observation_model

A = len(AGE_LABELS)                                 # number of age groups
HH_SIZES_FIXED = [1, 2, 3, 4, 5, 6]                 # fixed set of household sizes (keeps the length of x fixed)
DELAY_PMF = np.array([0.02, 0.10, 0.22, 0.26, 0.20, 0.12, 0.06, 0.02])
DELAY_PMF = DELAY_PMF / DELAY_PMF.sum()
T_FIXED = 180                                        # number of days of incidence, fixed


def build_M_shape(psi_M, M0):
    """1-dimensional shape parameter: strength of clustering within the same age (scales the diagonal); then the largest eigenvalue is normalized to 1.
    psi_M=0 -> shape of the reference matrix; M stays symmetric."""
    M = M0.copy().astype(float)
    np.fill_diagonal(M, np.diag(M0) * np.exp(psi_M))
    ev = np.max(np.abs(np.linalg.eigvals(M)))
    return M / ev


def sample_prior(rng, M0, N_by_age):
    """Draws one θ from the prior anchored in the literature."""
    R0 = rng.uniform(1.2, 2.3)                        # Boelle [37]
    SAR = rng.uniform(0.02, 0.19)                     # MoSAIC [33] ~ Navarra [32]
    infectious_period = rng.lognormal(np.log(3.0), 0.18)   # ~3 days (Boelle [37])
    alpha = 1.0 / infectious_period
    q = np.ones(A)
    q[1:] = np.exp(rng.normal(np.log(0.38), 0.25, A - 1))  # centered at 0.38 (Zhao [8])
    psi_M = rng.normal(0.0, 0.30)
    rho = np.exp(rng.uniform(np.log(0.005), np.log(0.05)))  # ~1% order of magnitude (Reed [39])
    nb_size = np.exp(rng.uniform(np.log(2.0), np.log(40.0)))

    M = build_M_shape(psi_M, M0)
    beta_c = beta_c_for_target_R0(R0, q, alpha, M, N_by_age)
    beta_h = beta_h_from_SAR(SAR, alpha)
    return dict(beta_c=beta_c, beta_h=beta_h, alpha=alpha, q=q, psi_M=psi_M,
                rho=rho, nb_size=nb_size, R0=R0, SAR=SAR)


def hh_finalsize_vector(ever_inf, hh, n_k):
    """From a dictionary to one row of numbers: the final-size distributions for household sizes 1..6, joined into a vector of fixed length (2+3+4+5+6+7=27)."""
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
    """Index in the hh_finalsize vector for households of the given size with exactly k_infected infections.
    Layout: size s takes (s+1) entries; start index = sum of the lengths of the earlier parts, sum_{s'<size}(s'+1).
      size1: idx 0-1 | size2: idx 2-4 | size3: idx 5-8 | size4: 9-13 | size5: 14-19 | size6: 20-26
    Example: hh_index(2, 2) -> part of size 2 starts at 2, plus 2 infections = 4 (size-2 household with both members infected)."""
    offset = sum(s + 1 for s in hh_sizes if s < size)
    return offset + k_infected


def simulate_theta(theta, pop, M0, rng, tau=0.25, t_max=180.0):
    """θ -> x. One clean interface: build the model -> two-layer simulation -> observation model -> pack the data x."""
    age, hh, n_k, N_by_age = pop
    M = build_M_shape(theta['psi_M'], M0)
    I0_idx = rng.choice(len(age), size=40, replace=False)

    t, new_inf_by_age, ever_inf = simulate(
        theta['beta_c'], theta['beta_h'], theta['q'], theta['alpha'], M,
        age, hh, n_k, N_by_age, I0_idx, tau=tau, t_max=t_max, rng=rng,
    )
    _, reported_daily = observation_model(
        new_inf_by_age, tau, theta['rho'], DELAY_PMF, theta['nb_size'], rng
    )

    incidence = np.zeros((T_FIXED, A))       
    nd = min(len(reported_daily), T_FIXED)
    incidence[:nd] = reported_daily[:nd]   # 180 days, newly reported cases per day, by age
    hh_vec = hh_finalsize_vector(ever_inf, hh, n_k)  # distribution of final infections by household size at the end of the epidemic
    return {'incidence': incidence, 'hh_finalsize': hh_vec} 

def generate_batch(n_samples, pop, M0, rng, verbose=True):
    """Generates (θ, x) in batches. Returns thetas (transmission parameters, list of dict), X_inc (curves of daily reports n,T,A), X_hh (distribution of final infections in households n,27)."""
    thetas, X_inc, X_hh = [], [], []
    for i in range(n_samples):
        theta = sample_prior(rng, M0, pop[3])
        x = simulate_theta(theta, pop, M0, rng)
        thetas.append(theta)
        X_inc.append(x['incidence'])
        X_hh.append(x['hh_finalsize'])
        if verbose and (i + 1) % 10 == 0:
            print(f"  generated {i+1}/{n_samples} ...")
    return thetas, np.array(X_inc), np.array(X_hh)


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(seed=11)

    # Fixed population structure (the household-size distribution is a fixed input, proposal §3.2); 20,000 people for speed in batches
    age, hh, n_k = build_population(20000, rng)
    N_by_age = np.bincount(age, minlength=A)
    pop = (age, hh, n_k, N_by_age)
    print(f"fixed population N={len(age)}, number of households K={len(n_k)}, mean household size={len(age)/len(n_k):.2f}")

    # Time of one run
    th = sample_prior(rng, M_WALLINGA, N_by_age)
    t0 = time.time()
    x = simulate_theta(th, pop, M_WALLINGA, rng)
    dt = time.time() - t0
    print(f"\none run of simulate(θ)->x takes ≈ {dt:.2f} s")
    print(f"  x['incidence'].shape = {x['incidence'].shape}")
    print(f"  x['hh_finalsize'].shape = {x['hh_finalsize'].shape}")
    print(f"  this θ: R0={th['R0']:.2f}, SAR={th['SAR']:.1%}, alpha={th['alpha']:.3f}, "
          f"q={np.round(th['q'],2)}, psi_M={th['psi_M']:.2f}, rho={th['rho']:.3f}")

    # Small batch as a demonstration
    n_demo = 40
    print(f"\ngenerating a batch of {n_demo} (θ, x) pairs (demonstration; real training needs thousands to hundreds of thousands, in parallel)...")
    t0 = time.time()
    thetas, X_inc, X_hh = generate_batch(n_demo, pop, M_WALLINGA, rng)
    print(f"done, total time {time.time()-t0:.1f} s")
    print(f"training tensors: X_inc {X_inc.shape}, X_hh {X_hh.shape}")

    np.savez("training_batch_demo.npz",
             X_inc=X_inc, X_hh=X_hh,
             R0=np.array([t['R0'] for t in thetas]),
             SAR=np.array([t['SAR'] for t in thetas]),
             beta_c=np.array([t['beta_c'] for t in thetas]),
             beta_h=np.array([t['beta_h'] for t in thetas]))
    print("training data saved as training_batch_demo.npz")

    # ---- Figure: range covered by the prior ----
    R0s = np.array([t['R0'] for t in thetas])
    SARs = np.array([t['SAR'] for t in thetas])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    inc_tot = X_inc.sum(axis=2)                       # (n, T) total reports per day for each sample
    norm = plt.Normalize(R0s.min(), R0s.max())
    cmap = plt.cm.viridis
    for i in range(n_demo):
        ax.plot(inc_tot[i], color=cmap(norm(R0s[i])), alpha=0.6, lw=1)
    ax.set_xlabel("day"); ax.set_ylabel("total reported cases / day")
    ax.set_title(f"{n_demo} simulated reported curves\ncolour = R0 (prior 1.2-2.3)")
    plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="R0")

    ax = axes[1]
    # share of size=2 households with both members infected vs SAR, should rise with SAR
    both2 = X_hh[:, hh_index(2, 2)]     # size-2 households with both members infected (index 4)
    ax.scatter(SARs * 100, both2 * 100, c=R0s, cmap=cmap, s=30)
    ax.set_xlabel("household SAR drawn from prior (%)")
    ax.set_ylabel("P(both infected | size-2 household) (%)")
    ax.set_title("Household clustering signal tracks SAR\n(this is what lets the net learn beta_h)")
    plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="R0")

    plt.rcParams["axes.unicode_minus"] = False
    plt.tight_layout()
    plt.savefig("training_batch_demo.png", dpi=130)
    print("figure saved as training_batch_demo.png")