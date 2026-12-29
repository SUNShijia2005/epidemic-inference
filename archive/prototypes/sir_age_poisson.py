"""
Step 2: adds the age structure, age-structured Poisson tau-leaping, stochastic SIR
================================================================

[Improvements that do not depend on the method and are kept]
- S/I/R and the population use int64 (discrete stochastic model).
- Initial infections are seeded in proportion to the population, so that small age groups do not start with a prevalence that is too high.
- FOI stays frequency-dependent (divided by N_b), as is usual in socialmixr/SOCRATES.

[Sources of the values]
- Contact matrix M: Wallinga, Teunis & Kretzschmar (2006) [reference 6 of the proposal],
  Appendix Table 2, Utrecht 1986, reciprocity-corrected (symmetric).
- Susceptibility q: Zhao et al. (2026) [reference 8 of the proposal], <5 years=1.0, others=0.38.
- Recovery rate alpha: Boëlle et al. (2011) [reference 37 of the proposal], infectious period ~3 days -> alpha=1/3.
- Target R0: median about 1.5 in Boëlle [37]; supported by R0=1.73 for influenza in Wallinga [6].
- N_BY_AGE: illustrative (the final version uses census + UN data [38]).
"""

import numpy as np
import matplotlib.pyplot as plt


AGE_LABELS = ["0-5", "6-12", "13-19", "20-39", "40-59", "60+"]

M_WALLINGA = np.array([
    [169.14,  31.47,  17.76,  34.50,  15.83,  11.47],
    [ 31.47, 274.51,  32.31,  34.86,  20.61,  11.50],
    [ 17.76,  32.31, 224.25,  50.75,  37.52,  14.96],
    [ 34.50,  34.86,  50.75,  75.66,  49.45,  25.08],
    [ 15.83,  20.61,  37.52,  49.45,  61.26,  32.99],
    [ 11.47,  11.50,  14.96,  25.08,  32.99,  54.23],
])

Q_ZHAO = np.array([1.0, 0.38, 0.38, 0.38, 0.38, 0.38])
ALPHA = 1.0 / 3.0
TARGET_R0 = 1.5
N_BY_AGE = np.array([6000, 8000, 9000, 30000, 27000, 20000], dtype=np.int64)


def compute_R0(beta_c, q, alpha, M, N):
    """R0 = largest eigenvalue of K. K[a,b] = beta_c*q[a]*M[a,b]*(N[a]/N[b])/alpha."""
    A = len(q)
    Nf = N.astype(float)
    K = np.empty((A, A))
    for a in range(A):
        for b in range(A):
            K[a, b] = beta_c * q[a] * M[a, b] * (Nf[a] / Nf[b]) / alpha
    return np.max(np.abs(np.linalg.eigvals(K)))


def beta_c_for_target_R0(target_R0, q, alpha, M, N):
    return target_R0 / compute_R0(1.0, q, alpha, M, N)


def seed_proportional(total_seed, N_by_age, rng):
    """Allocates the initial infections in proportion to the population (integers, sum=total_seed) with the largest-remainder method."""
    frac = total_seed * N_by_age / N_by_age.sum()
    base = np.floor(frac).astype(np.int64)
    remainder = int(total_seed - base.sum())
    order = np.argsort(-(frac - base))
    base[order[:remainder]] += 1
    return base


def tau_leap_sir_age(beta_c, q, alpha, M, N_by_age, I0_by_age,
                     tau=0.25, t_max=200.0, rng=None):
    """Stochastic SIR with age structure, Poisson tau-leaping (as specified in the proposal).
    S/I/R/new_inf have shape (n_steps+1, A), dtype int64."""
    if rng is None:
        rng = np.random.default_rng()

    A = len(N_by_age)
    n_steps = int(round(t_max / tau))

    S = np.zeros((n_steps + 1, A), dtype=np.int64)
    I = np.zeros((n_steps + 1, A), dtype=np.int64)
    R = np.zeros((n_steps + 1, A), dtype=np.int64)
    new_inf = np.zeros((n_steps + 1, A), dtype=np.int64)
    t = np.arange(n_steps + 1) * tau

    S[0] = N_by_age - I0_by_age
    I[0] = I0_by_age

    for k in range(n_steps):
        s, i, r = S[k], I[k], R[k]

        # FOI (frequency-dependent; /N_b): lambda_a = beta_c*q_a*sum_b M_ab*I_b/N_b
        prevalence = i / N_by_age
        lam = beta_c * q * (M @ prevalence)

        # Poisson tau-leap: number of events of each kind ~ Poisson(rate * tau) (proposal §3.2)
        n_inf = rng.poisson(lam * s * tau) # new infections
        n_rec = rng.poisson(alpha * i * tau) # new recoveries

        # Safety cap: new infections cannot exceed the current susceptibles
        n_inf = np.minimum(n_inf, s)
        n_rec = np.minimum(n_rec, i)

        S[k + 1] = s - n_inf
        I[k + 1] = i + n_inf - n_rec
        R[k + 1] = r + n_rec
        new_inf[k + 1] = n_inf

    return t, S, I, R, new_inf


if __name__ == "__main__":
    rng = np.random.default_rng(seed=42)

    beta_c = beta_c_for_target_R0(TARGET_R0, Q_ZHAO, ALPHA, M_WALLINGA, N_BY_AGE)
    print(f"method = Poisson tau-leaping (follows proposal §3.2),  tau = 0.25")
    print(f"alpha = {ALPHA:.4f}  (infectious period {1/ALPHA:.1f} days, Boelle 2011)")
    print(f"beta_c = {beta_c:.5f},  check R0 = {compute_R0(beta_c, Q_ZHAO, ALPHA, M_WALLINGA, N_BY_AGE):.3f}")

    I0_by_age = seed_proportional(30, N_BY_AGE, rng)
    print(f"seeded in proportion to the population I0 = {dict(zip(AGE_LABELS, I0_by_age.tolist()))}")

    t, S, I, R, new_inf = tau_leap_sir_age(
        beta_c, Q_ZHAO, ALPHA, M_WALLINGA, N_BY_AGE, I0_by_age,
        tau=0.25, t_max=200, rng=rng,
    )

    final_attack = R[-1] / N_BY_AGE
    print("\nfinal attack rate by age group:")
    for a, lab in enumerate(AGE_LABELS):
        print(f"  {lab:>6}: attack {final_attack[a]*100:5.1f}%   q={Q_ZHAO[a]:.2f}")

    colors = ["#1f78b4", "#33a02c", "#ff7f00", "#6a3d9a", "#e31a1c", "#666666"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    ax = axes[0]
    for a, lab in enumerate(AGE_LABELS):
        ax.plot(t, new_inf[:, a], color=colors[a], label=lab)
    ax.set_xlabel("time (days)"); ax.set_ylabel("new infections per step")
    ax.set_title("Incidence by age (Poisson tau-leap, matches proposal)\nM: Wallinga06, q: Zhao26, R0=1.5: Boelle11")
    ax.legend(title="age")

    ax = axes[1]
    bars = ax.bar(AGE_LABELS, final_attack * 100, color=colors)
    ax.set_ylabel("final attack rate (%)"); ax.set_xlabel("age group")
    ax.set_title("Final attack rate by age")
    for bar, q_ in zip(bars, Q_ZHAO):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, f"q={q_:.2f}", ha="center", fontsize=8)

    plt.rcParams["axes.unicode_minus"] = False
    plt.tight_layout()
    plt.savefig("sir_age_poisson_demo.png", dpi=130)
    print("\nfigure saved as sir_age_poisson_demo.png")
