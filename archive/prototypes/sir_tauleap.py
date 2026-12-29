"""
Step 1: minimal core, a stochastic SIR simulator with tau-leaping
===============================================

This is the foundation of the whole project. The age structure, the household structure, and the observation model that follow
all grow from this skeleton: events -> rates -> one update with tau-leaping.

Model (stochastic SIR):
    state (S, I, R) = numbers of susceptible, infected, and recovered people
    event 1  infection: S -> I, rate = beta * S * I / N    
    event 2  recovery:  I -> R, rate = alpha * I

The idea of tau-leaping (section 3.2 of the proposal):
    do not go event by event (that is Gillespie: exact but very slow);
    fix a time step tau instead, assume that the rates stay nearly constant within it,
    and draw the number of events of each kind in this step at once as a Poisson number.
        infections n_inf ~ Poisson(infection rate * tau)
        recoveries n_rec ~ Poisson(recovery rate * tau)
    Then update the state once. This is how a probability model generates data.
"""

import numpy as np
import matplotlib.pyplot as plt


def tau_leap_sir(beta, alpha, N, I0, tau=0.5, t_max=120.0, rng=None):
    """
    Simulates one stochastic SIR epidemic.

    Parameters (a first version of the theta that will be inferred later)
    ----
    beta  : transmission rate (strength of infection per effective contact)
    alpha : recovery rate (1/alpha = mean infectious period in days)
    N     : total population
    I0    : initial number of infections
    tau   : time step (days). Smaller = closer to exact, but slower
    t_max : total number of simulated days
    rng   : numpy random number generator (results can be reproduced only with a given seed)

    Returns
    ----
    t : array of time points
    S, I, R       : numbers of people at each time point
    new_inf       : new infections in each step, which surveillance sees as incidence
    """
    if rng is None:
        rng = np.random.default_rng()

    n_steps = int(round(t_max / tau))

    # Arrays that store the path
    S = np.zeros(n_steps + 1)
    I = np.zeros(n_steps + 1)
    R = np.zeros(n_steps + 1)
    new_inf = np.zeros(n_steps + 1)   # new infections per step (incidence time series)
    t = np.arange(n_steps + 1) * tau

    # Initial state
    S[0] = N - I0
    I[0] = I0
    R[0] = 0.000

    for k in range(n_steps):
        s, i, r = S[k], I[k], R[k]

        # --- 1. compute the rate of each event ---
        rate_inf = beta * s * i / N   # infection rate (mass action)
        rate_rec = alpha * i          # recovery rate

        # --- 2. tau-leap: draw the numbers of events as Poisson ---
        n_inf = rng.poisson(rate_inf * tau)
        n_rec = rng.poisson(rate_rec * tau)

        # --- 3. never draw more people than there are (Poisson can overshoot) ---
        n_inf = min(n_inf, int(s))    # infections cannot exceed the current susceptibles
        n_rec = min(n_rec, int(i))    # recoveries cannot exceed the current infections

        # --- 4. update the state once ---
        S[k + 1] = s - n_inf
        I[k + 1] = i + n_inf - n_rec
        R[k + 1] = r + n_rec
        new_inf[k + 1] = n_inf

    return t, S, I, R, new_inf


if __name__ == "__main__":
    # ---- Run one path and look at it ----
    rng = np.random.default_rng(seed=42)   # fixed seed, so that it can be reproduced

    # A reasonable set of influenza-like parameters: R0 = beta/alpha ~ 2.0
    beta = 0.4     # transmission rate
    alpha = 0.2    # recovery rate -> mean infectious period 5 days
    N = 10_000     # total population
    I0 = 10        # initial infections

    t, S, I, R, new_inf = tau_leap_sir(beta, alpha, N, I0, tau=0.5, t_max=120, rng=rng)

    print(f"R0 = beta/alpha = {beta/alpha:.2f}")
    print(f"infections at the peak = {I.max():.0f}, on day {t[I.argmax()]:.1f}")
    print(f"recovered at the end (total size of the epidemic) = {R[-1]:.0f} ({R[-1]/N*100:.1f}% of the population)")

    # ---- Draw several paths to show the randomness----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: one path of S/I/R
    ax = axes[0]
    ax.plot(t, S, label="S (susceptible)", color="#2c7fb8")
    ax.plot(t, I, label="I (infectious)", color="#d95f0e")
    ax.plot(t, R, label="R (recovered)", color="#31a354")
    ax.set_xlabel("time (days)")
    ax.set_ylabel("number of people")
    ax.set_title("A single stochastic SIR trajectory")
    ax.legend()

    # Right: new infections per day for 20 independent paths, to see the random fluctuation
    ax = axes[1]
    for s in range(20):
        rng_s = np.random.default_rng(seed=s)
        ts, _, _, _, ni = tau_leap_sir(beta, alpha, N, I0, tau=0.5, t_max=120, rng=rng_s)
        ax.plot(ts, ni, color="#d95f0e", alpha=0.35, lw=1)
    ax.set_xlabel("time (days)")
    ax.set_ylabel("new infections per step (incidence)")
    ax.set_title("20 runs, same parameters, different outcomes\n(demographic stochasticity)")

    plt.rcParams["axes.unicode_minus"] = False
    plt.tight_layout()
    plt.savefig("sir_tauleap_demo.png", dpi=130)
    print("\nfigure saved as sir_tauleap_demo.png")
