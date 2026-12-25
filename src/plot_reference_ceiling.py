"""Alpha recovery: exact reference (HMC) and two frozen VAEs on the same 256 outbreaks."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = Path('results_brownian/reference_ceiling_20261224')
t = np.load(R / 'truth_for_evaluation.npz')['alpha']
P = [('HMC reference', 'hmc'), ('VAE, default wake', 'wake'), ('VAE, α-priority', 'alpha_priority')]
INK, QUIET, GRID, BLUE = '#0b0b0b', '#52514e', '#e1e0d9', '#2a78d6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK, 'axes.labelcolor': QUIET, 'xtick.color': QUIET, 'ytick.color': QUIET})
fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.9), sharex=True, sharey=True, facecolor='white')
lim = (.09, .345); g = np.array(lim)
for ax, (name, key) in zip(axs, P):
    m = np.load(R / f'{key}_predictions.npz')['alpha_mean']
    s, b = np.polyfit(t, m, 1)
    ax.plot(g, g, color=QUIET, lw=1.2, ls=(0, (4, 4)))
    ax.scatter(t, m, s=26, color=BLUE, alpha=.6, edgecolor='white', linewidth=.6, zorder=3)
    x = np.array([t.min(), t.max()]); ax.plot(x, s * x + b, color=INK, lw=2, zorder=4)
    ax.set_title(name, fontsize=13, fontweight='bold', loc='left', pad=26)
    ax.text(0, 1.03, f'slope {s:.2f}    r {np.corrcoef(t, m)[0, 1]:.2f}    RMSE {np.sqrt(np.mean((m - t) ** 2)):.4f}', transform=ax.transAxes, fontsize=10.5, color=QUIET)
    ax.set(xlim=lim, ylim=lim, xlabel='True α (per day)', xticks=[.1, .15, .2, .25, .3], yticks=[.1, .15, .2, .25, .3]); ax.set_aspect('equal')
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for k in ('top', 'right'): ax.spines[k].set_visible(False)
    for k in ('left', 'bottom'): ax.spines[k].set_color('#c3c2b7')
axs[0].set_ylabel('Posterior mean of α')
axs[0].text(.300, .312, 'perfect\nrecovery', fontsize=9.5, color=QUIET, ha='right', va='bottom')
axs[0].text(.317, .254, 'fit', fontsize=10, color=INK, ha='left', va='center')
fig.tight_layout()
for e in ('png', 'pdf'): fig.savefig(R / f'alpha_recovery_hmc_vs_vae.{e}', dpi=200, facecolor='white')
