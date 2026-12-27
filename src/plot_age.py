"""Figures for the two-age household model. Reads saved files only. usage: plot_age.py [share] [agreement]"""
import json, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
D = Path(__file__).resolve().parents[1] / 'results_age/identifiability_20261226'; INK, QUIET, GRID, AXIS = '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7'; BLUES = ('#86b6ef', '#2a78d6', '#104281')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': QUIET, 'xtick.color': QUIET, 'ytick.color': QUIET, 'axes.edgecolor': AXIS, 'axes.spines.top': False, 'axes.spines.right': False})


def clean(ax, axis='y'): ax.grid(color=GRID, lw=.8, axis=axis); ax.set_axisbelow(True); ax.tick_params(length=0)
def save(fig, name, D=D):
    (D / 'figures').mkdir(exist_ok=True); [fig.savefig(D / 'figures' / f'{name}.{x}', dpi=200, facecolor='white', bbox_inches='tight') for x in ('png', 'pdf')]; plt.close(fig); print(name)


def share():
    """One total infection curve; the share of children among new infections for different q (left) and different psi_M (right)."""
    q = np.load(D / 'children_share.npz'); day = np.arange(1, 121); fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True, facecolor='white')
    for ax, sets, title in ((axs[0], (('q_low', 'q = 0.5'), ('q_mid', 'q = 1'), ('q_high', 'q = 2')), 'Susceptibility of children changes'), (axs[1], (('eps_low', 'ψM = 0.30'), ('q_mid', 'ψM = 0.55'), ('eps_high', 'ψM = 0.80')), 'Contact pattern changes')):
        for (n, lab), c in reversed(list(zip(sets, BLUES))): ax.plot(day, 100 * q[f'{n}_share'], color=c, lw=2, label=lab)
        ax.legend(frameon=False, loc='upper right', fontsize=10, handlelength=1.6)
        ax.set_title(title, loc='left', fontsize=11, fontweight='bold'); ax.set(xlabel='day', xlim=(0, 121), ylim=(0, 65), xticks=[0, 30, 60, 90, 120]); clean(ax)
    axs[0].set_ylabel('children among new infections (%)'); fig.tight_layout(w_pad=2); save(fig, 'children_share')


def agreement():
    """Posterior means of the five constants: VAE and its first stage alone against HMC, 32 outbreaks, two kinds of data."""
    V = D.parent / 'vae_20261226'; v, h = np.load(V / 'vae_scores.npz'), np.load(D / 'posteriors.npz'); logit = lambda x: 1 / (1 + np.exp(-x)); fig, axs = plt.subplots(2, 5, figsize=(12, 5.4), facecolor='white')
    Q = ((0, 'log_alpha', np.exp, 'recovery rate α'), (1, 'logit_sar', logit, 'household SAR'), (2, 'psi', lambda x: x, 'household-size effect ψ'), (4, 'logit_eps', logit, 'contact pattern ε (ψM)'), (3, 'log_q', np.exp, 'susceptibility of children q'))
    for i, (d, seed, title) in enumerate((('G', 4101, 'counts by age'), ('GD', 4201, 'counts by age\n+ household tests'))):
        for ax, (j, k, back, name) in zip(axs[i], Q):
            x = back(h[f'model_{d}_{k}_mean']); S = (('VAE, first stage only', v[f'model_{d}_{seed}_stage1_summary'], BLUES[0], 2), ('VAE', v[f'model_{d}_{seed}_model_summary'], BLUES[1], 3)); every = [x] + [back(s[1][:, 0, j]) for s in S]; lo, hi = min(q.min() for q in every), max(q.max() for q in every); pad = .06 * (hi - lo); ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=QUIET, lw=1, ls=(0, (4, 4)), zorder=1)
            for lab, s, c, z in S: ax.plot(x, back(s[:, 0, j]), 'o', color=c, ms=6, mec='white', mew=.6, zorder=z, label=lab)
            ax.set(xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad)); ax.set_aspect('equal'); ax.locator_params(nbins=4); clean(ax, 'both')
            if not i: ax.set_title(name, loc='left', fontsize=9.5, fontweight='bold')
        axs[i, 0].set_ylabel(title + '\n\nposterior mean', fontsize=9.5)
    q, l = axs[0, 0].get_legend_handles_labels(); fig.legend(q[::-1], l[::-1], ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.05), columnspacing=1.6); fig.supxlabel('posterior mean from HMC (32 outbreaks); points on the dashed line agree exactly', fontsize=9.5, color=QUIET); fig.tight_layout(w_pad=1, h_pad=1); save(fig, 'agreement', V)


if __name__ == '__main__': [globals()[k]() for k in (sys.argv[1:] or ('share', 'agreement'))]
