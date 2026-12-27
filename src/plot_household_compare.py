"""Figures for results_household/vae_20261226. Reads only saved scores."""
import json, sys
import numpy as np
import matplotlib.pyplot as plt
import plot_household_identifiability as Q
from household import ROOT
D = ROOT / 'results_household/vae_20261226'; INK, QUIET, GRID = Q.INK, Q.QUIET, Q.GRID; VAE, FIRST, ABC, NOISE = '#2a78d6', '#86b6ef', '#eb6834', '#8a8984'; MAIN = {'A': 2101, 'B': 2201, 'C': 2301, 'D': 2401}; TITLES = {'A': 'case counts only', 'B': '+ blood tests at the end', 'C': '+ 8 rounds of PCR', 'D': '+ 8 rounds of PCR and blood'}
PAR = ('recovery rate α', 'household SAR', 'household-size effect ψ', 'community path βc(t)')


def save(fig, name):
    (D / 'figures').mkdir(exist_ok=True)
    for x in ('png', 'pdf'): fig.savefig(D / 'figures' / f'{name}.{x}', dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig); print(name)


def rms(d): return [np.sqrt((d[:, 0, j] ** 2).mean()) for j in range(3)] + [np.sqrt((d[:, 0, 3:] ** 2).mean())]


def agreement():
    v, a, h = np.load(D / 'vae_scores.npz'), np.load(D / 'abc_scores.npz'), np.load(ROOT / 'results_household/identifiability_20261226/posteriors.npz'); days = np.arange(4, 120, 10); back = (np.exp, lambda x: 1 / (1 + np.exp(-x)), lambda x: x, np.exp); fig, axs = plt.subplots(2, 4, figsize=(10.4, 5.5), facecolor='white')
    for i, d in enumerate('AD'):
        ref = np.concatenate([h[f'model_{d}_{k}_mean'].reshape(32, -1) for k in ('log_alpha', 'logit_sar', 'psi', 'log_beta')], 1); S = {'ABC-MCMC': (a[f'model_{d}_abc_summary'][:, 0], ABC, 'o', 3.2), 'VAE': (v[f'model_{d}_{MAIN[d]}_model_summary'][:, 0], VAE, 'o', 3.2)}
        for j, ax in enumerate(axs[i]):
            ix = [j] if j < 3 else list(3 + days); x = back[j](ref[:, ix]).ravel(); every = [x] + [back[j](m[:, ix]).ravel() for m, *_ in S.values()]; lo, hi = min(q.min() for q in every), max(q.max() for q in every); pad = .05 * (hi - lo); ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=QUIET, lw=1, ls=(0, (4, 4)), zorder=1)
            for name, (m, c, mk, s) in S.items(): ax.plot(x, back[j](m[:, ix]).ravel(), mk, color=c, ms=s + (j < 3) * 1.8, alpha=.75 if j < 3 else .3, mew=0, zorder=3 if name == 'VAE' else 2, label=name)
            ax.set(xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad)); ax.set_aspect('equal'); ax.locator_params(nbins=4); Q.clean(ax, 'both')
            if not i: ax.set_title(PAR[j], loc='left', fontsize=9.5, fontweight='bold')
        axs[i, 0].set_ylabel(TITLES[d] + '\n\nposterior mean', fontsize=9.5)
    axs[0, 0].legend(frameon=False, loc='upper left', handletextpad=.2, fontsize=9, borderaxespad=.1); fig.supxlabel('posterior mean from HMC (32 outbreaks; βc(t) on 12 days each); points on the dashed line agree exactly', fontsize=9.5, color=QUIET); fig.tight_layout(w_pad=1, h_pad=1); save(fig, 'agreement')


def distances():
    v = np.load(D / 'vae_scores.npz'); a = np.load(D / 'abc_scores.npz') if (D / 'abc_scores.npz').exists() else {}; fig, axs = plt.subplots(1, 4, figsize=(10.4, 2.7), sharey=True, sharex=True, facecolor='white')
    for ax, d in zip(axs, 'ABCD'):
        S = [('VAE, first stage only', v[f'model_{d}_{MAIN[d]}_stage1_distance'], FIRST), ('VAE', v[f'model_{d}_{MAIN[d]}_model_distance'], VAE)] + ([('ABC-MCMC', a[f'model_{d}_abc_distance'], ABC)] if f'model_{d}_abc_distance' in a else []) + [('sampling noise of HMC', v[f'model_{d}_hmc_halves_distance'] / 2, NOISE)]      # two halves differ by twice the error of the full run
        for k, (name, q, c) in enumerate(S): ax.plot(rms(q), np.arange(4) + (k - 1.5) * .17, 'o' if c != NOISE else '|', color=c, ms=7 if c != NOISE else 9, mec='white' if c != NOISE else c, mew=1 if c != NOISE else 2, label=name)
        ax.axvline(.2, color=QUIET, lw=1, ls=(0, (4, 3))); ax.set_title(TITLES[d], loc='left', fontsize=9.5, fontweight='bold'); ax.set(ylim=(3.6, -.6), xscale='log', xlim=(.008, 2.4)); ax.set_xticks([.01, .03, .1, .3, 1], ['.01', '.03', '.1', '.3', '1']); ax.minorticks_off(); Q.clean(ax, 'x'); ax.spines['left'].set_visible(False)
    axs[0].set_yticks(range(4), PAR); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.1), columnspacing=1.6); fig.supxlabel('distance of the posterior mean from HMC, in posterior SDs (RMS over 32 outbreaks); dashed: 0.2, the limit set in advance', fontsize=9.5, color=QUIET); fig.tight_layout(w_pad=1.2); save(fig, 'distances')


if __name__ == '__main__': [globals()[k]() for k in (sys.argv[1:] or ('agreement', 'distances'))]
