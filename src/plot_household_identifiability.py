"""Figures for results_household/identifiability_20261226. Reads only saved files."""
import json, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from household import ROOT
D = ROOT / 'results_household/identifiability_20261226'; INK, QUIET, GRID, AXIS = '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7'; BLUES = {'low': '#86b6ef', 'mid': '#2a78d6', 'high': '#104281'}
DATA = {'A': ('case counts only', '#52514e'), 'B': ('+ blood tests at the end', '#eb6834'), 'C': ('+ 8 rounds of PCR', '#2a78d6'), 'D': ('+ 8 rounds of PCR and blood', '#1baf7a')}; PAR = ('recovery rate α', 'household SAR', 'household-size effect ψ', 'community path βc(t)')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'text.color': INK, 'axes.labelcolor': QUIET, 'xtick.color': QUIET, 'ytick.color': QUIET, 'axes.edgecolor': AXIS, 'axes.spines.top': False, 'axes.spines.right': False})


def clean(ax, axis='y'): ax.grid(color=GRID, lw=.8, axis=axis); ax.set_axisbelow(True); ax.tick_params(length=0)
def save(fig, name):
    (D / 'figures').mkdir(exist_ok=True)
    for x in ('png', 'pdf'): fig.savefig(D / 'figures' / f'{name}.{x}', dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig); print(name)


def same_curve():
    q = np.load(D / 'same_curve.npz'); fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.1), facecolor='white', gridspec_kw={'width_ratios': (1, 1, 1.25)}); day = np.arange(1, 121)
    for name, lw in (('low', 6), ('mid', 3.4), ('high', 1.4)): axs[0].plot(day, q[f'{name}_beta_c'] * 0 + q['daily_infections'] * .1, color=BLUES[name], lw=lw); axs[1].plot(day, q[f'{name}_beta_c'], color=BLUES[name], lw=2)
    w = .27
    for k, name in enumerate(BLUES): axs[2].bar(np.arange(5) + (k - 1) * w, 100 * q[f'{name}_final'][3, :5], w * .92, color=BLUES[name], label=f"SAR {q[f'{name}_sar']:.2f}")
    for ax, t, xl in zip(axs, ('Expected daily reports\n(three lines on top of each other)', 'Community transmission βc(t)\nthat gives this curve', 'Four-person households: how many\nmembers were infected by day 120 (%)'), ('day', 'day', 'members infected')): ax.set_title(t, loc='left', fontsize=9.5, fontweight='bold'); ax.set_xlabel(xl); ax.set_ylim(0); clean(ax)
    axs[2].set_ylim(0, 47); axs[2].legend(frameon=False, title='Household transmission', title_fontsize=9, alignment='left', loc='upper right', fontsize=9); fig.tight_layout(w_pad=2); save(fig, 'same_curve')


def _ratio(q, arm, d):
    pr = {'log_alpha': .2, 'logit_sar': .6, 'psi': .4}; o = [np.sqrt((q[f'{arm}_{d}_{k}_sd'] ** 2).mean()) / s for k, s in pr.items()]; v = .25 ** 2 + .05 ** 2 * np.arange(120); return o + [np.sqrt((q[f'{arm}_{d}_log_beta_sd'] ** 2).mean() / v.mean())]


def designs():
    r = json.loads((D / 'results.json').read_text()); fig, axs = plt.subplots(1, 4, figsize=(10.4, 2.7), sharey=True, facecolor='white')
    for j, ax in enumerate(axs):
        for i, d in enumerate(DATA):
            v, lo, hi = r['model'][d]['sd_ratio'][j]; ax.plot([lo, hi], [i, i], color=DATA[d][1], lw=2, solid_capstyle='round'); ax.plot(v, i, 'o', color=DATA[d][1], ms=8, mec='white', mew=1.2); ax.text(min(v, .92), i - .33, f'{v:.2f}', ha='center', fontsize=8.5, color=INK)
        ax.set(xlim=(0, 1.05), ylim=(3.5, -.7), xticks=[0, .25, .5, .75, 1]); ax.set_xticklabels(['0', '.25', '.5', '.75', '1']); ax.axvline(1, color=QUIET, lw=1.1, ls=(0, (4, 3))); ax.set_title(PAR[j], loc='left', fontsize=9.5, fontweight='bold'); clean(ax, 'x'); ax.spines['left'].set_visible(False)
    axs[0].set_yticks(range(4), [v[0] for v in DATA.values()]); fig.supxlabel('remaining uncertainty: posterior SD / prior SD  (1 = nothing learned)', fontsize=9.5, color=QUIET); fig.tight_layout(w_pad=1.2); save(fig, 'designs')


def households():
    q = np.load(D / 'fisher.npz'); m = q['sizes']; fig, axs = plt.subplots(1, 4, figsize=(10.4, 2.9), sharey=True, facecolor='white')
    for j, ax in enumerate(axs):
        a = np.sqrt(q['A'][:, 0, j].mean()); ax.axhline(a, color=DATA['A'][1], lw=1.4, ls=(0, (4, 3)))
        for d in 'BCD': ax.plot(m, np.sqrt(q[d][:, :, j].mean(0)), color=DATA[d][1], lw=2, label=DATA[d][0])
        ax.set(xscale='log', ylim=(0, 1.05), xticks=[50, 500, 5000]); ax.set_xticklabels(['50', '500', '5000']); ax.minorticks_off(); ax.set_title(PAR[j], loc='left', fontsize=9.5, fontweight='bold'); clean(ax)
    axs[0].set_ylabel('posterior SD / prior SD'); axs[0].plot([], [], color=DATA['A'][1], lw=1.4, ls=(0, (4, 3)), label=DATA['A'][0]); h, l = axs[0].get_legend_handles_labels(); fig.legend(h[-1:] + h[:-1], l[-1:] + l[:-1], ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.09), columnspacing=1.6); fig.supxlabel('household visits in total', fontsize=9.5, color=QUIET); fig.tight_layout(w_pad=1.2); save(fig, 'households_needed')


if __name__ == '__main__': [globals()[k]() for k in (sys.argv[1:] or ('same_curve', 'designs', 'households'))]
