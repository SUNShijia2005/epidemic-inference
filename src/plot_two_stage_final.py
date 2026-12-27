"""Two figures: distance from exact inference by training seed, and interval coverage when one assumption is wrong. Reads saved results only."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
D = Path('results_brownian/two_stage_final_20261226'); INK, QUIET, GRID, BLUE, ORANGE = '#0b0b0b', '#52514e', '#e1e0d9', '#2a78d6', '#eb6834'
NAMES = {'baseline': 'correct model', 'reporting_5pct': 'reporting 5%', 'reporting_20pct': 'reporting 20%', 'delay_mean_3d': 'delay, mean 3 d', 'delay_mean_7d': 'delay, mean 7 d', 'dispersion_3': 'noisier counts (κ=3)', 'dispersion_30': 'cleaner counts (κ=30)', 'I0_5': 'I₀ = 5', 'I0_100': 'I₀ = 100',
     'population_50k': 'population 50k', 'population_200k': 'population 200k', 'weekend_dip': 'weekend dip', 'SEIR_latent_2d': 'latent period 2 d', 'stochastic_SIR': 'stochastic SIR', 'beta_drop': 'sudden drop in β', 'beta_jump': 'sudden jump in β'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK, 'axes.labelcolor': QUIET, 'xtick.color': QUIET, 'ytick.color': INK})


def clean(ax):
    ax.grid(color=GRID, lw=.8, axis='x'); ax.set_axisbelow(True); ax.tick_params(length=0); [ax.spines[s].set_visible(False) for s in ('top', 'right', 'left')]; ax.spines['bottom'].set_color('#c3c2b7')


def save(fig, name): (D / 'figures').mkdir(exist_ok=True); [fig.savefig(D / f'figures/{name}.{x}', dpi=200, facecolor='white', bbox_inches='tight') for x in ('png', 'pdf')]; plt.close(fig)


def gap():
    g = json.loads((D / 'results_reference.json').read_text())['gap_to_exact']
    rows = ['two-stage encoder'] + [(f'new{s}', f'seed {s}', BLUE) for s in range(3101, 3106)] + [('average_two_stage', 'average of five', BLUE), 'single-stage encoder'] + [(f'vae{s}', f'seed {s}', QUIET) for s in range(911, 916)] + [('average_single_stage', 'average of five', QUIET)]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 5.6), sharey=True, sharex=True, facecolor='white')
    for ax, k, t in zip(axs, ('alpha', 'beta'), ('α', 'β(t)')):
        for i, r in enumerate(rows):
            if isinstance(r, str): continue
            v = g[r[0]][k]; ax.plot([100 * x for x in v['ci95']], [i, i], color=r[2], lw=2, solid_capstyle='round'); ax.plot(100 * v['achievable_rmse_reduction'], i, 'D' if 'average' in r[0] else 'o', ms=8 if 'average' in r[0] else 9, color=r[2], mec='white', mew=1.5)
        ax.set_title(t, loc='left', fontsize=13, fontweight='bold'); ax.set_xlabel('RMSE still removable (%)'); clean(ax)
    axs[0].set_yticks(range(len(rows)), [r if isinstance(r, str) else r[1] for r in rows]); axs[0].set_ylim(len(rows) - .4, -.6); axs[0].set_xlim(left=0); [l.set_fontweight('bold') for l, r in zip(axs[0].get_yticklabels(), rows) if isinstance(r, str)]; fig.tight_layout(); save(fig, 'gap_to_exact')


def wrong():
    S = json.loads((D / 'results_misspecification.json').read_text())['scenarios']; fig, axs = plt.subplots(1, 4, figsize=(9.6, 5.9), sharey=True, facecolor='white'); keys = list(NAMES)
    for j, (ax, t) in enumerate(zip(axs, ('α', 'β(t)', 'R(t)', 'Flagged'))):
        for i, s in enumerate(keys):
            if j < 3: v = S[s][('alpha', 'beta', 'R')[j]]; ax.plot([100 * q for q in v['coverage90_all_seeds']], [i, i], color=BLUE, lw=3, alpha=.35, solid_capstyle='round'); ax.plot(100 * v['coverage90'], i, 'o', ms=8, color=BLUE, mec='white', mew=1.2)
            else: ax.barh(i, 100 * S[s]['flag_rate']['any'], height=.55, color=ORANGE)
        if j < 3: ax.axvline(90, color=QUIET, lw=1.2, ls=(0, (4, 4))); ax.set(xlim=(0, 102), xticks=[0, 25, 50, 75, 90], xlabel='coverage of the 90% interval (%)' if j == 1 else '')
        else: ax.set(xlim=(0, 102), xticks=[0, 25, 50, 75, 100], xlabel='outbreaks flagged (%)')
        ax.set_title(t, loc='left', fontsize=13, fontweight='bold'); clean(ax)
    axs[0].set_yticks(range(len(keys)), [NAMES[k] for k in keys]); axs[0].invert_yaxis(); fig.tight_layout(); save(fig, 'coverage_when_wrong')


if __name__ == '__main__': gap(); wrong()
