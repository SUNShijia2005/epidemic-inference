"""90% interval coverage when one assumption is false, and how often counts alone reveal it."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
D = Path('results_brownian/misspecification_20261224'); S = json.loads((D / 'results.json').read_text())['scenarios']
INK, QUIET, GRID, BLUE, ORANGE = '#0b0b0b', '#52514e', '#e1e0d9', '#2a78d6', '#eb6834'
N = {'baseline': 'correct model', 'reporting_5pct': 'reporting 5%', 'reporting_20pct': 'reporting 20%', 'delay_mean_3d': 'delay, mean 3 d', 'delay_mean_7d': 'delay, mean 7 d', 'dispersion_3': 'noisier counts (κ=3)', 'dispersion_30': 'cleaner counts (κ=30)', 'I0_5': 'I₀ = 5', 'I0_100': 'I₀ = 100',
     'population_50k': 'population 50k', 'population_200k': 'population 200k', 'weekend_dip': 'weekend dip', 'SEIR_latent_2d': 'latent period 2 d', 'stochastic_SIR': 'stochastic SIR', 'beta_drop': 'sudden drop in β', 'beta_jump': 'sudden jump in β'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK, 'axes.labelcolor': QUIET, 'xtick.color': QUIET, 'ytick.color': INK})
fig, axs = plt.subplots(1, 4, figsize=(13, 6.2), sharey=True, facecolor='white'); keys = list(N)
for j, (ax, t) in enumerate(zip(axs, ('α', 'β(t)', 'R(t)', 'Flagged from counts'))):
    for i, s in enumerate(keys):
        if j < 3:
            v = S[s][('alpha', 'beta', 'R')[j]]; ax.plot([100 * q for q in v['coverage90_all_seeds']], [i, i], color=BLUE, lw=3, alpha=.35, solid_capstyle='round'); ax.plot(100 * v['coverage90'], i, 'o', ms=8, color=BLUE, mec='white', mew=1.2)
        else: ax.barh(i, 100 * S[s]['flag_rate']['any'], height=.55, color=ORANGE)
    if j < 3: ax.axvline(90, color=QUIET, lw=1.2, ls=(0, (4, 4))); ax.set(xlim=(0, 102), xticks=[0, 25, 50, 75, 90], xlabel='90% interval coverage (%)')
    else: ax.set(xlim=(0, 102), xticks=[0, 25, 50, 75, 100], xlabel='outbreaks flagged (%)')
    ax.set_title(t, loc='left', fontsize=13, fontweight='bold'); ax.grid(color=GRID, lw=.8, axis='x'); ax.set_axisbelow(True); ax.tick_params(length=0)
    for k in ('top', 'right', 'left'): ax.spines[k].set_visible(False)
    ax.spines['bottom'].set_color('#c3c2b7')
axs[0].set_yticks(range(len(keys)), [N[k] for k in keys]); axs[0].invert_yaxis(); fig.tight_layout()
for x in ('png', 'pdf'): fig.savefig(D / f'coverage_when_wrong.{x}', dpi=200, facecolor='white')
