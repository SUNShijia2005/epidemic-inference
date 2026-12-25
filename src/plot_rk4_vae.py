"""Remaining gap to exact inference for five independently trained VAEs."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
D = Path('results_brownian/rk4_vae_20261224'); r = json.loads((D / 'results.json').read_text()); g = r['Q3_gap_to_exact']
INK, QUIET, GRID, BLUE = '#0b0b0b', '#52514e', '#e1e0d9', '#2a78d6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK, 'axes.labelcolor': QUIET, 'xtick.color': QUIET, 'ytick.color': INK})
rows = [(f'seed{s}', f'seed {s}') for s in range(911, 916)] + [('ensemble', 'average of five'), ('old_wake', 'old default')]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True, sharex=True, facecolor='white')
for ax, k, t in zip(axs, ('alpha', 'beta'), ('α', 'β(t)')):
    for i, (m, _) in enumerate(rows):
        v = g[m][k]; c = BLUE if i < 5 else QUIET; ax.plot([100 * x for x in v['ci95']], [i, i], color=c, lw=2, solid_capstyle='round'); ax.plot(100 * v['achievable_rmse_reduction'], i, 'o', ms=9, color=c, mec='white', mew=1.5)
    ax.set_title(t, loc='left', fontsize=13, fontweight='bold'); ax.set_xlabel('RMSE still removable (%)'); ax.grid(color=GRID, lw=.8, axis='x'); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#c3c2b7')
axs[0].set_yticks(range(len(rows)), [n for _, n in rows]); axs[0].invert_yaxis(); axs[0].set_xlim(left=0); fig.tight_layout()
for x in ('png', 'pdf'): fig.savefig(D / f'gap_to_exact_by_seed.{x}', dpi=200, facecolor='white')
