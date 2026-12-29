"""Diagram: what changed between the curved VAE sent to my supervisor and the current VAE (no data, text only)."""
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / 'results_brownian/joint_iwae_20261013/teacher_comparison'
NAVY, GRAY, TEAL, AMBER = '#16324f', '#4f6377', '#0f7c7c', '#7a5210'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42})
fig = plt.figure(figsize=(14, 10.6), facecolor='#f7f9fc'); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 140), ylim=(0, 106)); ax.axis('off')

def box(x, y, w, h, title, lines, edge='#c7d1de', fill='white', color=NAVY, small=GRAY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.1', fc=fill, ec=edge, lw=1.8))
    top = y + h / 2 + 1.9 * len(lines)
    ax.text(x + w / 2, top, title, ha='center', va='center', fontsize=15.5, color=color)
    for i, t in enumerate(lines): ax.text(x + w / 2, top - 4.4 - 3.1 * i, t, ha='center', va='center', fontsize=12.2, color=small)

def arrow(x, y0, y1): ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle='-|>', mutation_scale=13, lw=1.8, color='#7b8da0'))

ax.text(70, 100.5, 'What changed in the VAE?', ha='center', va='center', fontsize=25, color=NAVY)
ax.text(70, 95.3, 'Network structure: the version sent to my supervisor and the current version', ha='center', va='center', fontsize=13.5, color=GRAY)
INPUT = ('Input: the cases of all 120 days', ['no temperature and no true parameters'])
RESULT = ('Result: α and the whole path β(t)', ['estimates and intervals from one pass of the encoder'])
COLUMNS = [
    (6, 'Before: curved VAE (sent to my supervisor)', NAVY, {}, [
        INPUT,
        ('Extract information from the cases', ['features of the whole case series + temporal convolution', 'some early layers of the network were frozen']),
        ('Joint posterior: which values are possible together', ['already expresses the relation between α and β(t),', 'including a curved relation']),
        RESULT]),
    (73, 'Now: current VAE', TEAL, {'edge': '#4aa5a5', 'fill': '#eaf7f7'}, [
        INPUT,
        ('① joint training + ② attention between days', ['the layers that were frozen are now updated as well', 'new attention links the features of different days']),
        ('③ more flexible links between the uncertainties', ['when α takes another value, the conditional', 'uncertainty of β(t) can change with it']),
        RESULT])]
for x, head, color, new, parts in COLUMNS:
    ax.text(x + 30.5, 88.8, head, ha='center', va='center', fontsize=17, color=color); y = 85.5
    for i, (title, lines) in enumerate(parts):
        h = 11.5 if len(lines) == 1 else 14.5; y -= h; box(x, y, 61, h, title, lines, **(new if i in (1, 2) else {}))
        if i < 3: arrow(x + 30.5, y - .2, y - 2.9); y -= 3.1
ax.add_patch(FancyBboxPatch((6, 5.6), 128, 14.4, boxstyle='round,pad=0,rounding_size=1.1', fc='#fff7e6', ec='#cc9a3d', lw=1.8))
ax.text(70, 16.7, 'Most effective recent change: the training method, not another network', ha='center', va='center', fontsize=16, color=AMBER)
ax.text(70, 12.5, 'ordinary ELBO training  →  reweighted wake training', ha='center', va='center', fontsize=15, color=AMBER)
ax.text(70, 8.4, 'The model proposes parameters, weights them by the case likelihood, the prior, and its own probability, and then learns the weighted distribution.', ha='center', va='center', fontsize=11.6, color=AMBER)
ax.text(70, 2.5, 'Both versions use the same SIR model and the same priors. True parameters are used only for evaluation; predictions are not corrected afterwards.', ha='center', va='center', fontsize=11.2, color=GRAY)
for kind in ('png', 'pdf'): fig.savefig(OUT / f'network_comparison.{kind}', dpi=170, facecolor=fig.get_facecolor())
