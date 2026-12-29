"""Render the frozen-model diagnosis; no model fitting or selection."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    out=Path('results_elbo/diagnosis')
    d=json.loads((out/'diagnosis.json').read_text())
    names={'matched_gaussian':'Pure SIR + ordinary Gaussian','matched_curved':'Pure SIR + curved posterior','hybrid_curved':'Hybrid + curved posterior'}
    text=['# α posterior: where the problem lies','',
          '## Conclusion','',
          '**The current version can no longer be explained by intervals that are too narrow.** In the strict comparison under the same pure SIR model, the median interval width of the curved posterior already reaches 99.6% of the reference, but the center still has an error.',
          'The center here is the posterior mean of log(α); comparing with the reference posterior does not mean that every estimate should equal the true generating value.',
          '', '## Comparison with frozen weights','',
          '| Model | α RMSE | 90% coverage | Interval width/reference (median) | Center error (in reference standard deviations, RMS) |',
          '|---|---:|---:|---:|---:|']
    for n,label in names.items():
        s=d['models'][n]['all']
        text.append(f"| {label} | {s['rmse']:.5f} | {s['coverage']:.1%} | {s['median_width_ratio']:.3f} | {s['center_error_in_reference_sd']:.3f} |")
    text += ['', 'On these 1,000 curves the coverage of the numerical reference for the pure SIR is 88.5%. It is not the exact posterior of the complete hybrid; the hybrid row is only an additional comparison.',
             '', '## Center and width separately','',
             'The following replacements for the curved posterior of the pure SIR are diagnostic and **never enter training or actual inference**:','',
             '- Original coverage: 86.8%.',
             '- Only the center of log(α) replaced by the reference center, encoder standard deviation kept: 88.1%.',
             '- Encoder center kept, width and asymmetric shape of the reference interval used: 87.1%.',
             '', 'This supports looking at the center error first. It does not prove that one training factor is the only cause, and the reference center must not be used to patch test predictions.',
             '', '## Does it happen only for curves with little information','',
             '| Groups by total observed cases (250 curves each) | Coverage, curved pure SIR | Coverage, reference in the same group |',
             '|---|---:|---:|']
    for i in range(4):
        s=d['models']['matched_curved'][f'case_count_quartile_{i+1}']
        text.append(f"| Quartile {i+1} (from few to many) | {s['coverage']:.1%} | {s['reference_coverage']:.1%} |")
    text += ['', 'The error is not limited to the group with the fewest cases. When the curves are split by whether the last 30 days hold more than 10% of all cases, both groups show a gap as well.',
             'This share is only a rough measure of activity at the end of the observation window and does not settle whether the epidemic is over. The groups are a descriptive diagnosis; exactly 90% should not be the goal in every group.',
             '', '## Next single-factor comparison','',
             'Only one thing changes, whether new training curves are generated in every epoch; the structure, the ELBO, the number of training batches, the input standardization, and the inference stay the same.',
             'A control with continued training on fixed data runs alongside, so that the training time is not confused with the new data. No parameter labels and no posterior teacher.',
             '', '## Checks and limits','',
             '- Grid: 751×751, standardized latent variables in ±6; largest boundary probability mass below 10⁻⁶.',
             '- The α posterior means from the new code differ from the grid means saved before by less than 10⁻⁶.',
             '- The weights are frozen and a prediction is still one forward pass of the encoder. The diagnosis did not change the model.',
             '- Seed 11103 counts as development data from now on; new changes need a new final test set.',
             '- A two-parameter diagnosis with known ρ/k cannot directly explain all errors of the original three-parameter Colab.']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')
    ref=np.load(out/'reference.npz')
    fig,axs=plt.subplots(1,3,figsize=(13,3.8))
    for name,label,color in [('matched_gaussian','SIR Gaussian','#8795a4'),('matched_curved','SIR curved','#167d9a')]:
        p=np.load(out/(name+'.npz'))
        axs[0].hist((p['hi']-p['lo'])/(ref['hi']-ref['lo']),bins=np.linspace(.5,1.5,45),histtype='step',lw=2,label=label,color=color)
    axs[0].axvline(1,color='black',ls='--',lw=1);axs[0].set(xlabel='Interval width / reference width',ylabel='Curves',title='Width is now close to reference');axs[0].legend(fontsize=8)
    p=np.load(out/'matched_curved.npz')
    axs[1].scatter(ref['mean'],p['mean'],s=6,alpha=.4,color='#167d9a');axs[1].plot([.1,.4],[.1,.4],'k--',lw=1)
    axs[1].set(xlabel='Reference posterior mean of alpha',ylabel='Encoder posterior mean of alpha',title='Some center error remains')
    groups=[d['models']['matched_curved'][f'case_count_quartile_{i+1}'] for i in range(4)]
    axs[2].plot(range(1,5),[s['coverage']*100 for s in groups],'o-',label='SIR curved',color='#167d9a')
    axs[2].plot(range(1,5),[s['reference_coverage']*100 for s in groups],'o--',label='SIR grid',color='#333333')
    axs[2].axhline(90,ls=':',color='gray');axs[2].set(xlabel='Observed case-count quartile (low to high)',ylabel='90% interval coverage (%)',title='Not confined to few-case curves',xticks=[1,2,3,4]);axs[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'alpha_diagnosis.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
