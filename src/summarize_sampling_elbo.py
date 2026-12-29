"""Create a self-contained report of the Monte Carlo sample-count experiment."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('results_elbo/sampling_ablation');out=root/'evaluation'
    d=json.loads((out/'evaluation.json').read_text());noise=json.loads((root/'sampling_noise.json').read_text())
    labels={'default':'Current default Hybrid','fresh':'Previous-round new-data Hybrid','mc8':'Continued training, 8 draws','mc32':'Continued training, 32 draws'}
    selected=d['selection']['selected']
    old=d['models']['default']['alpha'];new=d['models'][selected]['alpha']
    reduction=100*(1-new['rmse']/old['rmse'])
    text=['# Comparison: more ELBO draws','',
          f"Before the test data were generated, the validation set chose: **{labels[selected]}**. This report uses 2,000 new curves with seed 13103.",'',
          f"The α RMSE of the chosen version is {reduction:.2f}% lower than that of the current default; its coverage differs by {(new['cover90']-old['cover90'])*100:+.2f} percentage points.",'',
          '**Interpretation: a small improvement over the default model, but not all of it is due to more draws.** The new version also includes the training on new data of the previous round and the continued training of this round.',
          '32 against 8 draws compared directly: the 95% paired interval of the MSE difference contains zero; this round does not clearly show that more draws make the point estimates of α more accurate.',
          'The difference in the validation scores is small too, so 32 draws cannot be called reliably better than 8. The default weights have not been replaced so far.','',
          '## Why this change was tried','',
          'With the model of the previous round frozen, two batches of the original training set are each drawn 64 times at random. This checks the noise of the gradient in the output layer for the mean of α, without true parameters or a numerical reference.','',
          '| Batch | Gradient noise with 8 draws, RMS | Gradient noise with 32 draws, RMS | 32 / 8 |','|---|---:|---:|---:|']
    for batch,s in noise.items():
        a=s['8']['alpha_mean_gradient_noise_rms'];b=s['32']['alpha_mean_gradient_noise_rms']
        text.append(f'| {batch} | {a:.3f} | {b:.3f} | {b/a:.3f} |')
    text += ['', 'The random noise of the training signal does fall; this alone does not show that the accuracy on new data must improve.',
             '', '## Setup of the comparison','',
             '- The same starting weights, model, and standardization of the training set. 8,000 newly simulated observed curves per epoch, 40 epochs.',
             '- Seeds 30000–30039 for the new observations and 40000–40039 for the order of the batches; both branches have the same data and batches.',
             '- The only change is the number of likelihood draws in the ordinary ELBO, 8 / 32; this is not IWAE, and the KL weight does not change.',
             '- 32 draws need more computation, so they cannot be called better for the same computing budget.',
             '- Weights are saved by the validation ELBO with 64 draws; the final choice uses the ELBO of the observations with five random streams of 128 draws each.',
             '- Still only β and α are estimated, with known ρ/k. Training gets no true parameters and no reference posteriors; a prediction is one forward pass of the encoder, without curve-by-curve optimization.',
             '', '## Results for α on the new test set','',
             '| Version | Correlation | RMSE | Actual coverage of the 90% intervals |','|---|---:|---:|---:|']
    for n in labels:
        s=d['models'][n]['alpha']
        text.append(f"| {labels[n]} | {s['corr']:.4f} | {s['rmse']:.5f} | {s['cover90']:.2%} |")
    ref=d['pure_sir_alpha_reference']
    text.append(f"| Pure SIR, numerical reference | {ref['corr']:.4f} | {ref['rmse']:.5f} | {ref['cover90']:.2%} |")
    text += ['', '**The pure SIR reference has no neural correction and is not the exact posterior of the complete hybrid.** It has a nonzero error even under the model that generated the cases, so the encoder is not to blame for the whole error in recovering the truth.',
             '', '## Paired comparison','',
             'Paired bootstrap over the same test samples, 4,000 times; the intervals below do not include the variation from training again and play no part in the model choice.','']
    for name,s in d['paired_comparisons'].items():
        lo,hi=s['mse_bootstrap95'];cl,ch=s['coverage_bootstrap95']
        text.append(f"- {name}: MSE difference {s['mse_difference']:.8f}, 95% interval [{lo:.8f}, {hi:.8f}]; coverage difference {100*s['coverage_difference']:+.2f} percentage points, 95% interval [{100*cl:+.2f}, {100*ch:+.2f}].")
    text += ['', '## Choice on the validation set','', '| Candidate | Mean negative ELBO (lower is better) |', '|---|---:|']
    for n in labels:text.append(f"| {labels[n]} | {d['selection']['scores'][n]['mean']:.6f} |")
    text += ['', '## Checks and limitations','',
             f"- Largest mass at the grid boundary {ref['max_boundary_mass']:.3g}; largest change of an α mean between the coarse and the fine grid on the first 32 curves {ref['first32_max_mean_change_vs_coarse']:.3g}.",
             '- The tests of the ordinary ELBO and the posterior transformation passed; the common inference interface calls the encoder only once and does not change the weights.',
             '- Only one training seed and synthetic data; real cases and misspecified models were not tested.',
             '- No direct comparison with the results of the original three-parameter Colab. The default weights for inference were not changed.',
             '', f"Weights of the candidate chosen by validation: `{d['selection']['checkpoint']}`."]
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    names=['default','fresh','mc8','mc32'];titles=['Default','Fresh data','Continue: 8 draws','Continue: 32 draws']
    axs[0].bar(titles,[d['models'][n]['alpha']['rmse'] for n in names],color=['#8795a4','#648fa8','#28939c','#166178'])
    axs[0].axhline(ref['rmse'],ls='--',color='black',label='Pure SIR reference');axs[0].set(ylabel='Alpha RMSE',title='Point estimation');axs[0].legend(fontsize=8)
    axs[1].bar(titles,[100*d['models'][n]['alpha']['cover90'] for n in names],color=['#8795a4','#648fa8','#28939c','#166178'])
    axs[1].axhline(90,ls=':',color='black',label='Nominal 90%');axs[1].set(ylim=(0,100),ylabel='Coverage (%)',title='90% posterior intervals');axs[1].legend(fontsize=8)
    for ax in axs:ax.tick_params(axis='x',labelrotation=20)
    fig.tight_layout();fig.savefig(out/'alpha_sampling.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
