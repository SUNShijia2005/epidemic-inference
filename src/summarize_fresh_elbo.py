"""Report the preregistered fresh-observation ablation without changing selection."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    out=Path('results_elbo/fresh_ablation/evaluation')
    d=json.loads((out/'evaluation.json').read_text())
    labels={'hybrid_original':'Hybrid (original)','hybrid_fixed':'Hybrid (continued on fixed data)',
            'hybrid_fresh':'Hybrid (new data in every epoch)','matched_original':'Pure SIR (original)',
            'matched_fixed':'Pure SIR (continued on fixed data)','matched_fresh':'Pure SIR (new data in every epoch)'}
    selected=d['selection']['selected']
    text=['# Single-factor comparison: new training curves in every epoch','',
          f"Chosen in advance on the validation set: **{labels[selected]}**. The table shows 2,000 new curves generated afterwards (seed 12103).",
          '', '**Conclusion: new training curves improve the center slightly but not the interval coverage, so this is not a complete solution.**',
          'The candidate weights are kept separately, and the default weights for inference were not replaced. Training used no true parameters and no reference posteriors.',
          '', '## Changes and constraints','',
          '- The only factor compared: keep using the original 8,000 curves, or generate 8,000 new curves in every epoch.',
          '- The same starting weights, structure, standardization, optimizer schedule, 60 epochs, and ordinary ELBO with 8 draws.',
          '- The two unknown physical parameters are still β and α; ρ=0.10, k=10 are known constants.',
          '- Training receives only the observed curves. The true parameters are used only in the final evaluation, the grid reference only for the diagnosis after training.',
          '- The test is still one forward pass of the encoder, without curve-by-curve optimization and without adjusted interval widths.',
          '- The hybrid keeps the decoder of neural network + SIR; the pure SIR is a diagnostic control.',
          '', '## Results for α on the new test set','',
          '| Model | Correlation | RMSE | 90% coverage |','|---|---:|---:|---:|']
    for n in labels:
        s=d['models'][n]['alpha']
        text.append(f"| {labels[n]} | {s['corr']:.4f} | {s['rmse']:.5f} | {s['cover90']:.2%} |")
    s=d['pure_sir_alpha_reference']
    text.append(f"| Pure SIR, numerical reference | {s['corr']:.4f} | {s['rmse']:.5f} | {s['cover90']:.2%} |")
    text += ['', 'The numerical reference is the same model only for the pure SIR; it is not the exact posterior of the complete hybrid.',
             '', '## Difference between new and fixed data','',
             'Paired bootstrap over the same test curves, 4,000 times; the 95% intervals describe only the variation of the test differences and play no part in the model choice.',
             'MSE differences below zero mean that the point estimates are better with new data in every epoch; coverage differences are in percentage points.','']
    for kind in ['matched','hybrid']:
        s=d['fresh_minus_fixed'][kind];lo,hi=s['mse_difference_bootstrap95'];cl,ch=s['coverage_difference_bootstrap95']
        text.append(f"- {kind}: MSE difference {s['mse_difference']:.7f}, 95% interval [{lo:.7f}, {hi:.7f}]; coverage difference {s['coverage_difference']*100:+.2f} percentage points, 95% interval [{cl*100:+.2f}, {ch*100:+.2f}].")
    text += ['', '## Additional check of the posterior center','',
             'RMS difference between the α posterior mean of the encoder and that of the numerical reference, in units of the reference standard deviation of α. Smaller = closer to the reference center.','']
    ref=np.load(out/'alpha_reference.npz')
    center={}
    for name in labels:
        p=np.load(out/(name+'.npz'))
        center[name]=float(np.sqrt(np.mean(((p['mean'][:,1]-ref['mean'])/ref['sd'])**2)))
        text.append(f'- {labels[name]}: {center[name]:.3f}.')
    d['reference_center_error_rms']=center
    (out/'evaluation.json').write_text(json.dumps(d,indent=2))
    text += ['', '## Basis of the choice on the validation set','', '| Candidate | Mean negative ELBO over five random streams (lower is better) |', '|---|---:|']
    for n in ['hybrid_original','hybrid_fixed','hybrid_fresh']:
        text.append(f"| {labels[n]} | {d['selection']['scores'][n]['mean']:.6f} |")
    text += ['', '## Limits of the interpretation','',
             '- This comparison has one training seed; the paired intervals do not include the variation from training again.',
             '- New curves also increase the number of independent training samples, so it cannot be claimed that a different sampling order alone helps.',
             '- All data are still synthetic cases from an SIR model with constant parameters; real data and interventions were not tested.',
             '- Even the numerical reference cannot recover the generating parameters exactly from every noisy curve; an accurate posterior has an estimation error too.',
             '- These two-parameter results must not be passed off as results of the original three-parameter Colab.',
             '', 'Detailed records: `selection.json`, `evaluation.json`; for the diagnosis behind this, see `../../diagnosis/REPORT.md`.']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')
    fig,axs=plt.subplots(1,3,figsize=(12,3.8))
    allvalues=np.concatenate([np.load(out/(name+'.npz'))[field][:,1] for name in ['hybrid_original','hybrid_fixed','hybrid_fresh'] for field in ['truth','mean']])
    limits=(float(allvalues.min())-.01,float(allvalues.max())+.01)
    for ax,name,title in zip(axs,['hybrid_original','hybrid_fixed','hybrid_fresh'],['Original Hybrid','Fixed data, continued','Fresh data each epoch']):
        p=np.load(out/(name+'.npz'));m=d['models'][name]['alpha']
        ax.scatter(p['truth'][:,1],p['mean'][:,1],s=5,alpha=.3,color='#167d9a')
        ax.plot(limits,limits,'k--',lw=1)
        ax.set(xlabel='Generating alpha (evaluation only)',ylabel='Encoder posterior mean',title=f"{title}\nRMSE {m['rmse']:.5f} | coverage {m['cover90']:.2%}",xlim=limits,ylim=limits)
    fig.tight_layout();fig.savefig(out/'alpha_fresh_comparison.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
