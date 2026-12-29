"""Present completed diagnostic evidence without changing any model."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path('results_brownian/audit_20261012')

def main():
    simple=json.loads((OUT/'simple_sir.json').read_text());decoder=json.loads((OUT/'decoder_audit.json').read_text());local=json.loads((OUT/'joint_inference_diagnostic.json').read_text());integ=json.loads((OUT/'integration.json').read_text())
    data=np.load(OUT/'simple_sir_data.npz');numerical=np.load(OUT/'integration_curves.npz')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    fig,ax=plt.subplots(1,3,figsize=(15,4.8));fig.subplots_adjust(top=.76,bottom=.2,wspace=.3)
    truth=data['truth'][:,1];mean=data['vae_mean'][:,1];ref=data['reference_mean']
    ax[0].scatter(truth,mean,s=10,alpha=.3,color='#168b97');lim=[min(truth.min(),mean.min())*.95,max(truth.max(),mean.max())*1.02]
    ax[0].plot(lim,lim,'--',color='#243b53');ax[0].set(xlabel='True recovery rate alpha',ylabel='VAE posterior mean',title='Constant-SIR parameter recovery')
    ax[1].scatter(ref,mean,s=10,alpha=.35,color='#168b97');ax[1].plot(lim,lim,'--',color='#243b53');ax[1].set(xlabel='Numerical posterior mean',ylabel='VAE posterior mean',title='Compare with same-model reference')
    i=np.arange(512);width=(data['vae_hi'][:,1]-data['vae_lo'][:,1])/(data['reference_hi']-data['reference_lo'])
    ax[2].hist(width,bins=30,color='#168b97',alpha=.7);ax[2].axvline(1,ls='--',color='#243b53');ax[2].set(xlabel='VAE interval width / reference width',ylabel='Epidemics',title='Interval widths are close')
    fig.suptitle('Frozen VAE audit on 512 new constant-SIR epidemics',fontsize=18,weight='bold',y=.96)
    fig.text(.5,.86,f"Alpha: VAE coverage {simple['vae']['coverage90']:.2%}, RMSE {simple['vae']['rmse']:.4f}; numerical reference coverage {simple['numerical_posterior']['coverage90']:.2%}, RMSE {simple['numerical_posterior']['rmse']:.4f}",ha='center',fontsize=11)
    fig.text(.5,.055,'Constant beta and alpha; known reporting/noise settings. Reference used only for evaluation, never as a training target.',ha='center',fontsize=10)
    for a in ax:a.grid(alpha=.15)
    fig.savefig(OUT/'simple_sir_audit.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.8));fig.subplots_adjust(top=.78,bottom=.2,wspace=.25)
    for key,label,style in [('reference','High-accuracy ODE','-'),('euler2','Current: 2 Euler steps/day','--'),('euler16','16 Euler steps/day',':')]:ax[0].plot(numerical[key][0],ls=style,label=label)
    ax[0].set(xlabel='Day',ylabel='Expected reported cases',title='First preselected prior trajectory');ax[0].legend(fontsize=9)
    steps=np.array([2,4,8,16,32,64]);err=np.array([integ['euler_substeps'][str(s)]['mean_relative_L1'] for s in steps])*100
    ax[1].plot(steps,err,'o-',color='#168b97');ax[1].set(xlabel='Euler steps per day',ylabel='Mean relative curve L1 error (%)',title='Numerical error across 16 fixed trajectories',xscale='log');ax[1].set_xticks(steps,steps)
    fig.suptitle('SIR numerical integration accuracy needs attention',fontsize=18,weight='bold',y=.96)
    fig.text(.5,.07,'Same parameters and daily beta paths; DOP853 reference. This is not a parameter-estimation error or a coverage correction.',ha='center',fontsize=10)
    for a in ax:a.grid(alpha=.15)
    fig.savefig(OUT/'integration_audit.png',dpi=170);plt.close(fig)
    (OUT/'REPORT.md').write_text(f'''# 2026-10-12: check of the VAE / SIR code and the sources of error

## Conclusion

1. **The simple SIR with constant parameters is not impossible to estimate.** On 512 newly simulated outbreaks (519001), the frozen pure SIR VAE has a correlation of {simple['vae']['correlation']:.3f}, an RMSE of {simple['vae']['rmse']:.5f}, and a 90% coverage of {simple['vae']['coverage90']:.2%} for the recovery rate; the numerical posterior reference of the same model has an RMSE of {simple['numerical_posterior']['rmse']:.5f} and a coverage of {simple['numerical_posterior']['coverage90']:.2%}. The two coverages happen to be equal in this batch, which does not mean that the posteriors are identical; the sampling interval contains 90%.
2. **The remaining error of the simple SIR looks like an error of the center; the intervals cannot simply be called too narrow.** The median ratio of VAE to reference interval width is {simple['median_vae_to_reference_interval_width']:.3f}; the RMS error of the posterior mean, in units of the reference standard deviation, is {simple['posterior_mean_error_in_reference_sd_rms']:.3f}. Even the numerical posterior has a recovery error, since noisy cases do not guarantee exact recovery of each generated value.
3. **The encoder of the current time-varying VAE still leaves room for optimization.** On another 16 new case series, with covariance and curvature fixed and the posterior center adjusted by the ELBO of the cases only, the ELBO improves for 16/16 series by more than twice the paired MC standard error; the mean gain is {local['arms']['mean_only']['mean_elbo_improvement']:.3f} nats. When the base scale of the Gaussian may change as well, the mean gain is {local['arms']['mean_and_scales']['mean_elbo_improvement']:.3f} nats. This only shows room for local optimization. It does not mean that all causes of the low coverage are known, that the exact posterior was found, or that the coverage improved. No improvement was picked by the true values of these 16 series.
4. **SIR numerical integration needs to be improved.** On 16 prior paths fixed in advance, the expected case curve from Euler with 2 steps per day differs from an accurate continuous SIR solution by a relative L1 error of {integ['euler_substeps']['2']['mean_relative_L1']:.2%} on average and {integ['euler_substeps']['2']['max_relative_L1']:.2%} at most. With 16 steps the average is {integ['euler_substeps']['16']['mean_relative_L1']:.2%}, with 64 steps {integ['euler_substeps']['64']['mean_relative_L1']:.2%}. This is a discretization error of the case curve, not a parameter error and not a gap in coverage. The old experiments used the same discrete 2-step model for simulation and fitting, so the earlier low coverage cannot be attributed directly to this error.

## Bug checks and fixes made

- A separate NumPy SIR agrees with the current PyTorch decoder element by element (largest difference of the means this time: {decoder['independent_numpy_vs_torch_max_mean_abs_error']:.3g}).
- A separate negative binomial PMF differs from the C++ likelihood by at most {decoder['independent_NB_vs_compiled_max_loglik_abs_error']:.3g} in absolute value; finite-difference checks of the gradients for the initial beta, several beta increments, and alpha show a largest scaled error of {decoder['finite_difference_max_scaled_gradient_error']:.3g}.
- The checks of the joint posterior KL, the unit Jacobian, the gradients with nonzero curvature, the moments and intervals, and the single encoder call passed. This holds only for the samples/paths covered and does not guarantee that all code is free of bugs.
- **Fixed: the C++ likelihood interface lacked checks of shape/batch size/finite values.** Before, the low-level code could not know the bounds if a wrong array was passed; now invalid input is rejected before it enters C++. The computation for valid training and inference input is unchanged, so this does not explain the low coverage.
- This round did not change the production weights, the default prediction model, the priors, or the interval quantiles. The integrator was not swapped silently either; a new integrator changes the likelihood and needs separate verification and new training.

## Reliability and limits of the numerical reference

Numerical reference for the constant SIR: standardized latent variables in ±6, 501×501 grid; the first 32 checked with 751×751. Largest boundary mass {simple['numerical_checks']['max_boundary_mass']:.3g}, largest change of a posterior mean {simple['numerical_checks']['max_mean_difference_501_751']:.3g}, largest change of an interval endpoint {simple['numerical_checks']['max_interval_endpoint_difference_501_751']:.3g}. The reference still has a discretization error from the grid, so the coverage holds only for this resolution.

The constant SIR has only the constants beta and alpha as unknowns, so it must not be passed off as a reference for the complete Brownian beta(t) model. The coverage of about 80%/83% in the Brownian results belongs to a different task than the simple SIR results here, so the two cannot be compared as models for the same task.

The local ELBO adjustment is for diagnosis only. It is not a method to deploy, not a new VAE result, and not a teacher for training the encoder. `joint_diagnostic_counts.npy` is the only observed input to the optimization; no true parameter values were read. The hash of the model was confirmed to be unchanged.

## Priorities for the next step

First set up a separate verification of an accurate SIR solver, then test in a single-factor comparison how the integration accuracy affects training and recovery, with the original model kept as control. After that, improve learning for the observed error of the encoder center instead of widening intervals by hand for groups defined by the truth. Whether the Brownian model also has a major error in the posterior shape needs a reference under the same model; the present evidence does not show a single cause.

All true values and numerical references serve only for the scores of this check; they never entered training or calibration. From now on this new batch counts as diagnostic data, and the final evaluation of later models must use a new independent test set.

[Figure for the simple SIR](simple_sir_audit.png) · [figure on integration accuracy](integration_audit.png)
''')
    print('Report and two diagnostic figures saved.')

if __name__=='__main__':main()
