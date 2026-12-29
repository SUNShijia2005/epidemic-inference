# β(t) and unknown α: joint training of the encoder

This round changes the training of the VAE itself. The two earlier encoder layers of the original model had always been frozen, with the gradient cut explicitly in the forward pass. A switch joint_training, off by default, now lets gradients pass through these two layers, which are trained jointly with a smaller learning rate. The prediction and the posterior family are unchanged; old checkpoints behave as before.

## Fair comparison and separation of information

original is the frozen existing model; heads trains the same model further with the earlier layers frozen; joint also trains the earlier encoder layers. Both training arms start from the same weights and use the same new cases and random seeds, 1024 series per epoch, 80 epochs, 32 likelihood draws; the generative model, the priors, the ordinary ELBO, and the interval quantiles are unchanged. The input is 120 days of observed cases only: no true α/β, hidden states, noise-free case means, numerical posteriors, or calibration with the truth. No outbreak is optimized separately.

New training seeds 610000–610079; validation seed 620001. The checkpoint of each arm is chosen by the validation ELBO (including epoch 0), then one of the three by the validation ELBO with 256 draws; the 2048 case series with test seed 630001 were generated only after the hashes had been frozen. The true values are used only in this script, for evaluation and figures.

## New test set

|Version|Parameter|RMSE↓|90% interval coverage|Mean interval width|Interval score↓|
|---|---|---:|---:|---:|---:|
|original|alpha|0.03432|79.39%|0.08692|0.15262|
|original|beta|0.12256|82.92%|0.25771|0.41402|
|heads|alpha|0.03412|80.03%|0.08739|0.15063|
|heads|beta|0.12210|83.29%|0.25821|0.41041|
|joint|alpha|0.03399|80.27%|0.08721|0.14975|
|joint|beta|0.12136|83.73%|0.26002|0.40462|

Validation negative ELBO: {'original': 333.35840225219727, 'heads': 333.31558990478516, 'joint': 333.161940574646}. Chosen on the validation set: **joint**.

The bootstrap of the coverage resamples whole outbreaks; for β it is marginal coverage by day, not simultaneous coverage of the whole path. For confidence intervals of the paired RMSE changes and the coverage by period, see metrics.json. There is only one training seed and the simulations use the same mechanism as the training, so no performance on real epidemics can be claimed. The figure always shows the first 3 test β curves.

## Version in use

The default prediction now uses `joint/model.pt`, chosen on the validation set. The old curved weights are fully kept. The improvement is small and the 90% intervals still cover clearly too little; this round does not claim to have solved the problem. The checks of the gradient flow, the original posterior computation, and the native interface passed.
