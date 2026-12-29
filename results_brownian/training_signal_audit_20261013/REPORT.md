# Check of the training signal of the original VAE

This round changes no production weights and adds no post-processing of predictions. Newly simulated cases are used to check the training signal and the earlier small refinement experiment that failed. All optimization uses the cases only, without true parameters or reference posteriors.

## Weak point found in the design of the experiment

The earlier diagnosis that local optimization helps used 1000 steps, but the refinement experiment ran only 8 steps of local optimization per batch and then let the network learn the result. The failure of the latter does not mean that the improvement of the former can never be learned.

This time the two are compared directly on the same 32 new outbreaks:

- 8 steps: the mean ELBO of the observations improves by 0.02911 nats per outbreak, with a paired Monte Carlo standard error of 0.00257.
- After 256 steps the gain is 0.39759, standard error 0.00333, about 13.7 times that of 8 steps.
- This measures the training objective, not the accuracy of the parameters or the coverage. It is one fixed batch, so it does not represent an overall gain, and it does not show that 256 steps have converged.

The result after 8 steps is somewhat better, but the gradient of the added learning term has norm 115.23 against 26.94 for the original ELBO gradient, a ratio of 4.28. The cosine between the two gradients is 0.742, neither fully aligned nor opposed. After adding them with equal weight and global clipping, the raw gradient is multiplied by about 0.073. With this weighting the shallow local result has a strong influence on the update. This design should be corrected, but it cannot be claimed to be the cause of every failure.

## Simple explanations that are not supported

On the fixed first batch of 64 outbreaks, the direction of the mean gradient is fairly stable with both 32 and 256 draws: the median cosine between independent gradients is 0.958 with 32 draws and 0.995 with 256; for the alpha head about 0.998 and 1.000. More draws reduce the noise, but this does not show that more draws alone would solve the low coverage. The noise level differs in other batches; for details see results.json.

In 8 batches with 8 checks each, the original training gradient always triggered clip=10. Frequent clipping should be watched, but Adam rescales adaptively, so the clipping factor is not the same as a smaller learning rate, and this is no reason to remove the clipping.

## Conclusion

The most concrete finding so far: the previous training change did not really test learning from a well optimized local result, because 8 steps of local optimization are too few while the gradient of the added term is strong. Next time, first make sure that the local objective improves enough, then check whether the weight of the added term is suitable, and compare with the same computing budget and new validation cases. Predictions stay one forward pass of the VAE; these local diagnostic results must not be presented as results of the main model.

No bug in a formula was found that would explain all of the low coverage. The production model is unchanged in this round, and the conclusions do not extend to sources of error that were not checked.
