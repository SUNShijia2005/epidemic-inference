# Experiment with temperature-driven β(t)

## In one sentence

Assume that the temperature is observed and that the transmission rate follows the temperature difference by an explicit function, then test whether the model can recover β(t) from cases and temperature. Simulation and fitting use the same mechanism.

`β(t) = β0 × exp[κ × (T(t) − T(0)) / 10]`

For example, with β0=0.35, κ=-0.30, a temperature 10°C above that of the first day gives a transmission rate of about 0.259; 10°C below gives about 0.472. The model does not know β0, α, κ of a curve and has to estimate them.

## Scope of this step

- The temperature is an observed input without measurement error; β0, α, κ are not training labels.
- α is constant within each curve, β(t) changes with the temperature.
- The temperature relation is an assumption for the simulation and does not mean that real diseases follow it.
- This is a separate control, an SIR VAE conditional on temperature, in which a neural network encodes the posterior; the free neural residual of the original hybrid is left out for now.
- It is not claimed that any β(t) can be recovered from cases alone, nor that an unknown temperature response was learned.

## Main files

- [Full protocol](PROTOCOL.md)
- [Example of generated temperature and cases](generation_example.png)
- The training results are in `seed11/` and `seed29/`.
- After the evaluation, the figures of paths and parameters, the report, and the record of the choice are all in `evaluation/`.

From the project root, run `python run.py train-temperature --seed 11` or `--seed 29`.
After training, run `python run.py evaluate-temperature`, then `python run.py plot-temperature`.
Running the evaluation again with a used seed is not a new independent test.

Entry point for inference: `python run.py predict-temperature observations.npz --output results_temperature/prediction.npz`.
The input file needs the two arrays `y` (cases) and `temperature` (in °C), both with shape `(N, 120)` or `(120,)`.
