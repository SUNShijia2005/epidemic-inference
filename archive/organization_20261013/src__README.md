# 代码导航

从项目根目录运行 `python run.py ...`，或 `python src/脚本名.py ...`。

| 要看什么 | 文件 |
|---|---|
| 一次编码器推断 | `infer_elbo_only.py` |
| SIR 与 Hybrid 基础模型 | `sir_hybrid_vae.py` |
| 两参数模拟器与纯 SIR 数值参考 | `experiment_alpha.py` |
| MLP 编码器与基础 ELBO | `train_elbo_only.py` |
| 当前可弯曲后验 | `train_curved_elbo.py` |
| 每轮新数据的对照 | `train_fresh_elbo.py` |
| 8 与 32 次抽样的对照 | `train_sampling_elbo.py` |
| 最新候选评价 | `evaluate_sampling_elbo.py` |
| 最新参数直线散点图 | `plot_parameter_recovery.py` |

`evaluate_*` 是各阶段评价，`summarize_*` 生成报告和图，`diagnose_*` 用于问题定位。`train_mixture_elbo.py` 是未采用为默认版本的混合后验候选。
`inspect_patterns.py`、`check_posterior_vs_grid.py` 服务于历史三参数 Hybrid，使用时注意 checkpoint 所属版本。

## 温度驱动 β(t) 的独立同模型对照

- `temperature_beta_vae.py`：共享生成器、温度公式、SIR 解码器与条件编码器。
- `train_temperature_beta.py`：仅用病例和温度训练普通 ELBO。
- `evaluate_temperature_beta.py`：验证集选择与新的测试集评价。
- `plot_temperature_beta.py`：温度示例、β(t) 恢复、参数散点图和报告。
- `predict_temperature_beta.py`：一次编码器推断温度驱动的 β(t)。
- `improve_temperature_beta.py`：固定数据与每轮新数据的继续训练对照，无参数监督。
- `evaluate_temperature_improvement.py`：先固定验证集选择，再评价全新测试数据。
- `plot_temperature_improvement.py`：新旧模型在同一批新曲线上的比较图及报告。
- `temperature_curved_vae.py`：单位雅可比的弯曲后验，保留原温度与 SIR 解码器。
- `train_temperature_curved.py`：高斯后验与弯曲后验在同一批新训练数据上的对照。
- `evaluate_temperature_curved.py`：验证后固定选择，在独立新测试集上评价。
- `plot_temperature_curved.py`、`predict_temperature_curved.py`：本轮图表、报告和一次编码器预测。

这里温度可观测，温度函数形式预设，未知参数为 β0、α、κ；暂不加入原 Hybrid 的自由神经残差。

## Brownian log β 的独立可行性实验

- `brownian_beta_vae.py`：随机轨迹先验、SIR 解码器、具有相关性的高斯增量后验和普通 ELBO。
- `experiment_brownian_beta.py`：训练、验证选模、独立测试与图表。
- `predict_brownian_beta.py`：只输入120天病例的回顾性轨迹估计。

固定其他参数和波动幅度，不使用温度；见 `results_brownian/README.md`。

Brownian extensions: `brownian_markov_vae.py` (failed coverage candidate), `brownian_precision_vae.py` (rank-24 information posterior), their `train_*` scripts, `check_brownian_coverage.py` (frozen-model confirmation), and `calibrate_brownian_intervals.py` (separate simulated-truth split conformal calibration).

- `refine_brownian_posterior.py`: same-family per-case mean-only / mean-and-precision observation ELBO optimization. No true beta or MCMC sample access.
- `evaluate_brownian_local.py`: post-optimization comparison against convergence-checked MCMC; does not read truth.

- `brownian_temporal_vae.py`: deployed temporal correction encoder, same Brownian prior and rank-24 posterior.
- `train_brownian_temporal.py`: same-budget MLP/temporal training and held-out evaluation.
- `brownian_fast_elbo.py`: ordinary ELBO with verified analytic decoder gradients and portable PyTorch fallback.
- `predict_brownian_beta.py`: defaults to the validation-selected temporal model; historical checkpoints remain explicit options.

- `continue_brownian_temporal.py`: three distinct stochastic continuation runs of the same temporal model.
- `evaluate_brownian_repeat.py`: validation-only selection followed by paired fresh testing and late-period diagnostics.

Joint-alpha implementation: `brownian_joint_vae.py` adds a121-dimensional joint posterior and an unknown-alpha SIR decoder; `brownian_joint_coupled.py` adds a determinant-one centered alpha-beta shear. `brownian_joint_elbo.py` retains ordinary ELBO with a verified analytic decoder and PyTorch fallback. `train_brownian_joint.py` and `train_brownian_joint_coupled.py` preserve the first attempt and revised candidate separately. Default prediction now selects the joint coupled model and returns alpha summaries as well as beta trajectories.

### Joint alpha/beta posterior upgrade

- `brownian_joint_flexible.py`: counts-only global encoder with learned joint precision scales and alpha-beta coupling.
- `brownian_joint_curved.py`: adds a centered quadratic, unit-Jacobian posterior transformation; exact KL, analytic means and numerical marginal quantiles.
- `train_brownian_joint_flexible.py` / `train_brownian_joint_curved.py`: train and select checkpoints using counts ELBO only. Neither opens a test file or scores parameter recovery.
- `evaluate_brownian_joint_upgrade.py`: freezes validation-based model choice and checkpoint hashes before generating the final test. Only this evaluation stage uses parameter truths for scoring.

No parameter-label supervision, MCMC teacher, interval calibration or per-case optimization is used. Joint-alpha prediction rejects the legacy calibration flag. Counts cover the entire 120-day series (retrospective smoothing).

### Repeated training-seed check

`train_brownian_joint_curved.py` accepts `--seed`, `--train-start`, validation/test seeds and `--out`; its original defaults are unchanged. The three-repeat protocol is in `results_brownian/joint_alpha_repeat/protocol.json`. Repeats share the frozen coupled warm start and change the new training stage's randomness and simulated cases.

`python run.py evaluate-brownian-joint-repeat` requires all three checkpoint selections to be complete, records their hashes before creating a fresh common test, and reports every run plus the previous/current references. It never changes the default checkpoint. Diagnostic grouping is prespecified; observed-case count thresholds come only from validation data. Ground-truth alpha groups are evaluation-only.
