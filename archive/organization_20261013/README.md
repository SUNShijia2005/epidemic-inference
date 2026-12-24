# Hybrid SIR VAE

The latest [three-seed stability check](results_brownian/joint_alpha_repeat/REPORT.md) reproduced the improvement on a new shared test set: alpha coverage79.44%–79.74%, beta83.14%–83.22%. This repeats the new training stage from a common warm start; it is not an end-to-end scratch replication. The default model is unchanged.

## Current Brownian model: curved joint posterior for unknown alpha and beta(t)

The default is `results_brownian/joint_iwae_20261013/wake/model.pt`, selected by counts-only validation before testing. It uses a reweighted wake encoder-training objective, retaining the same attention VAE, conditional posterior family, SIR decoder, priors and one-pass prediction. On 2048 fresh paired tests, alpha 90% coverage improves 81.05%→87.26%, beta pointwise coverage 84.32%→88.40%. Learned intervals widen, while interval scores improve by 6.5% and 2.8% respectively. Point-estimation RMSE is essentially unchanged and both intervals still under-cover 90%. No parameter labels, external posterior teacher, calibration, prediction-time weighting or local fitting. Same-budget ordinary continuation fails to improve; IWAE-DReG is retained as a separate unselected alternative. See the [current report](results_brownian/joint_iwae_20261013/REPORT.md). Earlier checkpoints remain available.

当前方案只估计 β、α，固定已知 ρ=0.10、k=10。训练只使用病例观测，当前采用重加权 wake 编码器更新；预测运行一次编码器。最新实验候选与默认模型分别保留。

## 新增：不使用温度的 β(t) 随机轨迹实验

先固定 α、ρ、k、初始条件和波动幅度，令 log β 按 Brownian 日增量变化，用病例学习整条轨迹的后验。训练仅用普通 ELBO，属于回顾性 smoothing。见 [实验说明](results_brownian/README.md) 和 [首轮结果](results_brownian/pilot/REPORT.md)。这是独立实验，不替换原模型。

第二轮已完成同预算继续训练与每轮新数据对照，见 [Brownian β 欠覆盖诊断](results_brownian/continuation/REPORT.md)。新测试集上覆盖率由70.13%提升至约74%，仍明显低于90%。

## 先看这几个文件

- **第二轮温度实验**：[弯曲后验与同预算高斯对照](results_temperature/curved/evaluation/REPORT.md)。同一批全新测试中，β(t) 区间覆盖率从上一轮模型的 79.99% 升至 83.88%，仍低于90%；点估计的额外收益有限。
- **温度实验的改进对照**：[新旧模型在同一批新测试数据上的比较](results_temperature/improvement/evaluation/REPORT.md)。每轮使用新模拟病例，β(t) RMSE 约降低 2.8%，但区间仍欠覆盖。
- **新增温度实验**：[β(t) 轨迹与测试结果](results_temperature/evaluation/REPORT.md)，假设温度可观测，生成与解码使用同一温度关系。
- **参数估计图**：[β、α、R₀ 真值与估计值](results_elbo/sampling_ablation/evaluation/parameter_recovery.png)
- **最新结果**：[实验报告](results_elbo/sampling_ablation/evaluation/REPORT.md)
- **新旧版本对比**：[中文 Word 文档](docs/Alpha_参数估计新旧版本对比.docx)
- **完整实验说明**：[模型、训练和历史结果](docs/EXPERIMENT_GUIDE.md)

最新 2,000 条曲线测试：候选模型的 α 相关性为 0.8846、RMSE 为 0.01896、90% 区间覆盖率为 88.75%。这是固定 ρ/k 的两参数模拟实验，不能与原三参数 Colab 的 0.616 作等条件比较。

## 文件放在哪里

| 位置 | 用途 |
|---|---|
| `run.py` | 常用操作的统一入口 |
| [src](src/) | 当前模型、训练、评价和绘图代码 |
| [results_elbo](results_elbo/) | 两参数实验的模型、指标、图和合成数据 |
| [results_temperature](results_temperature/) | 新的温度驱动 β(t) 对照实验 |
| [docs](docs/) | 文档和详细实验说明 |
| [notebooks](notebooks/) | 历史三参数 Colab 及配套说明 |
| [tests](tests/) | 当前模型与 Colab 对齐检查 |
| [archive](archive/) | 旧项目、备份和停用的探索 |
| [results_hybrid](results_hybrid/) | 历史三参数结果 |

## 常用操作

在项目根目录打开终端，使用已安装 PyTorch、NumPy、Matplotlib 的 Python 环境。

```bash
# 生成最新候选的参数散点图，读取保存结果，不重新训练
python run.py plot

# 使用当前默认模型推断
python run.py predict counts.npy

# 使用最新实验候选推断
python run.py predict counts.npy --checkpoint results_elbo/sampling_ablation/mc32/model.pt

# 查看训练选项
python run.py train-base --help
```

`counts.npy` 是 120 天病例数，形状为 `(120,)` 或 `(N, 120)`。命令中的相对路径以项目根目录为基准。

默认权重：`results_elbo/curved_hybrid/model.pt`。
最新候选：`results_elbo/sampling_ablation/mc32/model.pt`。
上述两参数默认权重保持不变；下面的温度模型是单独训练的新实验。

## 温度驱动 β(t) 的实验

这一独立对照输入病例和已观测温度，估计 β0、α、温度效应 κ；使用明确的温度公式与 SIR 解码，暂不含原 Hybrid 的自由神经残差。它没有替换旧模型。

在 1,000 条新曲线上，β(t) 日点 RMSE 为 0.04277，κ 相关性为 0.9377；但 β(t) 逐日 90% 区间只覆盖约 77.52%，α 相关性为 0.7581。说明能恢复部分时变信号，尚不能声称准确后验。

```bash
python run.py plot-temperature
python run.py predict-temperature observations.npz --output results_temperature/prediction.npz
```

输入文件含 `y` 和 `temperature` 两个数组，均为 120 天曲线。更多说明见 [温度实验说明](results_temperature/README.md)。

继续训练的独立比较使用全新 2,000 条测试曲线：原模型与新数据训练候选的 β(t) RMSE 分别为 0.04541、0.04413，90% 覆盖率分别为 79.48%、80.46%。这是小幅改善，仍未达到准确后验。与上一段的 1,000 条测试不同，应使用本段的新旧配对结果比较。候选不覆盖原权重，使用方式：

```bash
python run.py predict-temperature observations.npz --checkpoint results_temperature/improvement/fresh/model.pt --output results_temperature/improvement/prediction.npz
```

第二轮增加可弯曲后验，并设同预算高斯继续训练对照。独立新测试中，上轮模型与弯曲候选的 β(t) RMSE 为 0.07570、0.07384，α 相关性为 0.7788、0.7878；β(t) 区间覆盖率为 79.99%、83.88%。这一批极端曲线对 RMSE 影响较大，必须在同一测试集内比较。弯曲与同预算高斯的点估计误差几乎相同，主要收益在区间；不能声称已准确恢复后验。独立预测入口：

```bash
python run.py predict-temperature-curved observations.npz --output results_temperature/curved/prediction.npz
```

## 检查与历史记录

```bash
python tests/check_elbo_only.py
python tests/check_curved_elbo.py
python tests/check_mixture_elbo.py
python tests/check_colab_alignment.py
```

数据种子、训练约束及各阶段记录见 [实验记录](results_elbo/PROTOCOL.md)。历史报告中的脚本名现在位于 `src/`；原命令加上 `src/` 前缀即可从根目录运行。历史 Colab 的输出不代表最新两参数实验的输出。

## Brownian interval coverage update

See [posterior and calibration results](results_brownian/precision/REPORT.md). On 4096 fresh curves: previous 73.55%, new raw posterior 77.84%, independently calibrated intervals 89.93%. Calibration uses separate simulated beta truth; these are marginal coverage intervals, not corrected Bayesian credible intervals.

## Observation-only MCMC diagnosis

[20-case reference comparison](results_brownian/mcmc/reference/REPORT.md): four HMC chains per case, all pass the prespecified rank-Rhat/ESS checks. Truth is excluded from sampling and center/scale attribution. VAE interval posterior mass under the reference is 73.67%; swapping only the log-center gives 85.96%, only the log-SD gives 77.77%. This suggests mean error is a larger contributor in this small diagnostic set, with residual scale error. No VAE update or truth calibration is performed.

## Same-family observation-only local refinement

[Local refinement report](results_brownian/local_precision/REPORT.md): keeping the rank-24 posterior family unchanged, per-case observation ELBO optimization improves reference posterior mass from 73.67% to 85.83% (mean only) and 87.44% (mean plus precision). Standardized center RMS error falls from 1.004 to 0.110 and 0.062. Neither true beta nor MCMC samples enter optimization. This diagnoses a substantial amortized inference gap on the 20 cases; it does not update the encoder or establish new-case calibration.

## Current Brownian VAE: temporal encoder

The default `predict-brownian` command now uses the validation-selected temporal encoder. On 2048 fresh curves, raw interval coverage improves from78.23% to84.14%, compared with81.22% for equal-budget continued MLP training. Beta RMSE improves from0.13080 to0.12127. See [the model report](results_brownian/temporal/REPORT.md). Prediction remains one forward pass, without per-case optimization or calibration. Coverage remains below90%.

## Latest default: repeated temporal continuation

The default Brownian VAE now uses `results_brownian/temporal_repeat/seed157/model.pt`, selected by validation ELBO. [Three-seed continuation report](results_brownian/temporal_repeat/REPORT.md): on4096 fresh paired test curves, full-period coverage83.79% to84.24%, late60-day coverage80.30% to81.00%, and RMSE0.11567 to0.11436. The three continuation seeds give similar small gains. This is repeatability from the same warm start, not independent initializations; undercoverage remains. All results are uncalibrated, single-forward inference.
