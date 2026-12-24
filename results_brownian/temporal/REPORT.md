# VAE编码器正式改进：一次前向推断

保留Brownian log β先验、固定其他物理参数、SIR解码器、秩24精度高斯后验和普通ELBO。新增膨胀卷积时序编码器，读取病例水平、相邻变化、局部平滑值、累计病例、时间位置以及旧编码器初值，直接输出轨迹中心与精度因子的修正。所有附加输入均由病例或固定时间网格计算，无额外观测信息。

旧权重作为冻结初始网络；新时序网络由普通ELBO训练。预测只是固定计算图的一次前向传播，不运行SIR、不做优化、不读取MCMC或真值、不使用校准器。训练中的C++函数仅加速原SIR似然和梯度，已与PyTorch逐项核对，不做采样或教师指导。

同预算对照：原MLP继续训练与新时序网络各100轮，每轮同一批2048条新病例、相同排列和Monte Carlo流、16次抽样、批量64。优化设置相同；参数数量和墙钟时间不同。验证集512条（130001）只按负ELBO选权重，并包括原模型。验证分数：{'original': 326.72237396240234, 'continued_mlp': 325.20736503601074, 'temporal': 324.11327362060547}；选中：temporal。之后才生成2048条新测试曲线（130003），真实β仅用于评价。

|模型|β RMSE↓|90%原始区间覆盖率|平均宽度|
|---|---:|---:|---:|
|original|0.13080|78.23%|0.17958|
|continued_mlp|0.12763|81.22%|0.18832|
|temporal|0.12127|84.14%|0.19376|

所有结果均来自一次编码器推断。没有真值校准、MCMC后处理或逐病例优化。图固定显示前6条测试曲线。结果仍是单训练种子、同机制模拟，不能证明真实数据表现或准确后验。参见metrics.json中的分时段覆盖率、曲线bootstrap区间及批量推断时间。

## Previously used reference cases (diagnostic only)

Single-forward outputs compared against the old20-case MCMC set; this set is not a fresh generalization test and was not used for selection or supervision. No truth was read.

```json
{
  "original": {
    "reference_mass": 0.7366633333333333,
    "standardized_center_rms": 1.0038192766257592,
    "median_log_sd_ratio": 0.9600211692338256
  },
  "continued_mlp": {
    "reference_mass": 0.7867357291666667,
    "standardized_center_rms": 0.8399444048207498,
    "median_log_sd_ratio": 0.9703055492713533
  },
  "temporal": {
    "reference_mass": 0.8246505208333332,
    "standardized_center_rms": 0.4665341339842389,
    "median_log_sd_ratio": 0.9562930131879471
  }
}
```

## Deployment and checks

The default `predict-brownian` entry now loads `results_brownian/temporal/temporal/model.pt`, selected at epoch91 by validation ELBO. Existing historical checkpoints remain untouched. The default CLI was run on held-out input and its saved outputs match the evaluation outputs; only raw posterior mean and intervals are returned. Tests cover exact initial-model behavior, likelihood values/gradients, one forward pass, frozen backbone, and the portable PyTorch objective fallback.

The new encoder lowers fresh-test beta RMSE by about7.3% relative to the original, and improves uncalibrated coverage by5.91 percentage points. Equal-budget continued MLP training improves less. Batched CPU inference on2048 curves took about2.91seconds for temporal versus0.23seconds for the original; these are single-run measurements, not a controlled latency benchmark. The improvement has a computation cost and still falls short of90% coverage.
