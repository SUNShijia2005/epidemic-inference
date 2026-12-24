# 同一后验形式下的逐病例ELBO优化

固定已有20条病例，不读取真实β，不读取校准器。训练仅由病例负二项似然和Brownian标准正态增量先验构成；MCMC样本仅在所有优化结束后用于比较，既不是教师也不是选模标准。

对照：原始编码器；仅优化后验均值；同时优化均值和秩24精度矩阵。分布始终为 N(mu,(I+UUᵀ)^(-1))，U有24列，未增加后验表达能力。每病例有独立参数、无共享训练参数。两组各1500步、每步32个对偶样本；均值使用初始后验尺度预条件，优化目标仍是普通ELBO。

每病例只按观测ELBO在0/500/1000/1500步中选取；使用独立Monte Carlo流评分。最终报告另用未参与选模的抽样流评价。似然值与自定义反向梯度都已与PyTorch原模型核对。20条MCMC参考均通过既定收敛检查。

|方法|平均负ELBO↓|区间包含的参考后验概率|中心偏差/参考标准差(RMS)↓|log标准差比(中位数)|
|---|---:|---:|---:|---:|
|initial|349.616|73.67%|1.004|0.960|
|mean_only|345.608|85.83%|0.110|0.960|
|mean_and_precision|345.061|87.44%|0.062|0.978|

这里的概率是区间包含多少MCMC参考后验样本，不是真实β的覆盖率；没有读取真实β。图固定展示前6例，黑色为MCMC、橙色为原始编码器、蓝色为联合局部优化。分时段、时间相关性和逐病例结果见comparison.json及per_case.json。

局部优化需要每条新病例额外迭代，不等于一次编码器推断已改进。本轮不证明全局最优或总体校准，也不构成独立新病例测试。若同一后验形式在局部优化后更接近参考，支持编码器摊销推断尚有差距；剩余差距仍可能来自优化误差、受限后验形式和Monte Carlo误差。

## Interpretation and next experiment

The same variational family can place its center much closer to the reference when optimized on the observed case: standardized RMS center error decreases from1.004 to0.110 with mean-only optimization and to0.062 with joint optimization. This supports a substantial amortized inference gap on these cases, rather than the discrepancy being entirely unavoidable under the chosen family. Mean-only refinement improves reference mass to85.83%; joint refinement reaches87.44%, still below90%, with the last30 days at84.68%.

No truth or MCMC teacher was used. The remaining discrepancy cannot be uniquely assigned to the variational family because global optimization was not established. The natural next experiment is an encoder initialized, short iterative ELBO refinement on newly fixed cases, comparing both inference cost and posterior quality. It must be described as additional per-case optimization, not improved one-pass VAE inference.
