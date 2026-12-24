# 当前时序VAE继续训练：三随机种子重复

保持架构、Brownian先验、固定物理参数、秩24后验和普通ELBO不变。从相同当前默认权重出发，以151/157/163三个随机种子继续训练，各60轮、每轮2048条新模拟病例。随机种子改变模拟数据、排列和Monte Carlo抽样；这检验继续训练的随机性，不是从头独立初始化的稳定性。学习率0.0001退火至0.00001。只有时序编码器更新。

验证集1024曲线（149001），各组都包含未继续训练的原模型。各组先按32次抽样的验证ELBO选权重，最终在同一验证集使用独立随机流和128次抽样复核排序（未使用测试集）。最终验证负ELBO：{'previous': 333.3875427246094, 'seed151': 333.2394275665283, 'seed157': 333.2320566177368, 'seed163': 333.2345724105835}，选中seed157。选择落盘后才生成4096条新测试曲线（149003）。真β只在测试评价使用；没有参数监督、MCMC教师、真值校准或逐病例优化。推断仍为一次前向计算。

|模型|全程RMSE|全程90%覆盖率|后60天RMSE|后60天覆盖率|后60天区间宽度|
|---|---:|---:|---:|---:|---:|
|previous|0.11567|83.79%|0.15416|80.30%|0.27688|
|seed151|0.11443|84.20%|0.15249|80.91%|0.27821|
|seed157|0.11436|84.24%|0.15239|81.00%|0.27966|
|seed163|0.11439|84.24%|0.15242|81.00%|0.27909|

paired_changes.json提供按整条曲线bootstrap的配对变化区间，避免把120天当独立样本。metrics.json包含每30天结果与log中心误差。所有模型在同一测试集上比较，不与前一轮不同测试集的数字直接相减。不能将这三个继续训练随机种子的结果推广成所有初始化或真实数据上的稳定保证。

## Interpretation

All three continuation seeds improve the paired test modestly: full90% coverage84.20% to84.24%, late60-day coverage80.91% to81.00%. The validation-selected seed157 raises late coverage by0.700 percentage points (paired curve-bootstrap95% interval0.589 to0.808 points) and reduces late RMSE0.15416 to0.15239. Late log-center RMSE falls0.27825 to0.27412 while mean interval width rises0.27688 to0.27966; thus both the center and scale change. The selected seed was not chosen by test performance.

This establishes a small repeatable benefit of stochastic continuation from this shared checkpoint, not convergence to the optimum or robustness across independent initializations. The remaining late-period coverage of about81% is still far below90%; more training alone has not resolved undercoverage.

The selected weights are now the default for `predict-brownian`. Existing checkpoints remain intact. Predictions still use a single forward computation and return only raw posterior summaries unless an explicit legacy calibration is requested.

Default CLI reload was checked against saved test predictions and passed; only raw posterior fields are returned.
