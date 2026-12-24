# 未知alpha与Brownian beta(t)的联合VAE

现在每条疫情的alpha未知，但在该疫情内保持常数。先验log(alpha)~N(log(0.2),0.2²)，沿用历史模型的alpha先验。beta(t)仍为Brownian log轨迹。rho=0.1、k=10、人口100000、初始感染20、beta波动幅度0.05仍已知。没有温度输入。

编码器直接输出121维联合高斯近似后验（120个beta初值/增量坐标和1个alpha坐标），精度矩阵I+UUᵀ的alpha行可与beta行相关，非两个独立后验。时序编码器和新增alpha输出头共同训练，旧初始网络冻结。SIR解码器使用抽样得到的未知alpha，不再使用固定0.2。

训练只用病例ELBO，不使用真实参数标签、MCMC教师或区间校准。新病例一次前向得到beta和alpha后验摘要及log尺度相关性。训练80轮，每轮2048条新模拟曲线；验证512条只按ELBO选第80轮，之后才生成2048条新测试曲线。

- beta轨迹RMSE：0.13440
- beta逐日90%区间覆盖率：66.34%
- alpha RMSE：0.04086
- alpha相关性：0.4273
- alpha90%区间覆盖率：43.60%
- 不看病例的alpha先验均值RMSE：0.04217

固定alpha旧模型在相同未知alpha数据上的结果保存在metrics.json，只是错误固定alpha的对照；不能把此前已知alpha数据上的覆盖率与本轮直接比较。本轮仅单训练种子和同机制模拟，beta与alpha更容易混淆，不能保证可识别性或准确后验。

First joint attempt: alpha coverage43.60% and beta coverage66.34% remain poor. This checkpoint is retained as a diagnostic baseline, not deployed as the default. A separate coupled-posterior candidate is trained and tested on new data.
