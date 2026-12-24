# 温度驱动的 β(t) 实验

## 一句话说明

先假定温度可观测，传播率随温差按一个明确函数变化，再检验模型能否根据病例与温度反推出 β(t)。生成与拟合的机制保持相同。

`β(t) = β0 × exp[κ × (T(t) − T(0)) / 10]`

例如 β0=0.35、κ=-0.30 时，温度比第一天高 10°C，传播率变为约 0.259；低 10°C 时约为 0.472。模型不知道每条曲线的 β0、α、κ，需要自己估计。

## 这一步的范围

- 温度是已观测输入，没有温度测量误差；β0、α、κ 不是训练标签。
- α 在每条曲线内保持常数，β(t) 随温度变化。
- 温度关系是合成假设，不表示真实疾病一定遵循这个规律。
- 这是温度条件 SIR VAE 的独立对照，神经网络负责后验编码；暂不加原 Hybrid 的自由神经残差。
- 没有声称仅从病例就能恢复任意 β(t)，也没有声称学习了未知的温度响应函数。

## 常用文件

- [完整实验方案](PROTOCOL.md)
- [温度与病例生成示例](generation_example.png)
- 训练结果保存在 `seed11/`、`seed29/`。
- 评价完成后，轨迹图、参数图、报告与选择记录统一保存在 `evaluation/`。

从项目根目录运行 `python run.py train-temperature --seed 11` 或 `--seed 29`。
训练完成后运行 `python run.py evaluate-temperature`，再运行 `python run.py plot-temperature`。
重新运行已使用过种子的评价不算新的独立测试。

推断入口：`python run.py predict-temperature observations.npz --output results_temperature/prediction.npz`。
输入文件需要 `y`（病例）和 `temperature`（摄氏温度）两个数组，形状均为 `(N, 120)` 或 `(120,)`。
