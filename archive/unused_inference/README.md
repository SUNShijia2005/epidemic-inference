# 停用的推断探索

`encoder_posterior.py` 使用训练曲线的数值后验教师；`refine_alpha.py` 在测试时逐曲线优化。这两条路线不属于当前只用 ELBO 且一次编码器推断的方案。

历史数据保存在 `results_alpha/` 与 `results_encoder/`，没有删除或改写。
如需重现实验，从本目录运行，并把项目 `src/` 加入 Python 搜索路径：

```bash
PYTHONPATH=../../src python encoder_posterior.py --help
```

归档测试可从项目根目录执行 `python archive/unused_inference/tests/check_direct_encoder.py` 或 `check_alpha_diagnostic.py`。
