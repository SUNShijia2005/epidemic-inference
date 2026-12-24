# 当前成果 · 2026-10-14

## 网页测试用 notebook

给老师使用 [轻量版 notebook](../deliverables/VAE_Colab_Light.ipynb) 和 [测试包](../deliverables/VAE_Test.zip)。运行时上传压缩包。确认集指标与三张图重新计算，差异表和 verification.json 保留原核对容差及结果。

## 给老师的 VAE 测试包 · 2026-11-28

[VAE_Test.zip](../deliverables/VAE_Test.zip) 内附一页 Word 运行说明。在解压目录执行 `python run.py` 测试一条病例序列，或执行 `python run.py --report` 重算 notebook 的三张结果图。

## 研究文稿 · 2026-11-24

[英文研究文稿 Word](../docs/Counts_Only_Epidemic_Inference_Manuscript.docx)：Introduction、Methods、实验设计与已有结果；局限集中于文末一段。当前详细 Colab 已更新：[原链接](https://colab.research.google.com/drive/1Tx0Y_0ytSsuwxHjpK_IyQUL6ZPKCIff-) · [notebook 副本](../notebooks/Hybrid_SIR_VAE_Project_Report_current.ipynb)。此次仅整理文稿，模型与实验结果未变。

## 新增：老师要求的正弦与阶梯测试

[β(t) 真实曲线与估计曲线](figures/04_beta_sine_step.png) · [PDF](figures/04_beta_sine_step.pdf) · [结果说明](../results_brownian/beta_shapes_20261014/REPORT.md)

这张新图使用**默认 wake 模型**，没有重新训练；每种形状一个预先固定的例子。正弦两端高估，阶梯突变被平滑，不能作为已成功恢复的成果。

## 之前的参数恢复图

- [全部参数：β(0)、β(60)、α、R(0)、R(60)](figures/01_all_parameters.png) · [PDF](figures/01_all_parameters.pdf)
- [R(t) 真实曲线与估计曲线](figures/02_R_trajectories.png) · [PDF](figures/02_R_trajectories.pdf)
- [α 改进前后对比](figures/03_alpha_before_after.png) · [PDF](figures/03_alpha_before_after.pdf)

以上是最新 **α-priority 候选**的结果。总图使用 4,096 个独立确认样本；R 曲线取固定的前三个样本。两张 β 图已排在一起，总图没有底部大段说明。

## 现在的结论

α 的误差比默认模型下降约 1.23%，但散点向中间收缩的问题仍在。β 整条曲线误差略升约 0.14%，未通过预设的严格保留性能标准，因此默认模型没有更换。

| 同一批 4,096 样本 | 默认 wake | α-priority 候选 |
|---|---:|---:|
| α RMSE | 0.033611 | 0.033197 |
| α 90% 区间覆盖率 | 88.45% | 88.87% |
| β 全路径 RMSE | 0.124605 | 0.124780 |
| β 逐点 90% 区间覆盖率 | 88.61% | 89.18% |

[下一次对话先读这里](HANDOFF.md) · [实验索引](EXPERIMENTS.md)

新对话可以直接发：

> 请先读 CURRENT/HANDOFF.md 和 AGENTS.md，继续这个只用病例的 VAE 项目。α 的取值分布不变，不给模型真实参数或额外信息。请区分默认模型和最新候选，在已有结果上继续，不要从头重复实验。

当前 Word 报告（沿用原稿排版）：[proposal_draft4_updated.docx](../docs/proposal_draft4_updated.docx)。
