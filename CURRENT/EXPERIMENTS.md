# 实验索引

所有路径从项目根目录起算。旧目录名和旧文档中的“最新”不代表现在默认。

| 状态 | results_brownian 下的目录 | 用途/结论 |
|---|---|---|
| **默认** | joint_iwae_20261013/wake | 自采样 wake 训练；原始后验输出 |
| **最新候选** | alpha_priority_20261013/priority | 加 α 边缘损失，未部署 |
| **最新评价与图** | alpha_priority_20261013/confirmation | 4096例，seed1540001 |
| 同预算对照 | alpha_priority_20261013/ordinary | 第一阶段验证选择赢家 |
| 旧老师图 | joint_alpha_repeat/teacher_figures | 旧 curved 模型，2048例 |
| 同旧测试集比较 | joint_iwae_20261013/teacher_comparison | 默认 wake 对旧老师结果重评 |
| 数值参考诊断 | joint_reference_20261012_fine | 32例收敛HMC，仅诊断不训练 |
| Oracle诊断 | fixed_parameter_diagnostic_20261013 | 已知某参数的诊断，非正常推断 |
| 局部拟合诊断 | quick_diagnostic_20261013 | 16例局部优化 |
| 已完成架构实验 | joint_end_to_end_20261012、joint_conditional_20261013、joint_fullprecision_20261013、joint_attention_20261013 | 联合解冻、条件尺度、完整精度、注意力 |
| 未采用路线 | joint_importance_20261013 | 预测后加权，用户不接受作为VAE改进 |
| 未获明显收益 | refinement_pilot_20261013、refinement_balanced_20261013、training_signal_audit_20261013 | 历史训练信号诊断与细化实验 |

`results_temperature/` 是温度驱动 β；`results_elbo/`、`results_hybrid/` 是更早模型，不能混合比较。原始数据、权重、报告均保留原目录。

新增 `results_brownian/beta_shapes_20261014/`：默认wake冻结模型，正弦/阶梯各一例的形状测试，未重训；详见目录REPORT.md。
