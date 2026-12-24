# 当前代码导航

从项目根目录执行脚本。首先阅读 [交接说明](../CURRENT/HANDOFF.md)。

| 工作 | 入口 |
|---|---|
| 默认病例推断 | predict_brownian_beta.py（默认 joint_iwae_20261013/wake） |
| 先验与数据生成 | brownian_joint_vae.py、brownian_beta_vae.py |
| 当前注意力网络 | brownian_joint_attention.py |
| 条件后验与积分 | brownian_joint_conditional.py |
| Wake/IWAE 损失 | brownian_joint_iwae.py |
| 默认训练与评价 | train_joint_iwae.py、evaluate_joint_iwae.py |
| 最新候选训练 | train_alpha_priority.py |
| 候选评价与独立确认 | evaluate_alpha_priority.py、confirm_alpha_priority.py |
| β、α、R 总图 | plot_joint_parameter_summary.py |
| R 后验与曲线 | plot_reproduction_recovery.py |
| 三参数清爽图 | plot_alpha_priority_recovery.py |
| SIR 原生计算 | brownian_joint_elbo.py、brownian_joint_core.cpp |

这些网络仍依赖其他历史基础模块；不要因为文件名旧就删除。对应检查在 ../tests/。原先完整历史代码导航已保存为 ../archive/organization_20261013/src__README.md。
