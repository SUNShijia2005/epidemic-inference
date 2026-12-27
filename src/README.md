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

2026 年 12 月 24 日以后的程序（SIR 改用更精确的求解）：

| 工作 | 入口 |
|---|---|
| 单步 VAE 重新训练与评价 | train_rk4_vae.py、evaluate_rk4_vae.py |
| HMC 对照 | joint_hmc_rk4.cpp、rk4_posterior.py |
| ABC-MCMC | abc_mcmc.cpp、abc_run.py、abc_study.py |
| 两步 VAE（只用病例数） | counts_vae.py、train_counts_vae.py；和家庭模型共用 household_vae.py、household_vae2.py |
| 两步 VAE 的评价 | evaluate_two_stage_final.py、two_stage_out_of_range.py |
| 家庭模型：能估什么 | household.py、household_identifiability.py、household_information.py |
| 家庭模型：VAE、HMC、ABC-MCMC | train_household_vae.py、household_hmc.cpp、household_abc.cpp、household_compare.py |
| 两个年龄组 | age.py、age_identifiability.py、age_vae.py、train_age_vae.py、age_compare.py |
| 按顺序运行全部步骤 | household_queue.sh、counts_queue.sh、two_stage_final_queue.sh、age_queue.sh |

C++ 部分在第一次用到时自动编译，需要 `c++`。

这些网络仍依赖其他历史基础模块；不要因为文件名旧就删除。对应检查在 ../tests/。原先完整历史代码导航已保存为 ../archive/organization_20261013/src__README.md。
