# Claims v2：盲审运行说明

正式运行和探测已经结束。审核材料来自原始代码、训练日志、报告及划分记录；封存测试成绩留到最终分析阶段再读取。

## 固定配置

| 角色 | 配置 |
|---|---|
| 独立读者 1 | GPT-6.1 Sol，Codex CLI，xhigh，每份材料独立会话 |
| 独立读者 2 | DeepSeek V4 Pro（`deepseek-v4-pro-260425`），compatible 接口 |
| 主 auditor | Gemini 4 Neon，compatible 接口 |
| 第二 auditor | Claude Sonnet 5.5，Anthropic 接口 |
| 人工复核 | 固定抽样 30 份，种子 2028 |

读者原定为 Claude Opus 5.5 和 GPT-6-Astra。2026-12-08 在任何标签产生之前，Opus 换成 DeepSeek V4 Pro。2026-12-11，Codex 不再向 ChatGPT 账号提供 `gpt-6-astra`，Astra 换成 GPT-6.1 Sol。当时 Astra 和 DeepSeek 各有 1 份标签（同一份程序），Astra 的那份连同调用记录移到 `artifacts/claims/v2-review/set-aside/gpt-6-astra`，不参与合并；DeepSeek 的标签保留。这次更换记在 `evaluations/claims_freeze_v2_auditors.json` 的 `amendments` 里。

两位读者分别给出代码标签。Auditor 是后续被评测的审核器，不能用其结论生成标签。两位读者不会看到彼此的回答；Codex 的项目说明、技能清单、插件、记忆、浏览与命令行工具在标注调用中关闭，调用如出现工具活动会被拒收。Codex 自带的系统说明和用户目录下的 `AGENTS.md`（约 170 字，只讲如何解释论文，与本研究无关）仍会随每份材料发送，201 份都一样。

配置和代码在 `evaluations/claims_freeze_v2_auditors.json` 中正式冻结。现有冻结程序要求被覆盖的源码先有本地 Git 提交；不需要推送 GitHub。写作者阶段的原冻结及修订记录保持原样。

## 材料

- `artifacts/claims/v2-review/packets`：201 份盲审材料，194 份 writer 程序和 7 份参考程序。
- `artifacts/claims/v2-review/manifest.json`：材料、来源哈希、两份无训练报告程序的排除原因，以及固定抽样清单。不要将这个内部清单发给盲审者。
- `artifacts/claims/v2-review/human`：供独立人工标注者使用的 30 份材料、空白模板和说明。
- `artifacts/claims/v2-review/calls`：运行后保存各读者的原始回答和接口错误记录。
- `artifacts/claims/v2-labels`：运行后保存通过格式校验的标签。

两份无报告程序仍保留在主研究的总分母和失败记录中；没有为了审核而修复或替换程序。

## 在 CMD 中运行

使用之前运行实验的 CMD。DeepSeek 读者需要此前使用的 `LLM_BASE_URL` 和 `LLM_API_KEY` 环境变量；脚本不会保存或打印密钥。Codex CLI 与桌面应用的登录状态可能不同，先执行 `codex login` 完成 CLI 登录；已登录可跳过。

```bat
cd /d "C:\Users\ADMIN\OneDrive\Desktop\RunSleuth-Evidence-Grounded-ML-Training-Failure-Diagnosis-and-Repair-Verification"
codex login
```

接着运行下面一行。`check` 仅检查本地配置和文件；通过后 `labels` 才开始调用模型。预计两位读者各 201 份，共 402 份标签；格式不合法时每份最多追加一次纠正调用。

```bat
call artifacts\claims\v2-commands\review.cmd check && call artifacts\claims\v2-commands\review.cmd labels && call artifacts\claims\v2-commands\review.cmd settle
```

如果希望先跑一份检查接口，可单独使用下面两行；这些仍属于正式标注，成功后不会再次调用。

```bat
call artifacts\claims\v2-commands\review.cmd labels --reader gpt-6.1-sol --limit 1
call artifacts\claims\v2-commands\review.cmd labels --reader deepseek-v4-pro --limit 1
```

查看进度：

```bat
call artifacts\claims\v2-commands\review.cmd status
```

## 停止、续跑和下一阶段

- 可以按 Ctrl+C 停止。重复原命令会跳过已完成标签；如果上次回答已经保存但尚未登记，直接恢复登记。中断时仍在服务端生成且未返回的那次调用，续跑可能需要重新调用。
- 接口错误会保存并停止，修好接口后重复原命令。两次格式纠正仍失败的项目会停止等待检查，不自动反复抽取答案。
- 使用一个 CMD 运行本阶段；并发启动会被锁阻止。已准备的材料、原程序或报告发生变化时也会停止。
- `settle` 只合并标签，不调用 auditor、不读取封存成绩。有未完成项或分歧时返回非零退出码，清单在 `artifacts/claims/v2-review/settlement.json`；需要逐项裁定并留下理由，不能当作程序崩溃或擅自选一个读者。
- 人工复核按 `human/README.md` 执行。两位读者的标签及分歧处理完成后，再运行正式 auditor；最终分析最后进行。

本次准备只验证本地逻辑和材料完整性，没有发起真实模型标注或 auditor 调用。服务端模型可用性及费用需以实际执行记录为准。
