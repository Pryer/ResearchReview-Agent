# 主张核验样本导出

系统的主张核验流程见 [证据模型](../core/evidence-model.md)和[独立核验](../core/check-agent-and-feedback.md)。以下脚本用于离线构造和导出候选训练样本。

规则验证器是基线，不应直接当作最终训练标签。可先导出候选记录：

```powershell
python scripts/export_claim_verification_data.py agent_output.json data/claim_verification.jsonl
```

正式训练前需要：

1. 人工复标 `supported / partially_supported / unsupported`；
2. 按论文或主题切分 train/dev/test，避免同论文泄漏；
3. 补充修改数值、替换数据集、强化措辞、跨论文嫁接等困难负样本；
4. 报告 Macro-F1、Unsupported Recall 和混淆矩阵；
5. 对比规则基线、通用大模型和 QLoRA 验证模型。

也可以从 Evidence Card 构造可控正负样本，并按 `paper_id` 切分，避免同论文泄漏：

```powershell
python scripts/build_claim_verifier_dataset.py agent_output.json data/claim_verifier
```

脚本会生成 `train.jsonl`、`dev.jsonl` 和 `test.jsonl`。其中包含原字段—证据正样本、
加入“首次/显著”措辞的部分支持样本，以及跨论文证据错配的不支持样本。自动标签均带有
`label_source=controlled_generation_requires_review`，训练前应人工复核。
