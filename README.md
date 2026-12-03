# 胸片报告生成与视觉事实评测

基于 Ark⁺ 和 Qwen2.5-7B 构建胸片报告生成视觉语言模型，研究视觉特征中的病灶信号能否经过压缩、投影并在最终报告中被正确表达。项目包含模型实现、Selector 训练、逐例生成、配对评测和故障分析。

## 模型

```mermaid
flowchart LR
    A[胸片] --> B[冻结 Ark⁺]
    B --> C[2304 × 768]
    C --> D[RegionAdapter 与位置编码]
    D --> E[Perceiver]
    E --> F[64 × 768]
    F --> G[Projector]
    G --> H[64 × 3584 视觉前缀]
    H --> I[Qwen2.5-7B]
    I --> J[报告]
```

对齐阶段冻结视觉和语言主干，训练 RegionAdapter、位置编码、Perceiver 和 Projector。后续指令微调使用 Qwen LoRA 和桥接参数。旧 M0 的 Selector 对照使用视觉前缀输入，正式两阶段 LoRA 基线使用报告指令。各组实验沿用自己的检查点与输入协议。

## 主要结果

| 实验 | 队列 | 结果 |
|---|---|---|
| 两阶段 LoRA 报告基线 | 2,461 张正位胸片 | 14 类标签 Micro-F1 Bootstrap 中位数 0.4347，空输出和长度触顶均为 0 |
| Perceiver 配对探针 | 1,889 张胸片，485 名患者，51 个区域病灶组合 | 压缩前后宏平均 AUROC 0.8437 → 0.8586 |
| Projector 配对探针 | 同规模验证队列，独立训练的配对探针 | 投影前后 AUROC 0.8609 → 0.8564，差值 95% CI [−0.0157, +0.0060] |
| Selector 开发集对照 | MIMIC，1,663 条记录，485 名患者 | CheXbert Micro-F1 0.3662 → 0.3887，配对差值 95% CI [+0.0087, +0.0360] |
| Selector 外部确认 | OpenI，3,826 名患者 | Micro-F1 0.1556 → 0.1501，配对差值 95% CI [−0.0181, +0.0069] |

探针结果支持所测区域病灶标签在视觉前缀中仍然可读。报告中的事实表达继续存在遗漏、侧别与程度错误。Selector 的开发集收益在外部主指标上未复现，历史 OpenI 两组正常结束分别为 0/3,826 和 1/3,826。

固定权重的 OpenI 8 例排错实验中，四 token 重复约束将四词短语重复比例中位数从 38.48% 降至 0.25%，两组仍全部触顶。单独改用 Qwen 原生 EOS 列表后，8 对生成结果相同。聚合指标见 [results/summary.json](results/summary.json)。

## 仓库内容

```text
code/models/        视觉桥接、Qwen LoRA 和 Selector
code/datasets/      图像与报告数据读取
code/configs/       环境变量配置
code/scripts/       训练、逐例生成和评测
docs/               GitHub Pages 项目展示页
results/            聚合实验指标
```

## 在 GPU 环境复跑

已有研究环境使用 Python 3.10、PyTorch 2.5.1+cu121、TorchVision 0.20.1+cu121、Transformers 5.14.1 和 timm 0.5.4。`requirements.txt` 记录核心推理依赖。应依据显卡驱动选择适合的 PyTorch CUDA 安装源。

1. 准备有权使用的 Ark⁺、Qwen2.5-7B 和本项目桥接／Selector 检查点。
2. 准备 Parquet 清单。每条记录包含 `image_path`、`answer`、`sample_id`、`subject_id`、`study_id`、`image_id`、`generate_method`。每个 `sample_id` 唯一。
3. 配置模型位置并运行对照。

```bash
export ARK_CHECKPOINT="$PWD/weights/ark.pth.tar"
export QWEN_MODEL_PATH="$PWD/weights/Qwen2.5-7B-Instruct"

python code/scripts/run_cxr_demo.py \
  --val-parquet data/validate.parquet \
  --checkpoint-none weights/control.pt \
  --checkpoint-selector weights/selector.pt \
  --max-samples 8 --seed 42 --max-new-tokens 256 \
  --skip-chexbert \
  --output-dir runs/comparison-01
```

这条命令只统计生成完整性。有兼容的 `f1chexbert` 评测环境时去掉 `--skip-chexbert`，即加入 CheXbert 评分。RadGraph 在原评测环境中通过 `compute_report_metrics.py --phase radgraph` 运行，需要其配套模型与依赖。

固定基线权重测试解码时，将 `--checkpoint-selector weights/selector.pt` 换成 `--no-repeat-ngram-size 4` 或 `--use-native-eos`。每次使用新的输出目录。入口保存两个模型的逐例报告、参考文本、EOS、截断、长度、重复率及权重校验值，并检查同病例配对。

检查点、原始影像和逐例报告由使用者根据其各自的访问条件准备。仓库提供代码与聚合指标。实际推理在 GPU 上运行，GitHub Pages 提供静态项目展示。

## 本地查看网页

```bash
python -m http.server 8000 --directory docs
```

打开 `http://localhost:8000`。网页包含可选择的模型模块、三组实验切换和运行命令复制。

## 相关工作

- [LLaVA-Rad](https://github.com/microsoft/LLaVA-Rad) 提供报告生成和评测参考。
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) 为本项目使用的语言骨干。
- 模型使用 [timm](https://github.com/huggingface/pytorch-image-models) 的 Swin 实现，以及 [Transformers](https://github.com/huggingface/transformers) 的模型接口。

当前项目验证范围为研究评测。
