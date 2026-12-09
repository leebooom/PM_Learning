# Hugging Face 模型热度分析

## 运行方式

本项目默认使用 HF-Mirror 镜像站抓取真实数据：

```bash
python main.py --fetch
```

本次已经完成真实抓取，`data/hf_models_full.csv` 中三个方向各 100 条，共 300 条。`data/hf_models_sample.csv` 只是早期调试代码流程用的演示文件，不参与正式结果。

## 输出文件

- `data/hf_models_full.csv`：完整抓取结果
- `outputs/hf_models_clean.csv`：清洗后的数据
- `outputs/correlation_by_task.csv`：下载量和点赞数相关性
- `outputs/framework_rate.csv`：框架频次与占比
- `outputs/model_importance_text-generation.csv`：模型因素重要性
- `outputs/model_metrics.txt`：回归模型指标
