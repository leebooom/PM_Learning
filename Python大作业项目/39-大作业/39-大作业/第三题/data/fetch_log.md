# 数据抓取记录

- 抓取日期：2026-07-20
- 数据源：HF-Mirror 镜像站
- API 根地址：`https://hf-mirror.com`
- 抓取命令：`python main.py --fetch --base-url https://hf-mirror.com --limit 100 --sleep 0.1`
- 抓取方向：`text-generation`、`image-classification`、`text-to-image`
- 数据规模：每个方向 100 条，共 300 条

## 每个方向第一名

| 方向 | 模型名 | 下载量 | 点赞数 |
|---|---|---:|---:|
| Text Generation | Qwen/Qwen3-0.6B | 26124974 | 1430 |
| Image Classification | timm/mobilenetv3_small_100.lamb_in1k | 23697576 | 94 |
| Text to Image | stable-diffusion-v1-5/stable-diffusion-v1-5 | 1646001 | 1196 |

说明：`data/hf_models_full.csv` 是实际抓取结果，`data/hf_models_sample.csv` 只用于网络不可用时测试代码流程。
