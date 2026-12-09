# AI 招聘数据分析期末作业

## 项目说明

本项目围绕 AI 相关岗位做了数据抓取、清洗、特征工程、可视化分析和薪资预测。

## 数据源

- 公开 AI Dev Jobs API
- 文档：<https://aidevboard.com/docs>
- 接口：<https://aidevboard.com/api/v1/jobs>

说明：

- 数据是真实岗位，不是模拟数据
- 直接抓取国内招聘平台时容易遇到登录、验证码和动态限制，所以这里使用了可公开访问的 AI 招聘数据源

## 运行方式

```bash
python main.py
```

运行后会生成：

- `data/raw/` 原始数据
- `data/processed/jobs_clean.csv` 清洗后的数据
- `output/report.html` 分析报告
- `output/ai_jobs_report.xlsx` 带图表的 Excel 报告
- `output/summary.md` 结果摘要

## 主要分析内容

- 岗位类型
- 城市分布
- 薪资水平
- 学历经验要求
- 技能需求
- 薪资预测
