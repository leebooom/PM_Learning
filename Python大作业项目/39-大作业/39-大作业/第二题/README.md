# B站全站排行榜 Top50 分析作业

## 文件说明

- `bilibili_homework.py`：主程序，零第三方依赖。
- `bilibili_top50.csv`：排行榜前 50 名视频基本信息。
- `bilibili_comments.csv`：每个视频前 10 条热门评论。
- `bilibili_fenqu_stats.csv`：分区数量占比、平均互动率等统计。
- `bilibili_comment_analysis.csv`：评论情感、意图、质量分析结果。
- `bilibili_report.html`：可视化分析报告。

## 运行方法

```bash
python bilibili_homework.py
```

如果评论接口返回较少，可以在运行前配置自己的 B 站 Cookie：

```bash
set BILI_COOKIE=你的cookie
python bilibili_homework.py
```

## 互动率公式

```text
互动率 = (点赞数 + 弹幕数 + 评论数) / 播放量
```

评论分析采用轻量词典规则，适合作为课程作业展示；如果需要更高准确率，可以把情感分析部分替换成机器学习模型。
