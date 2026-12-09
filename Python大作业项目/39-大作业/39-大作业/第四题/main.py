from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xlsxwriter


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = BASE_DIR / "output"
CHART_DIR = OUTPUT_DIR / "charts"

API_BASE = "https://aidevboard.com/api/v1"


def make_dirs() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, CHART_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def get_json(url: str, retry: int = 4, sleep_sec: float = 1.5) -> dict:
    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(url, headers=headers)
    last_err = None
    for i in range(retry):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                text = resp.read().decode("utf-8")
                return json.loads(text)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            last_err = err
            time.sleep(sleep_sec * (i + 1))
    raise RuntimeError(f"fetch failed: {url}") from last_err


def fetch_job_pages(page_count: int = 10, limit: int = 50) -> list[dict]:
    first_url = f"{API_BASE}/jobs?page=1&limit={limit}"
    first_data = get_json(first_url)
    total_pages = int(first_data.get("total_pages", page_count))
    page_count = min(page_count, total_pages)

    all_jobs = []
    seen_ids = set()
    for page in range(1, page_count + 1):
        url = f"{API_BASE}/jobs?page={page}&limit={limit}"
        data = first_data if page == 1 else get_json(url)
        jobs = data.get("jobs", [])
        for job in jobs:
            job_id = str(job.get("id", ""))
            if job_id and job_id not in seen_ids:
                seen_ids.add(job_id)
                all_jobs.append(job)
        print(f"page {page}/{page_count} -> {len(jobs)} jobs")
    return all_jobs


def save_raw_jobs(jobs: list[dict]) -> None:
    raw_json = RAW_DIR / "jobs_raw.json"
    raw_json.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")

    raw_csv = RAW_DIR / "jobs_raw.csv"
    df = pd.DataFrame(jobs)
    df.to_csv(raw_csv, index=False, encoding="utf-8-sig")


def read_raw_jobs() -> list[dict]:
    raw_json = RAW_DIR / "jobs_raw.json"
    if not raw_json.exists():
        return []
    return json.loads(raw_json.read_text(encoding="utf-8"))


def clean_text(text: object) -> str:
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_salary_value(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
        if math.isnan(num):
            return None
        return num
    except (TypeError, ValueError):
        pass
    text = clean_text(value)
    text = text.replace(",", "")
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if match:
        return float(match.group(1))
    return None


def parse_location(location: str) -> tuple[str, str]:
    location = clean_text(location)
    if not location:
        return "未知", "未知"
    parts = [p.strip() for p in location.split(",") if p.strip()]
    city = parts[0] if parts else location
    region = parts[1] if len(parts) > 1 else "未知"
    return city, region


def extract_education(desc: str) -> str:
    desc = desc.lower()
    if "phd" in desc or "doctor" in desc or "博士" in desc:
        return "博士"
    if "master" in desc or "硕士" in desc:
        return "硕士"
    if "bachelor" in desc or "学士" in desc or "本科" in desc:
        return "本科"
    if "associate" in desc or "大专" in desc:
        return "大专"
    if "high school" in desc or "高中" in desc:
        return "高中"
    return "未明确"


def extract_years(desc: str, level: str) -> str:
    text = desc.lower()
    patterns = [
        r"(\d+)\s*\+\s*years?",
        r"(\d+)\s*-\s*(\d+)\s*years?",
        r"(\d+)\s*years?\s*of experience",
        r"(\d+)\s*year[s]?\s*experience",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            if len(m.groups()) == 2 and m.group(2):
                return f"{m.group(1)}-{m.group(2)}年"
            return f"{m.group(1)}年+"

    level_map = {
        "intern": "0-1年",
        "junior": "0-2年",
        "mid": "2-5年",
        "senior": "5-8年",
        "lead": "8-12年",
        "principal": "10年以上",
    }
    return level_map.get(clean_text(level).lower(), "未明确")


def classify_direction(title: str, tags: list[str], desc: str) -> str:
    main_text = f"{title} {' '.join(tags)}".lower()
    if any(k in main_text for k in ["product manager", "program manager", "project manager"]):
        return "产品/管理"
    if any(k in main_text for k in ["distributed-systems", "infrastructure", "platform", "kubernetes", "spark", "backend", "serving", "optimization", "cd", "devops"]):
        return "平台/基础设施"
    if any(k in main_text for k in ["speech", "audio", "voice", "vision", "computer-vision", "multimodal"]):
        return "多模态/语音视觉"
    if any(k in main_text for k in ["research", "researcher", "scientist", "training", "reinforcement-learning", "alignment", "pre-training", "evaluation"]):
        return "研究/训练"
    if any(k in main_text for k in ["llm", "nlp", "rag", "agents", "fine-tuning", "prompt", "chatbot"]):
        return "应用/大模型"
    return "通用AI"


def extract_skill_list(tags: list[str], desc: str) -> list[str]:
    skill_vocab = [
        "python",
        "pytorch",
        "jax",
        "llm",
        "nlp",
        "rag",
        "agents",
        "fine-tuning",
        "reinforcement-learning",
        "distributed-systems",
        "kubernetes",
        "spark",
        "cuda",
        "triton",
        "sql",
        "aws",
        "docker",
        "computer-vision",
        "speech",
        "audio",
        "vision",
        "data-engineering",
    ]
    text = f"{' '.join(tags)} {desc}".lower()
    found = []
    for skill in skill_vocab:
        if skill in text:
            found.append(skill)
    return sorted(set(found))


def build_clean_df(jobs: list[dict]) -> pd.DataFrame:
    rows = []
    for job in jobs:
        title = clean_text(job.get("title"))
        desc = clean_text(job.get("description"))
        tags = job.get("tags") or []
        if not isinstance(tags, list):
            tags = []

        salary_min = parse_salary_value(job.get("salary_min"))
        salary_max = parse_salary_value(job.get("salary_max"))
        if salary_min is None and salary_max is None:
            salary_mid = None
        elif salary_min is None:
            salary_mid = salary_max
        elif salary_max is None:
            salary_mid = salary_min
        else:
            salary_mid = (salary_min + salary_max) / 2

        location = clean_text(job.get("location"))
        city, region = parse_location(location)
        level = clean_text(job.get("experience_level")).lower() or "未知"
        workplace = clean_text(job.get("workplace")).lower() or "未知"
        remote_scope = clean_text(job.get("remote_scope")).lower() or "未知"
        job_type = clean_text(job.get("job_type")).lower() or "未知"

        skill_list = extract_skill_list(tags, desc)
        direction = classify_direction(title, tags, desc)
        education = extract_education(desc)
        years_text = extract_years(desc, level)

        rows.append(
            {
                "job_id": job.get("id"),
                "title": title,
                "company_name": clean_text(job.get("company_name")),
                "location": location,
                "city": city,
                "region": region,
                "workplace": workplace,
                "remote_scope": remote_scope,
                "job_type": job_type,
                "experience_level": level,
                "education_level": education,
                "required_years": years_text,
                "direction": direction,
                "salary_min": salary_min,
                "salary_max": salary_max,
                "salary_mid": salary_mid,
                "salary_range": f"{int(salary_min) if salary_min else ''}-{int(salary_max) if salary_max else ''}",
                "tag_count": len(tags),
                "tags": ",".join(tags),
                "skills": ",".join(skill_list),
                "skill_count": len(skill_list),
                "description_len": len(desc),
                "published_at": clean_text(job.get("published_at")),
                "updated_at": clean_text(job.get("updated_at")),
                "apply_url": clean_text(job.get("apply_url")),
                "source_url": clean_text(job.get("url")),
            }
        )

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["job_id"]).reset_index(drop=True)
    return df


def count_top(series: pd.Series, n: int = 10) -> pd.DataFrame:
    data = series.fillna("未知").astype(str)
    out = data.value_counts().head(n).reset_index()
    out.columns = ["name", "count"]
    return out


def make_summary(df: pd.DataFrame) -> dict[str, pd.DataFrame | dict]:
    salary_df = df[df["salary_mid"].notna()].copy()
    summary = {
        "city_counts": count_top(df["city"], 10),
        "direction_counts": count_top(df["direction"], 10),
        "workplace_counts": count_top(df["workplace"], 10),
        "level_counts": count_top(df["experience_level"], 10),
        "education_counts": count_top(df["education_level"], 10),
        "year_counts": count_top(df["required_years"], 10),
        "skill_counts": count_top(
            pd.Series(
                [skill for skills in df["skills"].fillna("") for skill in str(skills).split(",") if skill],
                name="skill",
            ),
            12,
        ),
        "direction_salary": (
            salary_df.groupby("direction")["salary_mid"]
            .agg(["count", "median", "mean"])
            .sort_values("median", ascending=False)
            .reset_index()
        ),
        "level_salary": (
            salary_df.groupby("experience_level")["salary_mid"]
            .agg(["count", "median", "mean"])
            .reset_index()
        ),
        "stats": {
            "job_count": int(len(df)),
            "salary_job_count": int(len(salary_df)),
            "median_salary": float(salary_df["salary_mid"].median()) if len(salary_df) else 0.0,
            "mean_salary": float(salary_df["salary_mid"].mean()) if len(salary_df) else 0.0,
            "top_city": df["city"].mode().iat[0] if not df["city"].mode().empty else "未知",
            "top_skill": pd.Series(
                [skill for skills in df["skills"].fillna("") for skill in str(skills).split(",") if skill]
            ).mode().iat[0]
            if not df.empty
            else "未知",
        },
    }
    return summary


def bar_svg(data: pd.DataFrame, title: str, value_col: str = "count", label_col: str = "name") -> str:
    rows = data.head(10).copy()
    if rows.empty:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='900' height='160'></svg>"

    width = 900
    left = 220
    right = 50
    top = 60
    row_h = 32
    height = top + row_h * len(rows) + 45
    max_val = float(rows[value_col].max()) or 1.0
    chart_w = width - left - right

    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
        "<style>text{font-family:Arial,'Microsoft YaHei',sans-serif;font-size:14px;fill:#1f2937}.title{font-size:22px;font-weight:700}.num{font-size:13px;fill:#374151}</style>",
        f"<text x='20' y='32' class='title'>{title}</text>",
        f"<line x1='{left}' y1='{top-15}' x2='{width-right}' y2='{top-15}' stroke='#cbd5e1' stroke-width='1'/>",
    ]
    for idx, row in rows.reset_index(drop=True).iterrows():
        y = top + idx * row_h
        bar_len = chart_w * float(row[value_col]) / max_val
        label = str(row[label_col])[:26]
        value_text = f"{row[value_col]:.0f}" if float(row[value_col]).is_integer() else f"{row[value_col]:.1f}"
        parts.append(f"<text x='20' y='{y+18}'>{label}</text>")
        parts.append(f"<rect x='{left}' y='{y+4}' width='{bar_len:.1f}' height='18' rx='4' fill='#4c78a8' />")
        parts.append(f"<text x='{left + bar_len + 8:.1f}' y='{y+18}' class='num'>{value_text}</text>")
    parts.append("</svg>")
    return "".join(parts)


def write_html_report(df: pd.DataFrame, summary: dict[str, pd.DataFrame | dict], model_info: dict) -> None:
    chart_paths = {
        "city": CHART_DIR / "city_counts.svg",
        "skill": CHART_DIR / "skill_counts.svg",
        "direction_salary": CHART_DIR / "direction_salary.svg",
        "level": CHART_DIR / "level_counts.svg",
    }

    charts = [
        (chart_paths["city"], bar_svg(summary["city_counts"], "Top 城市分布")),
        (chart_paths["skill"], bar_svg(summary["skill_counts"], "Top 技能需求")),
        (
            chart_paths["direction_salary"],
            bar_svg(summary["direction_salary"], "不同岗位方向的薪资中位数", value_col="median", label_col="direction"),
        ),
        (chart_paths["level"], bar_svg(summary["level_counts"], "经验等级分布")),
    ]
    for path, svg in charts:
        path.write_text(svg, encoding="utf-8")

    top_skills = summary["skill_counts"].head(10).copy()
    top_cities = summary["city_counts"].head(10).copy()
    top_dirs = summary["direction_salary"].copy()
    top_levels = summary["level_salary"].copy()
    top_educations = summary["education_counts"].copy()
    top_years = summary["year_counts"].copy()

    def df_to_html(table: pd.DataFrame) -> str:
        return table.to_html(index=False, border=0, classes="table", justify="left")

    stats = summary["stats"]
    notes = [
        f"本次共抓取 {stats['job_count']} 条真实岗位数据，其中 {stats['salary_job_count']} 条带薪资字段。",
        f"样本里最常见城市是 {stats['top_city']}，最常见技能标签是 {stats['top_skill']}。",
        "数据源来自公开 AI Dev Jobs API，不包含模拟或编造岗位。",
    ]
    dir_names = summary["direction_counts"]["name"].head(3).astype(str).tolist()
    if dir_names:
        notes.append(f"岗位方向数量最多的三类是 {'、'.join(dir_names)}。")
    if len(top_dirs):
        best_dir = top_dirs.iloc[0]
        notes.append(f"薪资中位数最高的方向是 {best_dir['direction']}，中位数约 {best_dir['median']:.0f} 美元/年。")
    if len(top_educations):
        unclear = top_educations[top_educations["name"] == "未明确"]
        if len(unclear):
            notes.append("不少岗位描述没有直接写学历要求，报告里保留为“未明确”，不做补造。")

    html = f"""
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>AI 招聘数据分析报告</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 24px; color: #111827; line-height: 1.6; }}
    h1, h2 {{ margin: 18px 0 10px; }}
    .meta {{ color: #4b5563; margin-bottom: 18px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 16px 0 24px; }}
    .card {{ border: 1px solid #d1d5db; border-radius: 8px; padding: 14px; background: #f9fafb; }}
    .card .v {{ font-size: 26px; font-weight: 700; }}
    .card .t {{ color: #6b7280; font-size: 13px; }}
    .chart {{ margin: 16px 0 26px; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; background: white; }}
    table.table {{ border-collapse: collapse; width: 100%; margin: 8px 0 18px; }}
    table.table th, table.table td {{ border-bottom: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; }}
    .small {{ font-size: 13px; color: #6b7280; }}
  </style>
</head>
<body>
  <h1>AI 招聘数据分析报告</h1>
  <div class="meta">数据源：公开 AI Dev Jobs API（真实招聘数据，非模拟）</div>

  <div class="grid">
    <div class="card"><div class="v">{stats['job_count']}</div><div class="t">抓取岗位数</div></div>
    <div class="card"><div class="v">{stats['salary_job_count']}</div><div class="t">带薪资岗位数</div></div>
    <div class="card"><div class="v">{stats['median_salary']:.0f}</div><div class="t">薪资中位数（美元/年）</div></div>
    <div class="card"><div class="v">{len(df['city'].unique())}</div><div class="t">城市数量</div></div>
  </div>

  <h2>核心结论</h2>
  <ul>
    {"".join(f"<li>{item}</li>" for item in notes)}
  </ul>

  <h2>图表分析</h2>
  <div class="chart"><img src="charts/city_counts.svg" alt="top cities" style="width:100%;height:auto;"></div>
  <div class="chart"><img src="charts/skill_counts.svg" alt="top skills" style="width:100%;height:auto;"></div>
  <div class="chart"><img src="charts/direction_salary.svg" alt="direction salary" style="width:100%;height:auto;"></div>
  <div class="chart"><img src="charts/level_counts.svg" alt="level counts" style="width:100%;height:auto;"></div>

  <h2>技能需求 Top 10</h2>
  {df_to_html(top_skills)}

  <h2>城市分布 Top 10</h2>
  {df_to_html(top_cities)}

  <h2>岗位方向薪资</h2>
  {df_to_html(top_dirs)}

  <h2>经验等级薪资</h2>
  {df_to_html(top_levels)}

  <h2>学历和经验要求</h2>
  {df_to_html(top_educations)}
  {df_to_html(top_years)}

  <h2>薪资预测</h2>
  <p>模型：{model_info['model_name']}</p>
  <p>测试集 MAE：{model_info['mae']:.0f} 美元/年，RMSE：{model_info['rmse']:.0f} 美元/年，R²：{model_info['r2']:.3f}</p>
  <p class="small">说明：使用岗位方向、经验等级、城市、工作方式、标签数量和技能标签做了一个朴素线性回归模型，目标是估计薪资区间中位数。</p>
</body>
</html>
"""
    (OUTPUT_DIR / "report.html").write_text(html, encoding="utf-8")

    summary_md = [
        "# AI 招聘分析结果",
        "",
        f"- 抓取岗位数：{stats['job_count']}",
        f"- 带薪资岗位数：{stats['salary_job_count']}",
        f"- 薪资中位数：{stats['median_salary']:.0f} 美元/年",
        f"- 最常见城市：{stats['top_city']}",
        f"- 最常见技能：{stats['top_skill']}",
        "",
        "## 主要结论",
        f"1. 当前 AI 岗位最常见的技能标签集中在 {', '.join(top_skills['name'].head(8).astype(str).tolist())}。",
        f"2. 样本中数量最多的岗位方向是 {'、'.join(dir_names)}。",
        f"3. 薪资最高的方向通常是 {top_dirs.iloc[0]['direction'] if len(top_dirs) else '未统计'}。",
        f"4. 薪资预测模型测试集 MAE 为 {model_info['mae']:.0f} 美元/年。",
        f"5. 学历要求中“未明确”较多，保留原始信息，不补造学历字段。",
        "",
        "## 数据说明",
        "本项目使用公开 AI Dev Jobs API 抓取真实岗位，不包含编造或模拟数据。",
    ]
    (OUTPUT_DIR / "summary.md").write_text("\n".join(summary_md), encoding="utf-8")


def write_excel_report(df: pd.DataFrame, summary: dict[str, pd.DataFrame | dict], model_info: dict) -> None:
    excel_path = OUTPUT_DIR / "ai_jobs_report.xlsx"
    with pd.ExcelWriter(excel_path, engine="xlsxwriter") as writer:
        df.to_excel(writer, sheet_name="cleaned_data", index=False)
        summary["city_counts"].to_excel(writer, sheet_name="summary", index=False, startrow=0)
        summary["skill_counts"].to_excel(writer, sheet_name="summary", index=False, startrow=15)
        summary["direction_salary"].to_excel(writer, sheet_name="summary", index=False, startrow=30)
        summary["level_counts"].to_excel(writer, sheet_name="summary", index=False, startrow=45)
        summary["education_counts"].to_excel(writer, sheet_name="summary", index=False, startrow=60)
        summary["year_counts"].to_excel(writer, sheet_name="summary", index=False, startrow=72)

        wb = writer.book
        ws = writer.sheets["summary"]

        # City chart
        chart1 = wb.add_chart({"type": "bar"})
        city_n = min(len(summary["city_counts"]), 10)
        chart1.add_series(
            {
                "name": "城市岗位数",
                "categories": ["summary", 1, 0, city_n, 0],
                "values": ["summary", 1, 1, city_n, 1],
                "fill": {"color": "#4c78a8"},
            }
        )
        chart1.set_title({"name": "Top 城市分布"})
        chart1.set_legend({"none": True})
        chart1.set_size({"width": 650, "height": 360})
        ws.insert_chart("E2", chart1)

        # Skill chart
        chart2 = wb.add_chart({"type": "bar"})
        skill_start = 15
        skill_n = min(len(summary["skill_counts"]), 10)
        chart2.add_series(
            {
                "name": "技能次数",
                "categories": ["summary", skill_start + 1, 0, skill_start + skill_n, 0],
                "values": ["summary", skill_start + 1, 1, skill_start + skill_n, 1],
                "fill": {"color": "#f58518"},
            }
        )
        chart2.set_title({"name": "Top 技能需求"})
        chart2.set_legend({"none": True})
        chart2.set_size({"width": 650, "height": 360})
        ws.insert_chart("E20", chart2)

        # Direction salary chart
        chart3 = wb.add_chart({"type": "column"})
        dir_start = 30
        dir_n = len(summary["direction_salary"])
        chart3.add_series(
            {
                "name": "薪资中位数",
                "categories": ["summary", dir_start + 1, 0, dir_start + dir_n, 0],
                "values": ["summary", dir_start + 1, 2, dir_start + dir_n, 2],
                "fill": {"color": "#54a24b"},
            }
        )
        chart3.set_title({"name": "不同方向薪资中位数"})
        chart3.set_legend({"none": True})
        chart3.set_size({"width": 650, "height": 360})
        ws.insert_chart("E38", chart3)

        # Level count chart
        chart4 = wb.add_chart({"type": "bar"})
        lvl_start = 45
        lvl_n = min(len(summary["level_counts"]), 10)
        chart4.add_series(
            {
                "name": "经验岗位数",
                "categories": ["summary", lvl_start + 1, 0, lvl_start + lvl_n, 0],
                "values": ["summary", lvl_start + 1, 1, lvl_start + lvl_n, 1],
                "fill": {"color": "#e45756"},
            }
        )
        chart4.set_title({"name": "经验等级分布"})
        chart4.set_legend({"none": True})
        chart4.set_size({"width": 650, "height": 360})
        ws.insert_chart("E56", chart4)

        model_sheet = wb.add_worksheet("model")
        model_sheet.write_row(0, 0, ["metric", "value"])
        for idx, (key, value) in enumerate(model_info.items(), start=1):
            model_sheet.write_row(idx, 0, [key, value])


def fit_salary_model(df: pd.DataFrame, top_city_num: int = 12) -> dict:
    data = df[df["salary_mid"].notna()].copy()
    data = data[data["salary_mid"] > 0].reset_index(drop=True)
    if len(data) < 20:
        return {
            "model_name": "样本太少，未训练",
            "mae": 0.0,
            "rmse": 0.0,
            "r2": 0.0,
        }

    top_cities = data["city"].value_counts().head(top_city_num).index.tolist()
    data["city_group"] = data["city"].where(data["city"].isin(top_cities), "其他")

    feature_cols = [
        "direction",
        "experience_level",
        "workplace",
        "remote_scope",
        "job_type",
        "education_level",
        "city_group",
    ]

    x_base = data[feature_cols].copy()
    x_base["tag_count"] = data["tag_count"]
    x_base["skill_count"] = data["skill_count"]
    x_base["description_len"] = data["description_len"]

    top_skills = data["skills"].str.split(",").explode().value_counts().head(10).index.tolist()
    for skill in top_skills:
        x_base[f"skill_{skill}"] = data["skills"].fillna("").apply(lambda x, s=skill: int(s in str(x).split(",")))

    x_all = pd.get_dummies(x_base, columns=feature_cols, drop_first=False)
    x_all = x_all.fillna(0).astype(float)
    x_all.insert(0, "intercept", 1.0)

    y = np.log1p(data["salary_mid"].astype(float).values)
    rng = np.random.default_rng(42)
    idx = np.arange(len(data))
    rng.shuffle(idx)
    split = max(1, int(len(idx) * 0.8))
    train_idx = idx[:split]
    test_idx = idx[split:]
    if len(test_idx) == 0:
        test_idx = train_idx

    x_train = x_all.iloc[train_idx].to_numpy()
    y_train = y[train_idx]
    x_test = x_all.iloc[test_idx].to_numpy()
    y_test = y[test_idx]

    beta = np.linalg.lstsq(x_train, y_train, rcond=None)[0]
    pred_log = x_test @ beta
    pred_salary = np.maximum(np.expm1(pred_log), 0)
    true_salary = np.expm1(y_test)

    mae = float(np.mean(np.abs(true_salary - pred_salary)))
    rmse = float(np.sqrt(np.mean((true_salary - pred_salary) ** 2)))
    ss_res = float(np.sum((true_salary - pred_salary) ** 2))
    ss_tot = float(np.sum((true_salary - np.mean(true_salary)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0

    pred_table = data.iloc[test_idx][["title", "company_name", "salary_mid"]].copy()
    pred_table["pred_salary"] = pred_salary
    pred_table["abs_error"] = np.abs(pred_table["salary_mid"] - pred_table["pred_salary"])
    pred_table.sort_values("abs_error", ascending=False).head(20).to_csv(
        OUTPUT_DIR / "prediction_errors.csv", index=False, encoding="utf-8-sig"
    )

    return {
        "model_name": "对数薪资 + 线性回归（numpy 最小二乘）",
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AI 招聘数据分析")
    parser.add_argument("--pages", type=int, default=10, help="抓取页数，每页最多 50 条")
    parser.add_argument("--limit", type=int, default=50, help="每页条数，最大 50")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过抓取，直接读取本地原始数据")
    args = parser.parse_args()

    make_dirs()

    jobs = []
    if not args.skip_fetch:
        print("fetching data...")
        jobs = fetch_job_pages(page_count=args.pages, limit=min(args.limit, 50))
        save_raw_jobs(jobs)
    else:
        print("skip fetch and read cached data...")
        jobs = read_raw_jobs()

    if not jobs:
        raise RuntimeError("no job data found")

    df = build_clean_df(jobs)
    df.to_csv(PROCESSED_DIR / "jobs_clean.csv", index=False, encoding="utf-8-sig")

    summary = make_summary(df)
    model_info = fit_salary_model(df)

    write_html_report(df, summary, model_info)
    write_excel_report(df, summary, model_info)

    print("done")
    print(summary["stats"])
    print(model_info)


if __name__ == "__main__":
    main()
