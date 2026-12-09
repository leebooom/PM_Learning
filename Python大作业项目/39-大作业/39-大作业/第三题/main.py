import argparse
import csv
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
CACHE_DIR = DATA_DIR / "cache"


task_map = {
    "text-generation": "Text Generation",
    "image-classification": "Image Classification",
    "text-to-image": "Text to Image",
}


framework_rules = [
    ("transformers", "Transformers"),
    ("diffusers", "Diffusers"),
    ("pytorch", "PyTorch"),
    ("tensorflow", "TensorFlow"),
    ("tf", "TensorFlow"),
    ("keras", "Keras"),
    ("jax", "JAX"),
    ("timm", "timm"),
    ("onnx", "ONNX"),
]


def make_dirs():
    DATA_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    CACHE_DIR.mkdir(exist_ok=True)


def get_json(url, cache_name=None, sleep_time=0.2):
    """用标准库请求 Hugging Face API，并把结果缓存到本地。"""
    cache_path = CACHE_DIR / cache_name if cache_name else None
    if cache_path and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    headers = {
        "User-Agent": "Mozilla/5.0 (student data analysis homework)",
        "Accept": "application/json,text/plain,*/*",
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=40) as res:
        text = res.read().decode("utf-8")
    time.sleep(sleep_time)

    if cache_path:
        cache_path.write_text(text, encoding="utf-8")
    return json.loads(text)


def first_str(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return ";".join(str(x) for x in value if x)
    return str(value)


def infer_frameworks_from_text(text):
    text = first_str(text).lower()
    frame_list = []
    for key, name in framework_rules:
        if key in text:
            frame_list.append(name)
    if not frame_list:
        frame_list.append("Unknown")
    return ";".join(dict.fromkeys(frame_list))


def parse_size_to_b(size_text, tags):
    """从模型名和 tag 中提取参数量，统一成 B（十亿参数）。"""
    all_text = " ".join([first_str(size_text), first_str(tags)]).lower()

    # size_categories:100M<n<1B 这类 HF 标签只能给范围，所以取中位近似。
    size_range = [
        (r"n<10m", 0.005),
        (r"10m<n<100m", 0.05),
        (r"100m<n<1b", 0.5),
        (r"1b<n<3b", 2.0),
        (r"3b<n<7b", 5.0),
        (r"7b<n<13b", 10.0),
        (r"13b<n<34b", 24.0),
        (r"34b<n<70b", 52.0),
        (r"70b<n<180b", 125.0),
        (r"n>180b", 220.0),
    ]
    for pattern, value in size_range:
        if pattern in all_text:
            return value

    hit = re.search(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*([bm])\b", all_text)
    if not hit:
        return np.nan
    num = float(hit.group(1))
    unit = hit.group(2)
    return num if unit == "b" else num / 1000


def size_group(size_b):
    if pd.isna(size_b):
        return "unknown"
    if size_b < 0.1:
        return "<100M"
    if size_b < 1:
        return "100M-1B"
    if size_b < 7:
        return "1B-7B"
    if size_b < 34:
        return "7B-34B"
    if size_b < 70:
        return "34B-70B"
    return "70B+"


def get_license(card_data, tags):
    if isinstance(card_data, dict):
        for key in ["license", "license_name"]:
            if card_data.get(key):
                return first_str(card_data.get(key)).lower()
    for tag in tags or []:
        tag = str(tag).lower()
        if tag.startswith("license:"):
            return tag.split(":", 1)[1]
    return "unknown"


def get_paper(card_data, tags):
    paper_text = ""
    if isinstance(card_data, dict):
        for key in ["arxiv", "paper", "paper_link", "paper_url", "paperswithcode_id"]:
            paper_text += " " + first_str(card_data.get(key))
        paper_text += " " + json.dumps(card_data, ensure_ascii=False)
    paper_text += " " + first_str(tags)
    arxiv_hit = re.search(r"\b\d{4}\.\d{4,5}\b", paper_text)
    if arxiv_hit:
        return 1, arxiv_hit.group(0)
    if "arxiv" in paper_text.lower() or "paper" in paper_text.lower():
        return 1, ""
    return 0, ""


def get_framework(model_info, tags):
    library = first_str(model_info.get("library_name"))
    tag_text = first_str(tags)
    return infer_frameworks_from_text(library + " " + tag_text)


def fetch_one_task(task_slug, limit, base_url, sleep_time):
    params = {
        "filter": task_slug,
        "sort": "downloads",
        "direction": "-1",
        "limit": str(limit),
        "full": "true",
    }
    url = base_url.rstrip("/") + "/api/models?" + urllib.parse.urlencode(params)
    data = get_json(url, f"{task_slug}_top{limit}.json", sleep_time=sleep_time)

    rows = []
    for rank_no, item in enumerate(data, start=1):
        model_id = item.get("modelId") or item.get("id") or ""
        tags = item.get("tags") or []
        card_data = item.get("cardData") or {}

        # 有些列表接口不带完整 cardData，再补查单个模型。
        if not card_data:
            detail_url = base_url.rstrip("/") + "/api/models/" + urllib.parse.quote(model_id, safe="/")
            try:
                detail = get_json(
                    detail_url,
                    f"model_{model_id.replace('/', '__')}.json",
                    sleep_time=sleep_time,
                )
                tags = detail.get("tags") or tags
                card_data = detail.get("cardData") or {}
                item.update(detail)
            except Exception:
                pass

        size_b = parse_size_to_b(model_id, tags)
        has_paper, paper_id = get_paper(card_data, tags)
        rows.append(
            {
                "task_slug": task_slug,
                "task_name": task_map[task_slug],
                "rank_no": rank_no,
                "model_name": model_id,
                "downloads": item.get("downloads") or 0,
                "likes": item.get("likes") or 0,
                "size_b": size_b,
                "size_group": size_group(size_b),
                "last_modified": item.get("lastModified") or item.get("last_modified") or "",
                "frameworks": get_framework(item, tags),
                "license": get_license(card_data, tags),
                "has_paper": has_paper,
                "paper_id": paper_id,
                "tags": ";".join(tags),
            }
        )
    return rows


def fetch_all(limit=100, base_url="https://huggingface.co", sleep_time=0.2):
    all_rows = []
    for task_slug in task_map:
        print(f"开始抓取: {task_map[task_slug]} top {limit}")
        all_rows.extend(fetch_one_task(task_slug, limit, base_url, sleep_time))
    df = pd.DataFrame(all_rows)
    out_path = DATA_DIR / "hf_models_full.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"抓取完成: {out_path}")
    return df


def clean_data(df):
    clean_df = df.copy()
    clean_df["downloads"] = pd.to_numeric(clean_df["downloads"], errors="coerce").fillna(0)
    clean_df["likes"] = pd.to_numeric(clean_df["likes"], errors="coerce").fillna(0)
    clean_df.loc[clean_df["downloads"] < 0, "downloads"] = 0
    clean_df.loc[clean_df["likes"] < 0, "likes"] = 0

    clean_df["size_b"] = pd.to_numeric(clean_df["size_b"], errors="coerce")
    clean_df["size_group"] = clean_df["size_b"].apply(size_group)
    clean_df["license"] = clean_df["license"].fillna("unknown").str.lower().str.strip()
    if "tags" in clean_df.columns:
        clean_df["frameworks"] = clean_df["tags"].fillna("").apply(infer_frameworks_from_text)
    else:
        clean_df["frameworks"] = clean_df["frameworks"].fillna("Unknown").str.strip()
    clean_df["has_paper"] = pd.to_numeric(clean_df["has_paper"], errors="coerce").fillna(0).astype(int)

    date_value = pd.to_datetime(clean_df["last_modified"], errors="coerce", utc=True)
    newest_date = date_value.max()
    if pd.isna(newest_date):
        clean_df["days_from_last_update"] = np.nan
    else:
        clean_df["days_from_last_update"] = (newest_date - date_value).dt.days

    clean_df["log_downloads"] = np.log1p(clean_df["downloads"])
    clean_df["log_likes"] = np.log1p(clean_df["likes"])
    return clean_df


def calc_relation(clean_df):
    rows = []
    for task_slug, group in clean_df.groupby("task_slug"):
        if len(group) < 2:
            pearson = np.nan
            spearman = np.nan
        else:
            pearson = group["log_downloads"].corr(group["log_likes"], method="pearson")
            spearman = group["downloads"].rank().corr(group["likes"].rank(), method="pearson")
        rows.append(
            {
                "task_name": task_map.get(task_slug, task_slug),
                "model_count": len(group),
                "pearson_log": round(float(pearson), 4) if not pd.isna(pearson) else "",
                "spearman_rank": round(float(spearman), 4) if not pd.isna(spearman) else "",
            }
        )
    ans = pd.DataFrame(rows)
    ans.to_csv(OUT_DIR / "correlation_by_task.csv", index=False, encoding="utf-8-sig")
    return ans


def calc_framework(clean_df):
    tmp = clean_df[["task_name", "model_name", "frameworks"]].copy()
    tmp["framework"] = tmp["frameworks"].str.split(";")
    tmp = tmp.explode("framework")
    tmp["framework"] = tmp["framework"].fillna("Unknown").str.strip()
    valid_frameworks = {"Transformers", "Diffusers", "PyTorch", "TensorFlow", "Keras", "timm", "ONNX", "JAX", "Unknown"}
    tmp = tmp[tmp["framework"].isin(valid_frameworks)]
    freq = (
        tmp.groupby(["task_name", "framework"])
        .size()
        .reset_index(name="count")
        .sort_values(["task_name", "count"], ascending=[True, False])
    )
    total = freq.groupby("task_name")["count"].transform("sum")
    freq["rate"] = (freq["count"] / total).round(4)
    freq.to_csv(OUT_DIR / "framework_rate.csv", index=False, encoding="utf-8-sig")
    return freq


def simple_regression(clean_df, task_slug="text-generation", target_col="log_likes"):
    one_task = clean_df[clean_df["task_slug"] == task_slug].copy()
    one_task = one_task.dropna(subset=[target_col])
    if len(one_task) < 8:
        raise ValueError("样本太少，无法稳定建模。请先抓取完整 top100 数据。")

    one_task["main_framework"] = one_task["frameworks"].str.split(";").str[0]
    use_cols = [
        "license",
        "main_framework",
        "size_group",
        "size_b",
        "days_from_last_update",
        "has_paper",
    ]
    x = one_task[use_cols].copy()
    x["size_b"] = x["size_b"].fillna(x["size_b"].median())
    x["days_from_last_update"] = x["days_from_last_update"].fillna(x["days_from_last_update"].median())
    x = pd.get_dummies(x, columns=["license", "main_framework", "size_group"], dummy_na=False)
    y = one_task[target_col].astype(float).values

    rng = np.random.default_rng(2026)
    idx = np.arange(len(x))
    rng.shuffle(idx)
    cut = max(1, int(len(idx) * 0.75))
    train_idx, test_idx = idx[:cut], idx[cut:]

    x_mat = x.astype(float).values
    mean = x_mat[train_idx].mean(axis=0)
    std = x_mat[train_idx].std(axis=0)
    std[std == 0] = 1
    x_std = (x_mat - mean) / std
    x_std = np.column_stack([np.ones(len(x_std)), x_std])

    beta = np.linalg.lstsq(x_std[train_idx], y[train_idx], rcond=None)[0]
    pred_train = x_std[train_idx] @ beta
    pred_test = x_std[test_idx] @ beta if len(test_idx) else np.array([])

    def r2_score(y_true, y_pred):
        if len(y_true) == 0:
            return np.nan
        ss_res = float(((y_true - y_pred) ** 2).sum())
        ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
        return 1 - ss_res / ss_tot if ss_tot else np.nan

    feature_names = ["intercept"] + list(x.columns)
    imp = pd.DataFrame(
        {
            "feature": feature_names[1:],
            "coef": beta[1:],
            "abs_coef": np.abs(beta[1:]),
        }
    ).sort_values("abs_coef", ascending=False)
    imp.to_csv(OUT_DIR / f"model_importance_{task_slug}.csv", index=False, encoding="utf-8-sig")

    metrics = {
        "task": task_map.get(task_slug, task_slug),
        "target": target_col,
        "sample_count": len(one_task),
        "train_r2": r2_score(y[train_idx], pred_train),
        "test_r2": r2_score(y[test_idx], pred_test),
    }
    with open(OUT_DIR / "model_metrics.txt", "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
    return metrics, imp


def load_data(use_sample=False):
    full_path = DATA_DIR / "hf_models_full.csv"
    sample_path = DATA_DIR / "hf_models_sample.csv"
    if use_sample or not full_path.exists():
        print("警告：当前使用的是调试样例数据，不参与正式作业结论。正式作业请使用 data/hf_models_full.csv。")
        return pd.read_csv(sample_path)
    return pd.read_csv(full_path)


def main():
    parser = argparse.ArgumentParser(description="Hugging Face 模型热度分析期末作业")
    parser.add_argument("--fetch", action="store_true", help="联网抓取每个方向 top100 模型")
    parser.add_argument("--use-sample", action="store_true", help="只使用调试样例数据，不用于正式结论")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--base-url", default="https://hf-mirror.com")
    parser.add_argument("--sleep", type=float, default=0.25)
    args = parser.parse_args()

    make_dirs()
    if args.fetch:
        df = fetch_all(args.limit, args.base_url, args.sleep)
    else:
        df = load_data(args.use_sample)

    clean_df = clean_data(df)
    clean_df.to_csv(OUT_DIR / "hf_models_clean.csv", index=False, encoding="utf-8-sig")

    relation_df = calc_relation(clean_df)
    frame_df = calc_framework(clean_df)
    metrics, imp = simple_regression(clean_df, task_slug="text-generation", target_col="log_downloads")

    print("\n下载量-点赞数相关性：")
    print(relation_df.to_string(index=False))
    print("\n框架频次前几项：")
    print(frame_df.groupby("task_name").head(5).to_string(index=False))
    print("\n建模指标：")
    print(metrics)
    print("\n影响因素前 8：")
    print(imp.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
