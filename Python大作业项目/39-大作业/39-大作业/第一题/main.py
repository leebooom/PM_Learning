import os
import logging
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data.csv"
MODEL_RESULTS_FILE = ROOT / "model_results.csv"
TEXT_CORPUS_FILE = ROOT / "text_corpus.csv"
TEXT_KEYWORDS_FILE = ROOT / "text_keywords.csv"
TEXT_SUMMARY_FILE = ROOT / "text_analysis_summary.txt"
FIGURES_DIR = ROOT / "figures"

# Matplotlib默认写入用户目录，这里改为项目内缓存，避免Windows权限问题。
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import jieba
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from wordcloud import WordCloud

jieba.setLogLevel(logging.ERROR)


CITIES = (
    "郑州",
    "洛阳",
    "三门峡",
    "安阳",
    "新乡",
    "许昌",
    "南阳",
    "商丘",
    "周口",
    "信阳",
)
DATA_YEARS = tuple(range(2014, 2025))
ANALYSIS_YEARS = tuple(range(2015, 2025))
VITAL_RATE_COLUMNS = ["birth_rate", "death_rate", "natural_growth_rate"]
GDP_COLUMNS = ["gdp", "gdp_per_capita"]
INCOME_COLUMN = "disposable_income_per_capita"
RESOURCE_COLUMNS = [
    "college_students",
    "college_students_per_10000",
    "licensed_assistant_physicians_total",
    "physicians_per_1000",
    "healthcare_beds",
    "hospital_beds_per_1000",
]
TREND_COLUMNS = [
    "resident_population",
    "population_growth_rate",
    "urbanization_rate",
]
MODEL_FACTOR_COLUMNS = [
    "population_growth_rate",
    "gdp_per_capita",
    "urbanization_rate",
    "disposable_income_per_capita",
    "college_students_per_10000",
    "physicians_per_1000",
    "hospital_beds_per_1000",
    "natural_growth_rate",
]
TARGET_COLUMN = "population_growth_rate"
MODEL_FEATURE_COLUMNS = [
    "gdp_per_capita",
    "urbanization_rate",
    "disposable_income_per_capita",
    "college_students_per_10000",
    "physicians_per_1000",
    "hospital_beds_per_1000",
    "natural_growth_rate",
]
MODEL_LABELS = {
    "gdp_per_capita": "人均GDP",
    "urbanization_rate": "城镇化率",
    "disposable_income_per_capita": "居民人均可支配收入",
    "college_students_per_10000": "每万人高校学生数",
    "physicians_per_1000": "每千人执业（助理）医师",
    "hospital_beds_per_1000": "每千人医疗床位数",
    "natural_growth_rate": "自然增长率",
}


def load_data() -> pd.DataFrame:
    """读取数据并检查城市、年份和重复记录。"""
    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

    required_columns = {"city", "year"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"data.csv缺少字段: {sorted(missing_columns)}")

    if data.duplicated(["city", "year"]).any():
        raise ValueError("data.csv存在重复的城市-年份记录")

    expected = {(city, year) for city in CITIES for year in DATA_YEARS}
    observed = set(zip(data["city"], data["year"], strict=True))
    if observed != expected:
        raise ValueError("data.csv没有完整覆盖10个城市和2014-2024年")

    return data.sort_values(["city", "year"]).reset_index(drop=True)


def calculate_population_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """计算人口增量、人口增长率和常住人口城镇化率。"""
    data = data.copy()
    grouped_population = data.groupby("city")["resident_population"]
    data["population_change"] = grouped_population.diff()
    data["population_growth_rate"] = grouped_population.pct_change(fill_method=None) * 100
    data["urbanization_rate"] = (
        data["urban_population"] / data["resident_population"] * 100
    )

    invalid_population = data["urban_population"] > data["resident_population"]
    if invalid_population.any():
        invalid_rows = data.loc[invalid_population, ["city", "year"]].to_dict("records")
        raise ValueError(f"城镇人口大于常住人口: {invalid_rows}")

    invalid_rate = ~data["urbanization_rate"].between(0, 100)
    if invalid_rate.any():
        invalid_rows = data.loc[invalid_rate, ["city", "year"]].to_dict("records")
        raise ValueError(f"城镇化率超出0%-100%: {invalid_rows}")

    return data


def interpolate_missing_vital_rates(data: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """用同一城市前后年份的线性趋势填补三项自然变动率。"""
    data = data.copy()
    missing_before = data[VITAL_RATE_COLUMNS].isna().any(axis=1)

    for column in VITAL_RATE_COLUMNS:
        data[column] = data.groupby("city")[column].transform(
            lambda values: values.interpolate(method="linear", limit_area="inside")
        )

    interpolated = missing_before & data[VITAL_RATE_COLUMNS].notna().all(axis=1)
    old_note = "官方公报未公布三项自然变动率，保留缺失值"
    new_note = "官方未公布，三项自然变动率采用相邻年份线性插值"
    for index in data.index[interpolated]:
        note_value = data.at[index, "quality_note"]
        current = "" if pd.isna(note_value) else str(note_value)
        current = current.replace(old_note, "").strip("；")
        if new_note not in current:
            current = f"{current}；{new_note}" if current else new_note
        data.at[index, "quality_note"] = current

    return data, int(interpolated.sum())


def validate_vital_rates(data: pd.DataFrame) -> pd.DataFrame:
    """检查自然增长率是否约等于出生率减死亡率。"""
    has_any_value = data[VITAL_RATE_COLUMNS].notna().any(axis=1)
    has_all_values = data[VITAL_RATE_COLUMNS].notna().all(axis=1)
    if (has_any_value & ~has_all_values).any():
        raise ValueError("出生率、死亡率和自然增长率必须成组填写")

    complete = data.loc[has_all_values, ["city", "year", *VITAL_RATE_COLUMNS]].copy()
    complete["rate_difference"] = complete["natural_growth_rate"] - (
        complete["birth_rate"] - complete["death_rate"]
    )
    return complete.loc[complete["rate_difference"].abs() > 0.02]


def validate_gdp(data: pd.DataFrame) -> None:
    """检查正式分析期的GDP和人均GDP是否完整且大于零。"""
    analysis_data = data[data["year"].isin(ANALYSIS_YEARS)]
    if analysis_data[GDP_COLUMNS].isna().any().any():
        raise ValueError("2015-2024年的GDP或人均GDP存在缺失值")
    if (analysis_data[GDP_COLUMNS] <= 0).any().any():
        raise ValueError("GDP和人均GDP必须大于零")


def validate_income(data: pd.DataFrame) -> None:
    """检查正式分析期的居民人均可支配收入。"""
    analysis_data = data[data["year"].isin(ANALYSIS_YEARS)]
    if analysis_data[INCOME_COLUMN].isna().any():
        raise ValueError("2015-2024年的居民人均可支配收入存在缺失值")
    if (analysis_data[INCOME_COLUMN] <= 0).any():
        raise ValueError("居民人均可支配收入必须大于零")


def validate_public_resources(data: pd.DataFrame) -> None:
    """检查正式分析期的教育和医疗资源指标是否完整且大于零。"""
    analysis_data = data[data["year"].isin(ANALYSIS_YEARS)]
    if analysis_data[RESOURCE_COLUMNS].isna().any().any():
        raise ValueError("2015-2024年的教育或医疗资源指标存在缺失值")
    if (analysis_data[RESOURCE_COLUMNS] <= 0).any().any():
        raise ValueError("教育和医疗资源指标必须大于零")


def configure_charts() -> None:
    """设置中文字体和图表风格。"""
    sns.set_theme(style="whitegrid")
    font_candidates = [
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\Deng.ttf"),
        Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
    ]
    font_path = next((path for path in font_candidates if path.exists()), None)
    if font_path is not None:
        matplotlib.font_manager.fontManager.addfont(str(font_path))
        font_name = matplotlib.font_manager.FontProperties(fname=str(font_path)).get_name()
        plt.rcParams["font.family"] = font_name
        plt.rcParams["font.sans-serif"] = [font_name]
    plt.rcParams["axes.unicode_minus"] = False


def save_line_chart(
    data: pd.DataFrame,
    column: str,
    title: str,
    ylabel: str,
    filename: str,
) -> None:
    """保存按城市分组的年度趋势折线图。"""
    plt.figure(figsize=(11, 6))
    sns.lineplot(data=data, x="year", y=column, hue="city", marker="o")
    plt.title(title)
    plt.xlabel("年份")
    plt.ylabel(ylabel)
    plt.legend(title="城市", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=160)
    plt.close()


def save_2024_comparison(data: pd.DataFrame) -> None:
    """保存2024年各城市主要指标对比图。"""
    data_2024 = data[data["year"] == 2024].copy()
    metrics = [
        ("resident_population", "常住人口", "万人"),
        ("gdp_per_capita", "人均GDP", "元/人"),
        ("disposable_income_per_capita", "居民人均可支配收入", "元/人"),
        ("physicians_per_1000", "每千人执业（助理）医师", "人/千人"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for axis, (column, title, ylabel) in zip(axes.ravel(), metrics, strict=True):
        chart_data = data_2024.sort_values(column, ascending=False)
        sns.barplot(data=chart_data, x=column, y="city", ax=axis, color="#4C78A8")
        axis.set_title(title)
        axis.set_xlabel(ylabel)
        axis.set_ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "2024_city_comparison.png", dpi=160)
    plt.close()


def save_correlation_heatmap(data: pd.DataFrame) -> None:
    """保存人口增长率和候选影响因素的相关性热力图。"""
    corr_data = data[list(MODEL_FACTOR_COLUMNS)].corr(numeric_only=True)
    labels = {
        "population_growth_rate": "人口增长率",
        "gdp_per_capita": "人均GDP",
        "urbanization_rate": "城镇化率",
        "disposable_income_per_capita": "人均收入",
        "college_students_per_10000": "每万人高校学生",
        "physicians_per_1000": "每千人医生",
        "hospital_beds_per_1000": "每千人床位",
        "natural_growth_rate": "自然增长率",
    }
    corr_data = corr_data.rename(index=labels, columns=labels)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr_data,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
    )
    plt.title("人口增长率与候选影响因素相关性")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()


def generate_figures(data: pd.DataFrame) -> list[str]:
    """生成第二问需要的基础可视化图表。"""
    configure_charts()
    analysis_data = data[data["year"].isin(ANALYSIS_YEARS)].copy()

    save_line_chart(
        analysis_data,
        "resident_population",
        "2015-2024年常住人口变化趋势",
        "常住人口（万人）",
        "population_trend.png",
    )
    save_line_chart(
        analysis_data,
        "population_growth_rate",
        "2015-2024年人口增长率变化趋势",
        "人口增长率（%）",
        "population_growth_rate_trend.png",
    )
    save_line_chart(
        analysis_data,
        "urbanization_rate",
        "2015-2024年城镇化率变化趋势",
        "城镇化率（%）",
        "urbanization_rate_trend.png",
    )
    save_2024_comparison(analysis_data)
    save_correlation_heatmap(analysis_data)

    return [
        "population_trend.png",
        "population_growth_rate_trend.png",
        "urbanization_rate_trend.png",
        "2024_city_comparison.png",
        "correlation_heatmap.png",
    ]


def save_feature_importance_chart(model_results: pd.DataFrame) -> None:
    """保存随机森林特征重要性图。"""
    importance_data = model_results.sort_values(
        "random_forest_importance", ascending=True
    )

    plt.figure(figsize=(9, 5.5))
    sns.barplot(
        data=importance_data,
        x="random_forest_importance",
        y="factor_name",
        color="#4C78A8",
    )
    plt.title("人口增长率影响因素重要性（随机森林）")
    plt.xlabel("特征重要性")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=160)
    plt.close()


def run_population_growth_model(data: pd.DataFrame) -> dict[str, float]:
    """建立人口增长率影响因素分析模型并保存结果。"""
    model_data = data[data["year"].isin(ANALYSIS_YEARS)].copy()
    model_data = model_data[[TARGET_COLUMN, *MODEL_FEATURE_COLUMNS]].dropna()

    x = model_data[MODEL_FEATURE_COLUMNS]
    y = model_data[TARGET_COLUMN]

    scaler = StandardScaler()
    x_scaled = pd.DataFrame(
        scaler.fit_transform(x),
        columns=MODEL_FEATURE_COLUMNS,
        index=x.index,
    )

    x_with_constant = sm.add_constant(x_scaled)
    linear_model = sm.OLS(y, x_with_constant).fit()

    forest_model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        max_depth=4,
        min_samples_leaf=3,
    )
    forest_model.fit(x, y)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        forest_model,
        x,
        y,
        cv=cv,
        scoring="r2",
    )

    correlations = x.corrwith(y)
    model_results = pd.DataFrame(
        {
            "factor": MODEL_FEATURE_COLUMNS,
            "factor_name": [MODEL_LABELS[column] for column in MODEL_FEATURE_COLUMNS],
            "correlation_with_growth_rate": [
                correlations[column] for column in MODEL_FEATURE_COLUMNS
            ],
            "linear_standardized_coef": [
                linear_model.params[column] for column in MODEL_FEATURE_COLUMNS
            ],
            "linear_p_value": [
                linear_model.pvalues[column] for column in MODEL_FEATURE_COLUMNS
            ],
            "random_forest_importance": forest_model.feature_importances_,
        }
    )
    model_results = model_results.sort_values(
        "random_forest_importance", ascending=False
    )
    model_results.to_csv(MODEL_RESULTS_FILE, index=False, encoding="utf-8-sig")
    save_feature_importance_chart(model_results)

    return {
        "sample_count": float(len(model_data)),
        "linear_r2": float(linear_model.rsquared),
        "random_forest_r2_train": float(forest_model.score(x, y)),
        "random_forest_r2_cv_mean": float(cv_scores.mean()),
    }


def tokenize_chinese_text(text: str) -> str:
    """将中文文本分词，并去掉常见虚词。"""
    domain_words = [
        "人口自然增长率",
        "劳动年龄人口",
        "城镇化",
        "公共服务",
        "人口吸引力",
        "自然增长率",
        "出生水平",
        "老龄化",
        "农村人口",
        "少子化",
        "人口流动",
        "产业转型",
        "就业机会",
        "医疗资源",
        "教育资源",
    ]
    for word in domain_words:
        jieba.add_word(word)

    stopwords = {
        "人口",
        "常住人口",
        "全年",
        "上年",
        "上一年",
        "继续",
        "同时",
        "影响",
        "有关",
        "说明",
        "高于",
        "少于",
        "超过",
        "受到",
        "有所",
        "郑州",
        "南阳",
        "周口",
        "三门峡",
        "较大",
        "较小",
        "以上",
        "以下",
        "一个",
        "方面",
        "共同",
        "城市",
        "全省",
        "全国",
    }
    words = []
    for word in jieba.lcut(text):
        word = word.strip()
        if len(word) < 2 or word in stopwords:
            continue
        words.append(word)
    return " ".join(words)


def analyze_population_texts() -> int:
    """对代表城市的人口相关文本进行TF-IDF关键词分析和词云展示。"""
    if not TEXT_CORPUS_FILE.exists():
        raise FileNotFoundError("缺少text_corpus.csv，无法进行文本分析")

    text_data = pd.read_csv(TEXT_CORPUS_FILE, encoding="utf-8-sig")
    text_data["tokens"] = text_data["text"].map(tokenize_chinese_text)

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(text_data["tokens"])
    feature_names = vectorizer.get_feature_names_out()

    keyword_rows = []
    for row_index, row in text_data.iterrows():
        weights = tfidf_matrix[row_index].toarray()[0]
        top_indexes = weights.argsort()[::-1][:10]
        for rank, index in enumerate(top_indexes, start=1):
            if weights[index] <= 0:
                continue
            keyword_rows.append(
                {
                    "city": row["city"],
                    "rank": rank,
                    "keyword": feature_names[index],
                    "tfidf_weight": weights[index],
                    "source_title": row["source_title"],
                    "source_url": row["source_url"],
                }
            )

    keywords = pd.DataFrame(keyword_rows)
    keywords.to_csv(TEXT_KEYWORDS_FILE, index=False, encoding="utf-8-sig")

    font_candidates = [
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\Deng.ttf"),
        Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
    ]
    font_path = next((path for path in font_candidates if path.exists()), None)
    wordcloud = WordCloud(
        font_path=str(font_path) if font_path is not None else None,
        width=1000,
        height=600,
        background_color="white",
        collocations=False,
        random_state=42,
    ).generate(" ".join(text_data["tokens"]))
    wordcloud.to_file(str(FIGURES_DIR / "population_text_wordcloud.png"))

    top_keywords = (
        keywords.groupby("city")
        .head(5)
        .groupby("city")["keyword"]
        .apply(lambda values: "、".join(values))
    )
    summary_lines = [
        "人口变化文本分析小结",
        "",
        "方法：选取郑州、南阳、周口、三门峡4个代表城市的人口相关官方文本摘要，使用jieba分词，并用TF-IDF提取每个城市的关键词。",
        "",
    ]
    for city, keyword_text in top_keywords.items():
        summary_lines.append(f"{city}：关键词为{keyword_text}。")
    summary_lines.extend(
        [
            "",
            "结合建模结果：随机森林模型显示，每万人高校学生数、自然增长率和城镇化率的重要性较高。文本中也反复出现就业、教育医疗、城镇化、出生下降、老龄化、人口流动等主题，说明人口变化既受自然增长影响，也受城市公共资源和就业吸引力影响。",
        ]
    )
    TEXT_SUMMARY_FILE.write_text("\n".join(summary_lines), encoding="utf-8")

    return len(keywords)


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    data = load_data()
    data = calculate_population_indicators(data)
    data, interpolated_rows = interpolate_missing_vital_rates(data)
    vital_rate_issues = validate_vital_rates(data)
    validate_gdp(data)
    validate_income(data)
    validate_public_resources(data)
    data.to_csv(DATA_FILE, index=False, encoding="utf-8-sig")
    figure_files = generate_figures(data)
    model_summary = run_population_growth_model(data)
    keyword_count = analyze_population_texts()

    analysis_data = data[data["year"].isin(ANALYSIS_YEARS)]

    indicator_columns = [
        column
        for column in data.columns
        if column not in {"city", "year", "source_completeness", "quality_note"}
    ]
    filled_values = int(data[indicator_columns].notna().sum().sum())

    print(f"数据表读取成功：{len(data)}行，{data['city'].nunique()}个城市。")
    print(f"正式分析数据：{len(analysis_data)}行（2015-2024年）。")
    complete_vital_rows = int(
        analysis_data[VITAL_RATE_COLUMNS].notna().all(axis=1).sum()
    )
    print(f"三项自然变动率完整：{complete_vital_rows}/{len(analysis_data)}行。")
    print(f"本次线性插值：{interpolated_rows}行。")
    complete_gdp_rows = int(analysis_data[GDP_COLUMNS].notna().all(axis=1).sum())
    print(f"GDP和人均GDP完整：{complete_gdp_rows}/{len(analysis_data)}行。")
    complete_income_rows = int(analysis_data[INCOME_COLUMN].notna().sum())
    print(f"居民人均可支配收入完整：{complete_income_rows}/{len(analysis_data)}行。")
    complete_resource_rows = int(
        analysis_data[RESOURCE_COLUMNS].notna().all(axis=1).sum()
    )
    print(f"教育和医疗资源指标完整：{complete_resource_rows}/{len(analysis_data)}行。")
    if not vital_rate_issues.empty:
        print("提醒：以下数值存在超过0.02‰的算术差异：")
        print(vital_rate_issues.to_string(index=False))
    print(f"当前已填写指标值：{filled_values}个。")
    print(f"已生成图表：{len(figure_files)}张，保存到figures文件夹。")
    print(f"模型样本量：{int(model_summary['sample_count'])}行。")
    print(f"线性回归R2：{model_summary['linear_r2']:.3f}。")
    print(f"随机森林训练R2：{model_summary['random_forest_r2_train']:.3f}。")
    print(f"随机森林5折交叉验证平均R2：{model_summary['random_forest_r2_cv_mean']:.3f}。")
    print("模型结果已保存到model_results.csv，特征重要性图已保存到figures文件夹。")
    print(f"文本关键词结果：{keyword_count}条，已保存到text_keywords.csv。")
    print("文本分析小结已保存到text_analysis_summary.txt。")


if __name__ == "__main__":
    main()
