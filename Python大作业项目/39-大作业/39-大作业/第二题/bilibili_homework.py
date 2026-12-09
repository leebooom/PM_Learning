import csv
import hashlib
import html
import json
import os
import time
import urllib.parse
import urllib.request
import uuid
from datetime import datetime


TOP_N = 50
COMMENT_N = 10
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WBI_KEYS = None

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://www.bilibili.com/v/popular/rank/all",
    "Origin": "https://www.bilibili.com",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

if os.environ.get("BILI_COOKIE"):
    HEADERS["Cookie"] = os.environ["BILI_COOKIE"]
else:
    HEADERS["Cookie"] = f"buvid3={uuid.uuid4()}infoc; b_nut={int(time.time())}"


def get_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as res:
        return json.loads(res.read().decode("utf-8", "ignore"))


def make_query(params):
    return urllib.parse.urlencode(params, quote_via=urllib.parse.quote)


def get_wbi_keys():
    global WBI_KEYS
    if WBI_KEYS:
        return WBI_KEYS
    data = get_json("https://api.bilibili.com/x/web-interface/nav")
    img_url = data["data"]["wbi_img"]["img_url"]
    sub_url = data["data"]["wbi_img"]["sub_url"]
    img_key = img_url.rsplit("/", 1)[1].split(".")[0]
    sub_key = sub_url.rsplit("/", 1)[1].split(".")[0]
    WBI_KEYS = (img_key, sub_key)
    return WBI_KEYS


def wbi_sign(params):
    img_key, sub_key = get_wbi_keys()
    tab = [
        46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
        27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
        37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
        22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
    ]
    mixin_key = "".join((img_key + sub_key)[i] for i in tab)[:32]
    params = {k: str(v).translate(str.maketrans("", "", "!'()*")) for k, v in params.items()}
    params["wts"] = str(int(time.time()))
    query = make_query(dict(sorted(params.items())))
    params["w_rid"] = hashlib.md5((query + mixin_key).encode()).hexdigest()
    return params


def safe_num(x):
    try:
        return int(x)
    except Exception:
        return 0


def clean_text(s):
    return str(s or "").replace("\n", " ").replace("\r", " ").strip()


def write_csv(name, rows, fields):
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def get_rank():
    urls = [
        "https://api.bilibili.com/x/web-interface/ranking/v2?rid=0&type=all",
        "https://api.bilibili.com/x/web-interface/ranking?rid=0&day=3&type=1&arc_type=0",
    ]
    data = None
    for url in urls:
        data = get_json(url)
        if data.get("code") == 0:
            break
    if data.get("code") != 0:
        raise RuntimeError("排行榜接口失败：" + str(data.get("message")))

    shipin_list = []
    for i, item in enumerate(data["data"]["list"][:TOP_N], 1):
        stat = item.get("stat", {})
        view = safe_num(stat.get("view"))
        like = safe_num(stat.get("like"))
        danmu = safe_num(stat.get("danmaku"))
        reply = safe_num(stat.get("reply"))
        hudong = like + danmu + reply
        shipin_list.append(
            {
                "rank": i,
                "aid": item.get("aid"),
                "bvid": item.get("bvid"),
                "title": clean_text(item.get("title")),
                "up_name": clean_text((item.get("owner") or {}).get("name")),
                "view": view,
                "like": like,
                "danmu": danmu,
                "reply": reply,
                "fenqu": clean_text(item.get("tname")),
                "pubdate": datetime.fromtimestamp(safe_num(item.get("pubdate"))).strftime(
                    "%Y-%m-%d"
                ),
                "hudong_rate": round(hudong / view, 4) if view else 0,
                "like_rate": round(like / view, 4) if view else 0,
                "danmu_rate": round(danmu / view, 4) if view else 0,
                "reply_rate": round(reply / view, 4) if view else 0,
            }
        )
    return shipin_list


def get_hot_comments(aid, bvid):
    urls = []
    for mode in (3, 2):
        for next_page in range(3):
            params = wbi_sign(
                {
                    "type": 1,
                    "oid": aid,
                    "mode": mode,
                    "next": next_page,
                    "ps": COMMENT_N,
                    "plat": 1,
                    "web_location": 1315875,
                }
            )
            urls.append("https://api.bilibili.com/x/v2/reply/wbi/main?" + make_query(params))
            urls.append(
                f"https://api.bilibili.com/x/v2/reply/main?type=1&oid={aid}"
                f"&mode={mode}&next={next_page}&ps={COMMENT_N}"
            )
    for sort_id in (2, 1, 0):
        for pn in range(1, 4):
            urls.append(
                f"https://api.bilibili.com/x/v2/reply?type=1&oid={aid}"
                f"&sort={sort_id}&pn={pn}&ps={COMMENT_N}"
            )
    all_replies = []
    seen = set()
    for url in urls:
        try:
            data = get_json(url)
            data2 = data.get("data") or {}
            for key in ("top_replies", "replies"):
                for r in data2.get(key) or []:
                    rpid = r.get("rpid") or id(r)
                    if rpid not in seen:
                        all_replies.append(r)
                        seen.add(rpid)
            if len(all_replies) >= COMMENT_N:
                return all_replies[:COMMENT_N]
        except Exception:
            pass
    return all_replies[:COMMENT_N]


good_words = set("好 看 强 牛 喜欢 支持 感动 厉害 优秀 精彩 赞 神 燃 泪目 快乐 舒服 有趣 三连 投币 宝藏".split())
bad_words = set("差 烂 坏 尬 骂 失望 无聊 难看 恶心 离谱 退坑 破防 难受 讨厌 崩 诈骗".split())
ask_words = set("吗 呢 怎么 为什么 啥 哪里 求 有无 能不能 谁 请问".split())
support_words = set("三连 投币 点赞 关注 支持 收藏 来了 第一 加油".split())
talk_words = set("觉得 感觉 认为 因为 但是 所以 其实 建议 分析 细节 观点".split())
video_words = set("视频 剪辑 画质 配乐 字幕 文案 节奏 up UP 作者".split())
fun_words = set("哈哈 笑死 绷 典 乐 草 泪目 破防".split())


def has_any(text, words):
    return any(w in text for w in words)


def fenxi_pinglun(text):
    text = clean_text(text)
    pos = sum(text.count(w) for w in good_words)
    neg = sum(text.count(w) for w in bad_words)
    score = (pos - neg) / (pos + neg + 1)
    if score > 0.15:
        qinggan = "正向"
    elif score < -0.15:
        qinggan = "负向"
    else:
        qinggan = "中性"

    if "?" in text or "？" in text or has_any(text, ask_words):
        yitu = "提问求助"
    elif has_any(text, support_words):
        yitu = "支持互动"
    elif has_any(text, talk_words):
        yitu = "观点讨论"
    elif has_any(text, video_words):
        yitu = "内容评价"
    elif has_any(text, fun_words):
        yitu = "情绪/玩梗"
    else:
        yitu = "普通表达"

    l = len(text)
    quality_score = min(45, l * 1.5)
    quality_score += 20 if has_any(text, talk_words) else 0
    quality_score += 15 if "，" in text or "。" in text or "," in text or "." in text else 0
    quality_score -= 15 if l <= 4 else 0
    quality_score = max(0, min(100, round(quality_score)))
    if quality_score >= 60:
        zhiliang = "高"
    elif quality_score >= 35:
        zhiliang = "中"
    else:
        zhiliang = "低"

    return qinggan, yitu, zhiliang, round(score, 3), quality_score


def crawl_comments(shipin_list):
    pinglun_list = []
    for v in shipin_list:
        replies = get_hot_comments(v["aid"], v["bvid"])
        for j, r in enumerate(replies, 1):
            member = r.get("member") or {}
            content = r.get("content") or {}
            text = clean_text(content.get("message"))
            qinggan, yitu, zhiliang, q_score, z_score = fenxi_pinglun(text)
            pinglun_list.append(
                {
                    "video_rank": v["rank"],
                    "bvid": v["bvid"],
                    "video_title": v["title"],
                    "comment_rank": j,
                    "user_name": clean_text(member.get("uname")),
                    "comment": text,
                    "comment_like": safe_num(r.get("like")),
                    "sentiment": qinggan,
                    "intent": yitu,
                    "quality": zhiliang,
                    "sentiment_score": q_score,
                    "quality_score": z_score,
                }
            )
        time.sleep(0.25)
    return pinglun_list


def avg(nums):
    nums = list(nums)
    return round(sum(nums) / len(nums), 4) if nums else 0


def make_fenqu_stats(shipin_list):
    total = len(shipin_list)
    groups = {}
    for v in shipin_list:
        groups.setdefault(v["fenqu"], []).append(v)

    rows = []
    for fenqu, arr in sorted(groups.items(), key=lambda x: len(x[1]), reverse=True):
        rows.append(
            {
                "fenqu": fenqu,
                "video_count": len(arr),
                "count_rate": round(len(arr) / total, 4),
                "avg_view": round(avg(v["view"] for v in arr), 2),
                "avg_like": round(avg(v["like"] for v in arr), 2),
                "avg_danmu": round(avg(v["danmu"] for v in arr), 2),
                "avg_reply": round(avg(v["reply"] for v in arr), 2),
                "avg_hudong_rate": avg(v["hudong_rate"] for v in arr),
            }
        )
    return rows


def count_by(rows, key):
    d = {}
    for row in rows:
        d[row[key]] = d.get(row[key], 0) + 1
    return d


def bar_svg(rows, name_col, value_col, title, unit=""):
    rows = rows[:10]
    if not rows:
        return "<p>暂无数据</p>"
    w, h = 760, 320
    left, right, top, bottom = 120, 40, 35, 45
    max_v = max(float(r[value_col]) for r in rows) or 1
    step = (h - top - bottom) / len(rows)
    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">',
        f'<text x="{left}" y="22" font-size="15" font-weight="600">{html.escape(title)}</text>',
    ]
    for i, r in enumerate(rows):
        y = top + i * step + 6
        val = float(r[value_col])
        bw = (w - left - right) * val / max_v
        label = str(r[name_col])
        parts.append(f'<text x="8" y="{y+14}" font-size="12">{html.escape(label[:12])}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="{step*0.55:.1f}" fill="#5b8ff9"></rect>')
        parts.append(f'<text x="{left+bw+6}" y="{y+14}" font-size="12">{val:g}{unit}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def make_report(shipin_list, fenqu_stats, pinglun_list):
    top_video = shipin_list[0]
    avg_rate = avg(v["hudong_rate"] for v in shipin_list)
    sentiment_count = count_by(pinglun_list, "sentiment")
    intent_count = count_by(pinglun_list, "intent")
    quality_count = count_by(pinglun_list, "quality")

    good_videos = sorted(shipin_list, key=lambda x: x["hudong_rate"], reverse=True)[:8]
    top_ups = sorted(count_by(shipin_list, "up_name").items(), key=lambda x: x[1], reverse=True)[:8]
    up_rows = [{"up": k, "num": v} for k, v in top_ups]

    sentiment_rows = [{"name": k, "num": v} for k, v in sentiment_count.items()]
    intent_rows = [{"name": k, "num": v} for k, v in intent_count.items()]

    lines = []
    lines.append("<!doctype html><meta charset='utf-8'>")
    lines.append("<title>B站全站排行榜分析报告</title>")
    lines.append(
        "<style>body{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:980px;margin:28px auto;"
        "line-height:1.7;color:#222}h1,h2{line-height:1.3}.box{background:#f6f7fb;border:1px solid #e6e8f0;"
        "padding:16px;margin:14px 0;border-radius:8px}table{border-collapse:collapse;width:100%;font-size:14px}"
        "td,th{border:1px solid #ddd;padding:7px;text-align:left}th{background:#f3f3f3}"
        "svg{width:100%;height:auto;background:#fff;margin:8px 0}</style>"
    )
    lines.append("<h1>B站全站排行榜 Top50 数据分析报告</h1>")
    lines.append(f"<p>数据抓取时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>")
    lines.append("<div class='box'>")
    lines.append(f"<b>榜首视频：</b>{html.escape(top_video['title'])}<br>")
    lines.append(f"<b>UP主：</b>{html.escape(top_video['up_name'])}<br>")
    lines.append(f"<b>Top50 平均互动率：</b>{avg_rate:.2%}<br>")
    lines.append(f"<b>共抓取评论：</b>{len(pinglun_list)} 条")
    lines.append("</div>")

    lines.append("<h2>1. 分区表现</h2>")
    lines.append(bar_svg(fenqu_stats, "fenqu", "video_count", "各分区上榜数量"))
    lines.append(bar_svg(fenqu_stats, "fenqu", "avg_hudong_rate", "各分区平均互动率", ""))
    lines.append("<table><tr><th>分区</th><th>数量</th><th>占比</th><th>平均播放</th><th>平均互动率</th></tr>")
    for r in fenqu_stats:
        lines.append(
            f"<tr><td>{html.escape(r['fenqu'])}</td><td>{r['video_count']}</td>"
            f"<td>{r['count_rate']:.2%}</td><td>{r['avg_view']:.0f}</td>"
            f"<td>{r['avg_hudong_rate']:.2%}</td></tr>"
        )
    lines.append("</table>")

    lines.append("<h2>2. 评论分析</h2>")
    lines.append(bar_svg(sentiment_rows, "name", "num", "评论情感分布"))
    lines.append(bar_svg(intent_rows, "name", "num", "评论意图分布"))
    lines.append(
        "<p>评论质量数量："
        + "，".join(f"{k}：{v}" for k, v in quality_count.items())
        + "</p>"
    )

    lines.append("<h2>3. 深入挖掘</h2>")
    lines.append("<p>按互动率排序后，能看到部分视频播放量不是最高，但点赞、弹幕、评论转化更强，说明粉丝参与度更高。</p>")
    lines.append("<table><tr><th>排名</th><th>标题</th><th>UP主</th><th>分区</th><th>互动率</th></tr>")
    for v in good_videos:
        lines.append(
            f"<tr><td>{v['rank']}</td><td>{html.escape(v['title'])}</td>"
            f"<td>{html.escape(v['up_name'])}</td><td>{html.escape(v['fenqu'])}</td>"
            f"<td>{v['hudong_rate']:.2%}</td></tr>"
        )
    lines.append("</table>")
    lines.append(bar_svg(up_rows, "up", "num", "上榜次数较多的 UP主"))

    lines.append("<h2>4. 简短结论</h2>")
    lines.append("<ul>")
    if fenqu_stats:
        lines.append(f"<li>{html.escape(fenqu_stats[0]['fenqu'])} 分区上榜数量最多，说明该类内容在当前榜单中更容易形成全站热度。</li>")
        best_rate = max(fenqu_stats, key=lambda x: x["avg_hudong_rate"])
        lines.append(f"<li>{html.escape(best_rate['fenqu'])} 平均互动率最高，用户参与意愿更强。</li>")
    if sentiment_count:
        main_sentiment = max(sentiment_count.items(), key=lambda x: x[1])[0]
        lines.append(f"<li>热门评论以“{main_sentiment}”为主，说明头部视频评论区整体反馈偏向这一类情绪。</li>")
    lines.append("<li>后续可以继续扩展到不同日期、不同分区榜单，比较内容热度是否具有周期性。</li>")
    lines.append("</ul>")

    path = os.path.join(OUT_DIR, "bilibili_report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def main():
    print("开始爬取排行榜...")
    shipin_list = get_rank()
    print("开始爬取热门评论...")
    pinglun_list = crawl_comments(shipin_list)
    print("开始做统计分析...")
    fenqu_stats = make_fenqu_stats(shipin_list)

    comment_fields = [
        "video_rank",
        "bvid",
        "video_title",
        "comment_rank",
        "user_name",
        "comment",
        "comment_like",
        "sentiment",
        "intent",
        "quality",
        "sentiment_score",
        "quality_score",
    ]
    video_fields = list(shipin_list[0].keys())
    fenqu_fields = list(fenqu_stats[0].keys())

    write_csv("bilibili_top50.csv", shipin_list, video_fields)
    write_csv("bilibili_comments.csv", pinglun_list, comment_fields)
    write_csv("bilibili_fenqu_stats.csv", fenqu_stats, fenqu_fields)
    write_csv("bilibili_comment_analysis.csv", pinglun_list, comment_fields)
    make_report(shipin_list, fenqu_stats, pinglun_list)

    print("完成！文件已生成在 outputs 文件夹。")
    print("视频数量：", len(shipin_list), "评论数量：", len(pinglun_list))


if __name__ == "__main__":
    main()
