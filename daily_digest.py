#!/usr/bin/env python3
"""每日RSS摘要生成器：抓取当天条目 -> AI汇总 -> 追加到RSS feed"""
import os
import re
import sys
import datetime
import logging
import hashlib
import feedparser
from feedgen.feed import FeedGenerator
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger()

BEIJING_TZ = datetime.timezone(datetime.timedelta(hours=8))

# ---------- 配置 ----------
RSS_FILE = "docs/feed.xml"          # 输出文件
HISTORY_FILE = "docs/seen_titles.txt"  # 历史标题记录（跨天去重）
MODEL = os.environ.get("LLM_MODEL", "glm-4-flash")
MAX_ITEMS = 200                      # 最多喂给LLM的条目数
CHAR_LIMIT = 200                     # 每条喂给LLM的摘要字数

def load_feeds():
    with open("feeds.txt") as f:
        return [line.strip() for line in f
                if line.strip() and not line.startswith("#")]

def fetch_today_items():
    """抓取所有源，返回今天的条目（按北京时间）"""
    today = datetime.datetime.now(BEIJING_TZ).date()
    items, failed = [], []
    for url in load_feeds():
        try:
            d = feedparser.parse(url)
            if d.bozo and not d.entries:
                failed.append(url)
                continue
            for e in d.entries:
                pub = e.get("published_parsed") or e.get("updated_parsed")
                if not pub:
                    continue
                pub_dt = datetime.datetime(*pub[:6], tzinfo=datetime.timezone.utc)
                # 统一转北京时间比较
                if pub_dt.astimezone(BEIJING_TZ).date() == today:
                    summary = re.sub(r"<[^>]+>", "", e.get("summary", ""))[:CHAR_LIMIT]
                    items.append({
                        "feed": d.feed.get("title", url)[:30],
                        "title": e.get("title", "").strip(),
                        "link": e.get("link", ""),
                        "summary": summary,
                    })
        except Exception as ex:
            log.warning("抓取失败 %s: %s", url, ex)
            failed.append(url)
    if failed:
        log.warning("以下源抓取异常: %s", failed)
    return items

def normalize_title(t):
    """标题归一化，用于去重"""
    return re.sub(r"[^\w\u4e00-\u9fff]", "", t.lower())

def dedup(items):
    """三级去重：精确链接 -> 标题指纹 -> 历史记录"""
    seen_links, seen_titles, result = set(), set(), []
    # 加载历史标题（防止重复推同一事件跨天出现）
    hist = set()
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, encoding="utf-8") as f:
            hist = set(line.strip() for line in f)
    for it in items:
        link_key = hashlib.md5(it["link"].encode()).hexdigest()
        title_key = normalize_title(it["title"])
        if link_key in seen_links or title_key in seen_titles or title_key in hist:
            continue
        if not title_key:  # 标题为空跳过
            continue
        seen_links.add(link_key)
        seen_titles.add(title_key)
        result.append(it)
    # 记录今天的标题，追加进历史文件（保留最近14天用日期前缀，简化版直接全量追加）
    os.makedirs("docs", exist_ok=True)
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        for it in result:
            f.write(normalize_title(it["title"]) + "\n")
    return result

SENSITIVE_FALLBACK = "<p>该部分内容未能生成摘要（模型审核未通过）。</p>"

# 分类规则：按顺序匹配，命中即归入该类
# ============ 分类规则 ============
# 注意顺序即优先级：财经放在科技前，避免"英伟达评级"这类金融新闻被科技抢先
CATEGORY_RULES = [
    ("财经与商业", ["股市", "A股", "港股", "美股", "成交额", "退市", "房企", "房价",
                    "医保", "投资", "融资", "收购", "美元", "关税", "反补贴", "供应链",
                    "债务", "借债", "券商", "油价", "原油", "评级", "标普", "市值",
                    "财报", "营收", "涨停", "跌停", "央行", "降息", "降准", "汇率"]),
    ("AI与科技",   ["AI", "人工智能", "OpenAI", "大模型", "GPT", "Kimi", "DeepSeek",
                    "英伟达", "黄仁勋", "Anthropic", "Claude", "Gemini", "SpaceX",
                    "星舰", "芯片", "半导体", "光刻机", "机器人", "算力", "苹果",
                    "华为", "小米", "腾讯", "阿里", "字节", "互联网", "操作系统",
                    "发布", "开源"]),
    ("国际政治",   ["特朗普", "美国", "俄罗斯", "乌克兰", "泽连斯基", "韩国", "朝鲜",
                    "日本", "欧盟", "欧洲", "巴西", "墨西哥", "加拿大", "荷兰",
                    "玻利维亚", "也门", "胡塞", "古巴", "波兰", "法国", "缅北",
                    "美军", "伊朗", "霍尔木兹", "以色列", "内塔尼亚胡", "北约",
                    "联合国", "外交", "制裁", "停火"]),
    ("国内时政",   ["我国", "中共中央", "国台办", "发改委", "商务部", "国务院",
                    "省委", "副省长", "台海", "两岸", "海峡两岸", "中央", "部长",
                    "市政府", "上海市", "寒潮", "预警", "建党", "国庆"]),
    ("社会与其他", []),
]

# 标题命中权重 ×2，摘要命中 ×1（标题更能代表新闻主题）
def classify(item):
    title = item.get('title', "")
    summary = item.get('summary') or ""
    scores = {}
    for name, keywords in CATEGORY_RULES:
        score = 0
        for k in keywords:
            if k in title:
                score += 2
            elif k in summary:
                score += 1
        if score > 0:
            scores[name] = score
    if not scores:
        return "社会与其他"
    # 得分相同则按 CATEGORY_RULES 里的顺序（越靠前优先）
    return max(scores.items(), key=lambda kv: (kv[1], -CATEGORY_RULES.index(kv[0])))[0]


def safe_batch(lines, batch_no=0):
    """调用LLM处理一小批；失败后自动减半重试一次，仍失败返回空串"""
    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ.get("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
    )

    def _call(ls):
        prompt = """请将以下新闻条目整理成要点式摘要（HTML的<ul><li>格式），每条一句话概括，合并同一事件。只输出HTML片段，不要任何解释：

""" + "\n".join(ls)
        resp = client.chat.completions.create(
            model=os.environ.get("LLM_MODEL", "glm-4-flash"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        return resp.choices[0].message.content

    try:
        return _call(lines)
    except Exception as ex:
        log.warning("批次%d调用失败，减半重试: %s", batch_no, str(ex)[:120])
        if len(lines) >= 2:
            mid = len(lines) // 2
            left = right = ""
            try:
                left = _call(lines[:mid])
            except Exception:
                log.warning("批次%d前半仍失败，放弃", batch_no)
            try:
                right = _call(lines[mid:])
            except Exception:
                log.warning("批次%d后半仍失败，放弃", batch_no)
            return left + right
        return ""


def summarize(items):
    today = datetime.datetime.now(BEIJING_TZ).strftime("%Y年%m月%d日")

    # ---------- 1. 按分类分组 ----------
    grouped = {}
    for it in items:
        grouped.setdefault(classify(it), []).append(it)

    # ---------- 2. 每个分类内部再分批摘要 ----------
    sections_html = []
    all_top = []                       # 供总览使用：(分类, 标题, 来源)
    for cat, cat_items in grouped.items():
        lines = [f"【{it['feed']}】{it['title']}：{it['summary']}" for it in cat_items]
        log.info("分类[%s] 共 %d 条", cat, len(cat_items))

        body = ""
        BATCH = 15
        for i in range(0, len(lines), BATCH):
            body += safe_batch(lines[i:i+BATCH], batch_no=i // BATCH + 1)
        if not body:
            log.warning("分类[%s] 全部批次失败，跳过该节", cat)
            continue
        sections_html.append(f"<h2>{cat}（{len(cat_items)}条）</h2>{body}")

        # 收集总览素材：每类取前3条，但同一来源最多取2条，避免总览被单一源刷屏
        feed_count = {}
        taken = 0
        for it in cat_items:
            if taken >= 3:
                break
            n = feed_count.get(it['feed'], 0)
            if n >= 2:
                continue
            feed_count[it['feed']] = n + 1
            all_top.append((cat, it['title'], it['feed']))
            taken += 1

    # ---------- 3. 生成「今日总览」----------
    overview = ""
    if all_top:
        top_lines = [f"[{c}] {t}" for c, t, _ in all_top]
        overview = safe_batch(
            ["请基于下面这些今日重点新闻（[方括号]内为主题分类），写一段150字以内的中文「今日总览」，覆盖各分类的重点，直接输出HTML的<p>段落：\n\n"
             + "\n".join(top_lines)],
            batch_no=0,
        )
        if not overview:
            # 总览失败时降级：直接用标题列表，不让该节空白
            overview = "<ul>" + "".join(f"<li>{t}</li>" for t in top_lines[:10]) + "</ul>"

    return f"<h2>今日总览</h2>{overview}" + "\n".join(sections_html)



def load_existing_entries():
    """从已有 feed.xml 读取历史条目，用于追加（feedgen 不支持原地改，需重建）"""
    entries = []
    if os.path.exists(RSS_FILE):
        d = feedparser.parse(RSS_FILE)
        for e in d.entries:
            entries.append({
                "id": e.get("id", e.get("link", e.get("title", ""))),
                "title": e.get("title", ""),
                "content": e.get("content", [{}])[0].get("value", e.get("summary", "")),
                "published": e.get("published_parsed"),
            })
    return entries

def write_rss(digest_html):
    today = datetime.datetime.now(BEIJING_TZ)
    title = f"AI日报 {today:%Y-%m-%d}"
    site = os.environ.get("SITE_URL", "https://example.github.io/daily-digest")

    fg = FeedGenerator()
    fg.id(site)
    fg.title("我的AI日报")
    fg.link(href=site)
    fg.description("每日RSS源AI摘要汇总")
    fg.language("zh-CN")

    # 今天的条目放最前
    fe = fg.add_entry()
    fe.id(f"{site}/daily-{today:%Y-%m-%d}")
    fe.title(title)
    fe.link(href=site)
    fe.content(digest_html, type="html")
    fe.published(today)

    # 追加历史条目
    for e in load_existing_entries()[:100]:  # 最多保留100条历史
        he = fg.add_entry()
        he.id(e["id"])
        he.title(e["title"])
        if e["published"]:
            he.published(datetime.datetime(*e["published"][:6], tzinfo=datetime.timezone.utc))

    os.makedirs("docs", exist_ok=True)
    fg.rss_file(RSS_FILE)
    log.info("已写入 %s", RSS_FILE)

def main():
    items = fetch_today_items()
    log.info("今日共抓到 %d 条原始条目", len(items))
    if not items:
        log.info("今天没有新条目，跳过")
        sys.exit(0)
    items = dedup(items)
    log.info("去重后 %d 条", len(items))
    if not items:
        log.info("去重后无内容，跳过")
        sys.exit(0)
    digest = summarize(items)
    write_rss(digest)
    log.info("✅ 日报生成完成")

if __name__ == "__main__":
    main()
