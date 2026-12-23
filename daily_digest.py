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

def safe_batch(lines):
    """调用一次LLM处理一小批，失败时返回兜底文本"""
    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ.get("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
    )
    prompt = """请将以下新闻条目整理成要点式摘要（HTML的<ul><li>格式），每条一句话概括，合并同一事件。只输出HTML片段，不要任何解释：

""" + "\n".join(lines)
    try:
        resp = client.chat.completions.create(
            model=os.environ.get("LLM_MODEL", "glm-4-flash"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        return resp.choices[0].message.content
    except Exception as ex:
        log.warning("该批次调用失败，跳过: %s", str(ex)[:120])
        return SENSITIVE_FALLBACK

def summarize(items):
    """分批摘要 + 汇总成日报"""
    lines = [f"【{it['feed']}】{it['title']}：{it['summary']}" for it in items]
    today = datetime.datetime.now(BEIJING_TZ).strftime("%Y年%m月%d日")

    # 每批15条，分批调用
    BATCH = 15
    sections = []
    for i in range(0, len(lines), BATCH):
        log.info("处理第 %d 批 (%d条)...", i // BATCH + 1, len(lines[i:i+BATCH]))
        sections.append(safe_batch(lines[i:i+BATCH]))

    # 把各批摘要合并成最终日报
    body = "\n".join(s for s in sections)
    overview = safe_batch(["请基于下面这份今日要点列表，写一段100字以内的中文「今日总览」，直接输出HTML的<p>段落：\n\n" + body[:3000]])

    return f"<h2>今日总览</h2>{overview}<h2>详细摘要</h2>{body}"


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
