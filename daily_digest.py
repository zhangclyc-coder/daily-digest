#!/usr/bin/env python3
"""每日RSS摘要生成器：抓取当天条目 -> 分类 -> AI汇总 -> 追加到RSS feed"""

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
RSS_FILE = "docs/feed.xml"            # 输出文件
HISTORY_FILE = "docs/seen_titles.txt" # 历史标题记录（跨天去重，格式：日期|标题指纹）
MODEL = os.environ.get("LLM_MODEL", "glm-4-flash")
MAX_ITEMS = 200   # 最多喂给LLM的条目数
CHAR_LIMIT = 200  # 每条喂给LLM的摘要字数
BATCH_SIZE = 15   # 每批喂给LLM的条目数
KEEP_ENTRIES = 100  # feed.xml 最多保留的历史条目数


def load_feeds():
    with open("feeds.txt") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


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
    """三级去重：本轮链接/标题去重 + 只过滤「今天之前」的历史记录。
    历史文件格式：2026-12-23|标题指纹
    当天重跑时：已写入今天的条目跳过且不重复写历史，但不当作异常。"""
    today_str = datetime.datetime.now(BEIJING_TZ).strftime("%Y-%m-%d")

    seen_links, seen_titles = set(), set()
    hist_before_today = set()   # 今天之前的旧指纹 → 真正过滤
    hist_today = set()          # 今天已写入的指纹 → 跳过但不算异常

    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or "|" not in line:
                    continue  # 忽略旧格式/空行
                date_str, fp = line.split("|", 1)
                if date_str == today_str:
                    hist_today.add(fp)
                else:
                    hist_before_today.add(fp)

    result, dup_old, dup_today = [], 0, 0
    for it in items:
        link_key = hashlib.md5(it["link"].encode()).hexdigest()
        title_key = normalize_title(it["title"])
        if not title_key:
            continue  # 标题为空跳过
        if link_key in seen_links or title_key in seen_titles:
            continue  # 本轮内重复
        if title_key in hist_before_today:
            dup_old += 1
            continue  # 以前推过 → 真正的旧闻
        if title_key in hist_today:
            dup_today += 1
            continue  # 今天重跑已写过 → 跳过但不追加历史
        seen_links.add(link_key)
        seen_titles.add(title_key)
        result.append(it)

    log.info("去重后 %d 条（过滤历史旧闻 %d，当天已推送 %d）",
             len(result), dup_old, dup_today)

    # 新增条目的指纹写入历史（带日期）
    os.makedirs("docs", exist_ok=True)
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        for it in result:
            f.write(f"{today_str}|{normalize_title(it['title'])}\n")

    return result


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

# 分类名 → 优先级序号（用于同分裁决，避免直接 index 崩溃）
CATEGORY_ORDER = {name: i for i, (name, _) in enumerate(CATEGORY_RULES)}


def classify(item):
    """标题命中权重×2，摘要命中×1；得分最高者胜出，同分按规则表顺序"""
    title = item.get("title", "")
    summary = item.get("summary") or ""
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
    return max(scores.items(), key=lambda kv: (kv[1], -CATEGORY_ORDER.get(kv[0], 99)))[0]


def _llm(prompt):
    """底层：单次LLM调用，失败直接抛异常"""
    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ.get("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
    )
    resp = client.chat.completions.create(
        model=os.environ.get("LLM_MODEL", "glm-4-flash"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return resp.choices[0].message.content


def digest_batch(lines, batch_no=0, depth=0):
    """分节摘要：整批失败 → 递归减半 → 单条仍失败才放弃。
    敏感条目会在递归中被逐条隔离，无辜条目全部救回。"""
    prompt = """请将以下新闻条目整理成要点式摘要（HTML的<ul><li>格式），每条一句话概括，合并同一事件。只输出HTML片段，不要任何解释：

""" + "\n".join(lines)
    try:
        return _llm(prompt)
    except Exception as ex:
        log.warning("%s批次%d调用失败: %s", "  " * depth, batch_no, str(ex)[:80])
        if len(lines) <= 1:
            log.warning("%s单条「%s…」被拦，放弃该条", "  " * depth, lines[0][:30] if lines else "")
            return ""
        mid = len(lines) // 2
        left = digest_batch(lines[:mid], batch_no, depth + 1)
        right = digest_batch(lines[mid:], batch_no, depth + 1)
        return left + right


def overview_batch(top_lines, depth=0):
    """总览草稿：递归减半救回，返回各片段拼接的草稿文本（供合并润色用）"""
    prompt = ("下面是今日部分重点新闻（[方括号]内为主题分类）。请写一段100字以内的中文新闻综述，"
              "概括这些新闻的要点。要求：①严格只依据列出的新闻内容，不要编造或补充未提及的信息；"
              "②直接输出正文，不要加「今日总览」之类的标题开头：\n\n" + "\n".join(top_lines))
    try:
        return _llm(prompt)
    except Exception as ex:
        log.warning("总览调用失败，减半重试: %s", str(ex)[:80])
        if len(top_lines) <= 1:
            return ""
        mid = len(top_lines) // 2
        left = overview_batch(top_lines[:mid], depth + 1)
        right = overview_batch(top_lines[mid:], depth + 1)
        return (left + "\n" + right).strip()
        

def merge_overview(raw_text):
    """把递归救回的多个总览片段合并改写成一段连贯总览；失败则退回拼接原文"""
    if not raw_text:
        return ""
    prompt = ("以下是分段生成的今日新闻综述草稿，各段可能覆盖不同侧重、内容有重叠。"
              "请把它们合并改写成一段150字以内、连贯通顺的中文「今日总览」段落。"
              "要求：①只使用草稿中出现的信息，不要新增任何新闻内容；"
              "②去掉重复表述，按「国际—财经—社会—科技」的顺序组织；"
              "③直接输出HTML的<p>段落，不要标题：\n\n" + raw_text)
    try:
        return _llm(prompt)
    except Exception as ex:
        log.warning("总览合并失败，退回拼接草稿: %s", str(ex)[:80])
        # 退回时至少把片段间的"今日总览："前缀清理掉，避免多段重复开头
        cleaned = re.sub(r"(</?p>|今日总览[：:]?\s*)", "", raw_text).strip()
        return "<p>" + cleaned.replace("\n", " ") + "</p>"



def summarize(items):
    """分类 → 分批摘要 → 生成总览，返回完整HTML"""
    # ---------- 1. 按分类分组 ----------
    grouped = {}
    for it in items:
        grouped.setdefault(classify(it), []).append(it)

    # ---------- 2. 每个分类内部再分批摘要 ----------
    sections_html = []
    all_top = []  # 供总览使用：(分类, 标题)
    for cat, cat_items in grouped.items():
        lines = [f"【{it['feed']}】{it['title']}：{it['summary']}" for it in cat_items]
        log.info("分类[%s] 共 %d 条", cat, len(cat_items))

        body = ""
        for i in range(0, len(lines), BATCH_SIZE):
            body += digest_batch(lines[i:i + BATCH_SIZE], batch_no=i // BATCH_SIZE + 1)
        if not body:
            log.warning("分类[%s] 全部条目被拦，跳过该节", cat)
            continue
        sections_html.append(f"<h2>{cat}（{len(cat_items)}条）</h2>{body}")

        # 收集总览素材：每类取前3条，同一来源最多取2条，避免单一源刷屏
        feed_count = {}
        taken = 0
        for it in cat_items:
            if taken >= 3:
                break
            n = feed_count.get(it["feed"], 0)
            if n >= 2:
                continue
            feed_count[it["feed"]] = n + 1
            all_top.append((cat, it["title"]))
            taken += 1


    # ---------- 3. 生成「今日总览」----------
    overview = ""
    if all_top:
        top_lines = [f"[{c}] {t}" for c, t in all_top]
        # 第一步：递归救回得到草稿片段
        draft = overview_batch(top_lines)
        if draft:
            # 第二步：合并润色成一段连贯总览
            overview = merge_overview(draft)
        if not overview:
            # 极端情况兜底：全部被拦时用标题列表
            log.warning("总览全部被拦，降级为标题列表")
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
    now = datetime.datetime.now(BEIJING_TZ)
    # 北京时间 4:00-14:59 生成的算早报，其余算晚报
    edition = "早报" if 4 <= now.hour < 15 else "晚报"
    title = f"AI日报·{edition} {now:%Y-%m-%d}"
    site = os.environ.get("SITE_URL", "https://example.github.io/daily-digest")

    fg = FeedGenerator()
    fg.id(site)
    fg.title("我的AI日报")
    fg.link(href=site)
    fg.description("每日RSS源AI摘要汇总")
    fg.language("zh-CN")

    # 今天的条目放最前
    fe = fg.add_entry()
    fe.id(f"{site}/daily-{now:%Y-%m-%d}-{edition}")
    fe.title(title)
    fe.link(href=site)
    fe.content(digest_html, type="html")
    fe.published(now)

    # 追加历史条目（标题 + 正文 + 发布时间，阅读器里旧条目不再空白）
    for e in load_existing_entries()[:KEEP_ENTRIES]:
        he = fg.add_entry()
        he.id(e["id"])
        he.title(e["title"])
        if e["content"]:
            he.content(e["content"], type="html")
        if e["published"]:
            he.published(datetime.datetime(*e["published"][:6], tzinfo=datetime.timezone.utc))

    os.makedirs("docs", exist_ok=True)
    fg.rss_file(RSS_FILE)
    log.info("已写入 %s（%s）", RSS_FILE, edition)


def main():
    items = fetch_today_items()
    log.info("今日共抓到 %d 条原始条目", len(items))
    if not items:
        log.info("今天没有新条目，跳过")
        sys.exit(0)

    items = dedup(items)
    if not items:
        log.info("去重后无新内容，跳过")
        sys.exit(0)

    digest = summarize(items)
    write_rss(digest)
    log.info("✅ 日报生成完成")


if __name__ == "__main__":
    main()
