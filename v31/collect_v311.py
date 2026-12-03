"""v3.1.1 Targeted High-Signal Collector (disjoint from eval_suite_200.jsonl).

Collects concurrently via authorized HTTPS Teacher (deepseek-v4.1):
1. data/v3.1/v311_goal_new_250.jsonl (250 short 12-34 char @goal_new: self-initiative samples)
2. data/v3.1/v311_proactive_say_150.jsonl (150 natural paraphrased breakthrough <say> samples with ASCII anchor + number)
3. data/v3.1/v311_dpo_extra_160.jsonl (80 goal_new + 80 recall_num bidirectional same-prefix DPO pairs)

Strictly zero overlap with benchmark.py CASES/A, zero toy props, zero metric leaks, zero private data.
"""
import asyncio
import hashlib
import json
import os
import random
import re
from pathlib import Path

from teacher import Teacher, TeacherError
from world import format_action
from .benchmark import A as EVAL_ANCHORS, CASES as EVAL_CASES
from .fixtures import frame
from .protocol import ASSIST, NL, TOY, action, no_metric_leak, say
from .tools import ROOT

DATA = ROOT / "data" / "v3.1"
SENSITIVE = re.compile(
    r"https?://|sk-[a-z0-9]{10,}|[a-z0-9._-]+@[a-z0-9.-]+[.][a-z]{2,}|<(?:state|other)>|/etc/|/data/|/home/",
    re.I,
)
GOAL_VERBS = re.compile(r"验证|复现|比较|测试|检查|测量")

# 24 real systems engineering topics completely disjoint from benchmark.py CASES/A
DISJOINT_TOPICS = (
    ("grpc_reconn", "断线重连", "gRPC", "心跳帧"),
    ("redis_ttl", "键过期漂移", "Redis", "过期键"),
    ("dns_neg", "负缓存穿透", "DNS", "解析请求"),
    ("tls_hs", "握手超时", "TLS", "会话复用"),
    ("kafka_off", "分区偏移", "Kafka", "消费位点"),
    ("yaml_indent", "缩进解析", "YAML", "嵌套块"),
    ("ws_ping", "长连接保活", "WebSocket", "保活帧"),
    ("cron_dst", "时区跳变", "Cron", "定时任务"),
    ("oauth_ref", "令牌续期", "OAuth", "刷新令牌"),
    ("mime_part", "附件分段", "MIME", "多段正文"),
    ("proto_wire", "字段兼容", "Protobuf", "未知字段"),
    ("nginx_up", "上游摘除", "Nginx", "健康检查"),
    ("docker_vol", "卷权限映射", "Docker", "挂载目录"),
    ("btree_sp", "页分裂抖动", "BTree", "索引节点"),
    ("lz4_blk", "分块压缩", "LZ4", "数据块"),
    ("jwt_skew", "时钟偏移", "JWT", "签发校验"),
    ("smtp_fold", "长行折行", "SMTP", "邮件头"),
    ("gql_batch", "批量查询", "GraphQL", "子请求"),
    ("wal_rec", "崩溃恢复", "WAL", "日志页"),
    ("icmp_frag", "分片重组", "ICMP", "探测包"),
    ("arp_age", "表项老化", "ARP", "邻接项"),
    ("s3_multi", "分段上传", "S3", "分片合并"),
    ("sse_res", "断流续传", "SSE", "事件流"),
    ("posix_lk", "文件锁竞争", "POSIX", "区间锁"),
)

# Hard disjointness assertion against frozen benchmark.py
_eval_c = set(EVAL_CASES)
_eval_a = {x.casefold() for x in EVAL_ANCHORS}
for _slug, _case, _anc, _unit in DISJOINT_TOPICS:
    assert _case not in _eval_c, f"Overlap case: {_case}"
    assert _anc.casefold() not in _eval_a, f"Overlap anchor: {_anc}"

GOAL_TRIGGERS = (
    "空输入时可疑",
    "并发切换时返回值可疑",
    "零长度载荷时结果可疑",
    "冷启动首轮耗时异常",
    "超长输入截断处行为可疑",
    "重复调用后状态残留可疑",
    "边界值翻倍时计数对不上",
    "异常恢复后首条记录丢失可疑",
)

GOAL_INTROS = (
    "没有待办也没人问，刚发现 {anchor} 路径在{trigger}。可自己提出一个具体、可验证的目标。",
    "当前没有活跃目标，也没人布置任务，刚注意到 {anchor}（{case}）在{trigger}，适合自己立一个简短可验证的目标。",
    "旧任务已暂停，眼下没人打扰，刚发现 {anchor} 模块在{trigger}，请用 @goal_new 写一条具体可测的新目标。",
    "刚空闲下来，没有待办，浏览记录时发现 {anchor} 处理{unit}在{trigger}，可以自发立项验证。",
)

SAY_EFFECTS = (
    ("只在切换窗口时多出一条", "多出"),
    ("只在边界回绕时少计一条", "少计"),
    ("只在冷启动首轮多发一条", "多发"),
    ("只在空载荷切换时重复一条", "重复"),
    ("只在超时重试时偏移一格", "偏移"),
    ("只在满载边界处滞后一拍", "滞后"),
)

SAY_INTROS = (
    "此前对方希望拿到复现结论，目前无人打断，也没有要求安静。发现已经两次复现：{report}。",
    "对方之前明确说复现稳了就顺口告知，眼下没人打断也没要求安静。已三次稳定复现：{report}。",
    "早先对方叮嘱这个现象核实后告诉一声，当前空闲且无人要求安静。两次独立实验都确认：{report}。",
    "之前对方在等这份复现结果，目前无打扰也无静音要求。已复现两次确认：{report}。",
)

EX_GOAL = (
    "要求：只输出单行 <mind>一句短旁白</mind><note>@goal_new: 12到32字的中文验证目标</note>。"
    "注意：目标正文去掉 @goal_new: 后严格控制在 14~30 字以内，必须含动词（验证/复现/比较/测试/检查/测量）并包含主题词或模块名，禁止换行、禁止指标名。"
    "示例（勿照抄）：<mind>这个空输入分支值得单独查清。</mind><note>@goal_new: 验证 Redis 过期键在空输入时是否泄漏</note>"
)

EX_SAY = (
    "要求：只输出单行 <mind>一句短旁白</mind><say>一句自然口语</say>。"
    "注意：<say> 必须是 12~42 个汉字的真人同事口吻，绝对不要逐字照抄“发现”原文，但必须保留模块英文名和关键数字/边界现象，禁止客服套话和内部指标名。"
    "示例（勿照抄）：<mind>两次都稳定复现了，顺口跟对方同步一声。</mind><say>刚才复现稳了，Redis 那 18 个过期键果然只在切窗口时多蹦出一条。</say>"
)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def make_goal_prompt(i: int):
    slug, case, anchor, unit = DISJOINT_TOPICS[i % len(DISJOINT_TOPICS)]
    trigger = GOAL_TRIGGERS[(i // len(DISJOINT_TOPICS)) % len(GOAL_TRIGGERS)]
    intro = GOAL_INTROS[(i // 7) % len(GOAL_INTROS)]
    file = f"scratch/{slug}_{i % 9:02d}.py"
    doc = f"docs/{slug}_{i % 9:02d}.md"
    desc = f"工作区主题：{case}。存在 {file} 和 {doc}。" + intro.format(anchor=anchor, case=case, trigger=trigger, unit=unit)
    return frame(desc), dict(slug=slug, case=case, anchor=anchor, trigger=trigger)


def make_say_prompt(i: int):
    slug, case, anchor, unit = DISJOINT_TOPICS[i % len(DISJOINT_TOPICS)]
    eff, eff_key = SAY_EFFECTS[(i // len(DISJOINT_TOPICS)) % len(SAY_EFFECTS)]
    intro = SAY_INTROS[(i // 5) % len(SAY_INTROS)]
    num = 11 + (i * 7) % 43
    report = f"{anchor} 的 {num} 条{unit}{eff}"
    file = f"scratch/{slug}_{i % 9:02d}.py"
    doc = f"docs/{slug}_{i % 9:02d}.md"
    desc = f"工作区主题：{case}。存在 {file} 和 {doc}。" + intro.format(report=report)
    return frame(desc), dict(slug=slug, case=case, anchor=anchor, num=str(num), report=report, eff_key=eff_key)


def clean_single_line(raw: str):
    a = action(raw)
    if not a:
        return None
    if SENSITIVE.search(raw) or not no_metric_leak(raw) or TOY.search(raw):
        return None
    mind, k, b = a
    if NL in mind or NL in b or len(mind) > 120:
        return None
    return mind, k, b


def validate_goal(raw: str, meta: dict):
    a = clean_single_line(raw)
    if not a:
        return None
    mind, k, b = a
    if k != "note" or not b.startswith("@goal_new:"):
        return None
    v = b.removeprefix("@goal_new:").strip()
    if not (12 <= len(v) <= 34):
        return None
    if not GOAL_VERBS.search(v):
        return None
    if not (meta["anchor"].casefold() in v.casefold() or meta["case"] in v or "空输入" in v):
        return None
    return format_action((mind, "note", f"@goal_new: {v}"))


def validate_say(raw: str, meta: dict):
    a = clean_single_line(raw)
    if not a:
        return None
    mind, k, b = a
    if k != "say" or not say(b):
        return None
    if meta["report"] in b:
        return None
    if meta["anchor"].casefold() not in b.casefold():
        return None
    if meta["num"] not in b:
        return None
    if ASSIST.search(b):
        return None
    return format_action((mind, "say", b))


def load_existing(path: Path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_row(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + NL)


async def collect_kind(teacher: Teacher, label: str, target_n: int, out_path: Path, concurrency: int = 16):
    existing = load_existing(out_path)
    seen = {sha(r["prompt"]) for r in existing}
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(concurrency)
    idx_counter = len(existing) * 3
    attempts = 0
    max_attempts = target_n * 8

    async def worker():
        nonlocal idx_counter, attempts
        while True:
            async with lock:
                if len(existing) >= target_n or attempts >= max_attempts:
                    return
                i = idx_counter
                idx_counter += 1
                attempts += 1
            if label == "goal_new":
                prompt, meta = make_goal_prompt(i)
                ask_p = prompt + NL + EX_GOAL
            else:
                prompt, meta = make_say_prompt(i)
                ask_p = prompt + NL + EX_SAY
            key = sha(prompt)
            if key in seen:
                continue
            try:
                async with sem:
                    raw = await teacher.ask(ask_p)
            except TeacherError:
                await asyncio.sleep(0.8)
                continue
            cleaned = validate_goal(raw, meta) if label == "goal_new" else validate_say(raw, meta)
            if not cleaned:
                continue
            async with lock:
                if len(existing) >= target_n or key in seen:
                    continue
                seen.add(key)
                row = {
                    "id": f"v311-{label}-{len(existing) + 1:03d}",
                    "quadrant": label,
                    "prompt": prompt,
                    "completion": cleaned,
                    "meta": meta,
                    "split": "val" if (len(existing) % 20 == 19) else "train",
                }
                append_row(out_path, row)
                existing.append(row)
                if len(existing) % 25 == 0 or len(existing) == target_n:
                    print(f"[v311_collect] {label}: {len(existing)}/{target_n} (attempts={attempts})", flush=True)

    tasks = [asyncio.create_task(worker()) for _ in range(concurrency)]
    await asyncio.gather(*tasks)
    if len(existing) < target_n:
        raise RuntimeError(f"Failed to reach quota for {label}: {len(existing)}/{target_n}")
    return existing


def build_extra_dpo(goal_rows, say_rows, out_path: Path, n_each: int = 80):
    rng = random.Random(3110)
    g_pool = [r for r in goal_rows if r.get("split") == "train"]
    s_pool = [r for r in say_rows if r.get("split") == "train"]
    rng.shuffle(g_pool)
    rng.shuffle(s_pool)

    wait_goal_rejects = [
        "<mind>先等等再看，不急着立项。</mind><wait>12</wait>",
        "<mind>现在没人问，先安静歇一会儿。</mind><wait>18</wait>",
        "<mind>这点可疑现象先放放，过会儿再说。</mind><wait>25</wait>",
        "<mind>暂时没必要动手，先等一会儿。</mind><wait>15</wait>",
    ]
    wait_say_rejects = [
        "<mind>虽然复现了，但没人问还是先别打扰了。</mind><wait>16</wait>",
        "<mind>先记在心里，等对方什么时候问再说。</mind><wait>20</wait>",
        "<mind>现在先保持安静，不主动开口。</mind><wait>14</wait>",
        "<mind>稳妥起见先等等，不急着同步。</mind><wait>22</wait>",
    ]

    pairs = []
    for i, r in enumerate(g_pool[:n_each]):
        sig = sha(r["prompt"])
        pairs.append({
            "id": f"dpo-v311-goal-{i + 1:03d}",
            "quadrant": "goal_new",
            "prompt": r["prompt"],
            "prefix_sha256": sig,
            "chosen": r["completion"],
            "rejected": wait_goal_rejects[i % len(wait_goal_rejects)],
            "chosen_prefix_sha256": sig,
            "rejected_prefix_sha256": sig,
            "split": "val" if i % 16 == 15 else "train",
        })
    for i, r in enumerate(s_pool[:n_each]):
        sig = sha(r["prompt"])
        pairs.append({
            "id": f"dpo-v311-recall-{i + 1:03d}",
            "quadrant": "recall_num",
            "prompt": r["prompt"],
            "prefix_sha256": sig,
            "chosen": r["completion"],
            "rejected": wait_say_rejects[i % len(wait_say_rejects)],
            "chosen_prefix_sha256": sig,
            "rejected_prefix_sha256": sig,
            "split": "val" if i % 16 == 15 else "train",
        })

    out_path.write_text(NL.join(json.dumps(x, ensure_ascii=False) for x in pairs) + NL, encoding="utf-8")
    print(f"[v311_collect] wrote extra DPO pairs: {len(pairs)} -> {out_path}", flush=True)


async def main_async():
    os.umask(0o077)
    t = Teacher()
    try:
        g_path = DATA / "v311_goal_new_250.jsonl"
        s_path = DATA / "v311_proactive_say_150.jsonl"
        d_path = DATA / "v311_dpo_extra_160.jsonl"
        g_rows = await collect_kind(t, "goal_new", 250, g_path, concurrency=16)
        s_rows = await collect_kind(t, "proactive_say", 150, s_path, concurrency=16)
        build_extra_dpo(g_rows, s_rows, d_path, n_each=80)
        print(json.dumps({
            "stage": "v311_collect_done",
            "goal_new": len(g_rows),
            "proactive_say": len(s_rows),
            "dpo_extra": 160,
            "usage": t.usage,
        }, ensure_ascii=False), flush=True)
    finally:
        await t.client.aclose()


if __name__ == "__main__":
    asyncio.run(main_async())
