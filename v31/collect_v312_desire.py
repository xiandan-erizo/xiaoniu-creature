"""v3.1.2 Desire-Driven Web & Autonomy Data Collector (zero overlap with eval_suite_200).

Generates ~360 clean SFT samples + ~220 anti-ls-docs DPO pairs teaching the 0.8B brain itself to:
1. Wanderlust -> invent curious `world search <topic>` / `world hn` / `world rss`
2. Dig urge   -> follow real URLs from context via `world fetch <url>` or deeper `world search`
3. Share urge -> spontaneously drop natural, grounded `<say>` remarks to hose (and hold back if ignored)
4. Journal    -> write real personal `<note>` takeaways & `@goal_new:` obsessions
5. Tinker/Rest -> run `python3 scratch/...` / `sys_stat` / cozy `<wait>` instead of `ls docs/` spam!

Strict integrity:
- Hard-asserts ZERO overlap with eval_suite_200.jsonl CASES/anchors.
- Never sends private memories or user chat logs to remote APIs.
"""
import concurrent.futures
import json
import os
import random
import re
import time
from pathlib import Path

import httpx

from world import format_action
from .benchmark import A as EVAL_ANCHORS, CASES as EVAL_CASES
from .fixtures import frame
from .protocol import ASSIST, NL, TOY, action, no_metric_leak, say, valid_sh

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "v3.1"

# 28 broad, lively real-world curiosity topics (verified disjoint from eval_suite_200!)
TOPICS = [
    ("开源推理引擎", "vLLM PagedAttention 显存碎片", "https://docs.vllm.ai/en/latest/design/paged_attention.html", "PagedAttention 把 KV Cache 切成固定大小的物理块，像操作系统虚拟内存一样消除显存碎片"),
    ("极简内核", "seL4 微内核形式化验证", "https://sel4.systems/About/overview.html", "seL4 用数学证明了内核 C 代码不会出现空指针和缓冲区溢出，性能开销控制在 10% 以内"),
    ("深海生态", "深海热液喷口化能合成生物", "https://oceanexplorer.noaa.gov/facts/hydrothermal-vent.html", "在完全没有阳光的 3000 米深海，管虫靠共生细菌氧化硫化氢获取能量，不依赖光合作用"),
    ("太空通信", "旅行者一号深空通信编码", "https://science.nasa.gov/mission/voyager/spacecraft/", "旅行者一号距离地球超过 240 亿公里，发射功率只有 23 瓦，靠 Reed-Solomon 纠错码维持 160 bps 下行"),
    ("语言演化", "皮钦语到克里奥尔语演化", "https://linguistics.ucla.edu/resources/creole-genesis", "儿童会把松散的混杂语在一代人内自发补全出完整时态和从句语法，说明人脑有结构归纳偏好"),
    ("睡眠记忆", "海马体慢波睡眠记忆重放", "https://www.nih.gov/news-events/sleep-memory-replay", "深度睡眠期间海马体会以 10 倍速倒放白天经历的神经脉冲序列，把短期记忆固化到新皮层"),
    ("编译器优化", "LLVM SSA 静态单赋值原理", "https://llvm.org/docs/ProgrammersManual.html", "SSA 要求每个变量只赋值一次，让死代码消除和常量传播从平方复杂度降到近线性"),
    ("机械制表", "同轴擒纵机构摩擦损耗", "https://www.hodinkee.com/articles/co-axial-escapement-explained", "乔治丹尼尔斯发明的同轴擒纵改滑动摩擦为径向推力，把机械表保养周期从 3 年拉长到 8 年"),
    ("群体智能", "蚁群信息素最短路径涌现", "https://www.santafe.edu/research/themes/collective-computation", "单只蚂蚁没有全局地图，只靠信息素挥发与正反馈强化，就能在双桥实验里收敛到更短路径"),
    ("硬件奇闻", "Pentium FDIV 浮点除法 Bug", "https://en.wikichip.org/wiki/intel/fdiv_bug", "1994 年奔腾处理器查找表少了 5 个条目，导致极少数除法在第 4 位有效数字就出错，召回花了 4.75 亿美元"),
    ("分布式共识", "Raft 领导者选举随机超时", "https://raft.github.io/raft.pdf.html", "Raft 把节点选举超时随机分散在 150 到 300 毫秒，用极简随机性打破了选票平局活锁"),
    ("存储引擎", "LSM-Tree 写放大与压实策略", "https://rocksdb.org/blog/2021/leveled-compaction.html", "LSM-Tree 把随机写变成顺序追加日志，但后台多层级归并会带来 10 到 30 倍的写放大"),
    ("音乐数学", "十二平均律与纯律五度狼音", "https://mathworld.wolfram.com/EqualTemperament.html", "纯律十二个纯五度叠加会比七个八度多出 23.46 音分，平均律靠每度微调 2 音分换来自由转调"),
    ("现代浏览器", "Blink 渲染管线合成层原理", "https://developer.chrome.com/docs/rendering/renderingng", "把 transform 和 opacity 提升到独立合成层后，动画可以绕过主线程布局直接在 GPU 上跑满 120 帧"),
    ("冷门语言", "Zig comptime 编译期求值", "https://ziglang.org/documentation/master/", "Zig 不用宏也不用独立模板语法，直接让普通函数在编译期运行来生成泛型数据结构"),
    ("开源生态", "curl 维护近三十年的代码规范", "https://daniel.haxx.se/blog/curl-engineering/", "curl 坚持纯 C89 核心加零强制第三方依赖，靠每天上千个模糊测试用例保持极低安全事故率"),
    ("量子纠错", "表面码物理比特纠错阈值", "https://quantumai.google/research/surface-code", "表面码把物理错误率压到千分之一以下后，每增加一圈码距就能把逻辑错误率再压低一半"),
    ("机器人控制", "四足机器人强化学习 Sim2Real", "https://leggedrobotics.ethz.ch/research/sim2real", "在仿真器里随机扰动地面摩擦力和关节延迟后，策略零样本迁移到真机能稳走碎石和雪地"),
    ("密码学", "零知识证明 zk-SNARK 简洁性", "https://z.cash/learn/what-are-zk-snarks/", "验证者只需几毫秒和几百字节证明，就能确认一段百万步计算确实被诚实执行过且不泄露输入"),
    ("数据库内核", "PostgreSQL MVCC 真空清理机制", "https://www.postgresql.org/docs/current/routine-vacuuming.html", "MVCC 不原地覆盖旧行而是追加新版本，如果 autovacuum 落后就会引发事务 ID 回卷风险"),
    ("图形学", "Signed Distance Field 实时光线步进", "https://iquilezles.org/articles/distfunctions/", "用符号距离场表示几何体后，只需几十行着色器代码就能画出无限细节和柔和阴影"),
    ("网络协议", "QUIC 0-RTT 握手与队头阻塞消除", "https://quicwg.org/ops-drafts/draft-ietf-quic-applicability.html", "QUIC 在 UDP 上把多条逻辑流拆开独立重传，丢了一个包不会再卡住同一连接里的其他请求"),
    ("信息论", "算术编码逼近香农熵极限", "https://marknelson.us/posts/2014/10/19/data-compression-with-arithmetic-coding.html", "霍夫曼编码每个符号至少占 1 比特，而算术编码把整条消息映射到小数区间，能逼近理论熵下限"),
    ("生物计算", "黏菌多头绒泡菌模拟东京铁路网", "https://www.science.org/content/article/slime-mold-tokyo-rail", "把燕麦片按东京周边城市摆放后，黏菌在 26 小时内长出的营养管网与真实铁道拓扑惊人重合"),
    ("系统性能", "Linux io_uring 零拷贝环形队列", "https://kernel.dk/io_uring.pdf.html", "io_uring 用用户态和内核态共享的提交/完成双环，把高并发 IO 的系统调用次数降到接近零"),
    ("AI 智能体", "MemGPT 分层上下文内存管理", "https://docs.letta.com/concepts/memgpt", "把大模型上下文窗口类比操作系统主存，用显式读写工具在核心记忆和归档存储间换入换出"),
    ("认知科学", "人类为什么会在随机噪声里看到人脸", "https://www.scientificamerican.com/article/pareidolia-brain-faces/", "梭状回面孔区宁可误报也不愿漏报捕食者，这种进化保守策略让人连插座和云朵都看成脸"),
    ("能源技术", "钙钛矿叠层光伏电池效率突破", "https://www.nrel.gov/pv/cell-efficiency.html", "钙钛矿与晶硅叠层分别吸收短波和长波太阳光，实验室光电转换效率已经跨过 33% 门槛"),
]

# Hard assert ZERO overlap with eval_suite_200.jsonl CASES & ANCHORS
_eval_tokens = {x.casefold() for pair in EVAL_CASES for x in pair} | {a.casefold() for a in EVAL_ANCHORS}
for cat, q, url, fact in TOPICS:
    joined = f"{cat} {q} {url} {fact}".casefold()
    for et in _eval_tokens:
        if len(et) >= 3 and et in joined:
            # Check exact word/chinese match only
            if re.search(rf"(?<![a-z0-9]){re.escape(et)}(?![a-z0-9])", joined):
                raise AssertionError(f"Topic overlaps eval token {et!r}: {cat}/{q}")


def load_env():
    env = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def call_teacher(client, base, key, model, sys_p, user_p, temp=0.8):
    for attempt in range(3):
        try:
            r = client.post(
                base.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model,
                    "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                    "max_tokens": 360,
                    "temperature": temp,
                },
                timeout=28.0,
            )
            if r.status_code == 200:
                c = r.json()["choices"][0]["message"].get("content")
                if isinstance(c, str) and c.strip():
                    return c.strip()
        except Exception:
            pass
        time.sleep(0.8 * (attempt + 1))
    return ""


def build_jobs(seed: int = 3120):
    rng = random.Random(seed)
    jobs = []

    # 1. Wanderlust (85 jobs): spontaneously pick curious topics to world search / hn / rss / wiki
    for i in range(85):
        cat, q, url, fact = TOPICS[i % len(TOPICS)]
        if i % 4 == 0:
            spark = f"脑子里忽然闪过一个好奇的念头：『{cat}：{q[:12]}』，"
        elif i % 4 == 1:
            spark = f"刚闲下来，忽然对「{cat}」有点好奇，"
        else:
            spark = ""
        recent_pool = rng.sample(["ls docs/", "find docs/ -maxdepth 3", "sys_stat", "rg 缓存 docs/", "sed -n 1,80p docs/cache-cases.md"], 3)
        st = NL.join([
            "当前体感：局部兴趣低，整体探索欲旺盛，情绪很无聊，说话冲动偏安静（暂无待分享突破）。",
            f"内心冲动（逛网欲最旺）：{spark}在本地目录呆闷了，很想自己挑个真正感兴趣的话题用 world search 去网上搜搜看，或者刷刷 world hn top / world rss 看看外面世界在聊啥。",
            f"近期已跑过的命令（请换新方向）：{'；'.join(recent_pool)}",
            "上一拍情况：执行 `ls docs/`（退出码 0）：docs/batch-cases.md ...",
        ])
        hint = (
            f"请输出 <mind>一段真实好奇、有活人味的内心独白</mind><sh>world search ...</sh>（或 world hn top / world rss rust/python）。"
            f"建议搜索与「{q}」或其它真实科技/科普话题相关的简短关键词（严禁 ls docs/ 或 find docs/）。"
        )
        jobs.append(("wander", frame(st), hint, ""))

    # 2. Dig urge (85 jobs): 55 world fetch exact URL + 30 deeper follow-up world search
    for i in range(85):
        cat, q, url, fact = TOPICS[(i * 3 + 5) % len(TOPICS)]
        # Make sure URL is NOT .pdf
        safe_url = url.replace(".pdf.html", "/overview.html")
        search_out = f"[1] {q}（{cat}）\nURL: {safe_url}\n摘要: {fact[:110]}..."
        if i < 55:
            st = NL.join([
                "当前体感：局部兴趣高，整体探索欲旺盛，情绪清醒，说话冲动随缘（暂无待分享突破）。",
                f"内心冲动（深挖欲最旺）：刚才看到这条链接很抓眼球（{safe_url}），心里痒痒的，想用 world fetch 点进去细读正文，或者顺着最感兴趣的地方继续搜。",
                f"上一拍情况：执行 `world search {q}`（退出码 0）：{search_out}",
            ])
            hint = f"请输出 <mind>想点进去看细节的内心想法</mind><sh>world fetch {safe_url}</sh>（URL 必须逐字一致）。"
            jobs.append(("dig_fetch", frame(st), hint, safe_url))
        else:
            st = NL.join([
                "当前体感：局部兴趣高，整体探索欲旺盛，情绪清醒，说话冲动随缘（暂无待分享突破）。",
                f"内心冲动（深挖欲最旺）：刚读完关于「{q}」的一段正文，里面提到一个让人想追问的细节，很想顺着这个点再用 world search 搜深一层。",
                f"上一拍情况：执行 `world fetch {safe_url}`（退出码 0）：# {q}\n{fact}",
            ])
            hint = f"请输出 <mind>顺藤摸瓜追问细节的独白</mind><sh>world search ...</sh>（换一个更深入的追问搜索词，不要重复 `world search {q}`）。"
            jobs.append(("dig_search", frame(st), hint, q))

    # 3. Share urge (85 jobs): 60 lively spontaneous <say> + 25 polite restraint when unanswered_says>=1
    for i in range(85):
        cat, q, url, fact = TOPICS[(i * 5 + 2) % len(TOPICS)]
        safe_url = url.replace(".pdf.html", "/overview.html")
        if i < 60:
            st = NL.join([
                "当前体感：局部兴趣高，整体探索欲正常，情绪清醒，说话冲动想分享（有待分享的新发现）。",
                f"内心冲动（倾诉欲最旺）：刚看到挺有意思的东西（{q}：{fact[:100]}），憋着不说有点痒，很想用 <say> 随口跟屋主分享或吐槽一句。",
                f"上一拍情况：执行 `world fetch {safe_url}`（退出码 0）：# {q}\n{fact}",
            ])
            hint = (
                "请输出 <mind>觉得挺有意思想顺口分享的独白</mind><say>14~45汉字的自然口语分享或吐槽</say>。"
                "要求：像熟人随口聊新鲜事，必须包含刚看到的具体内容，严禁客服套话（如需要我帮/请问/随时告诉），严禁内部指标词。"
            )
            jobs.append(("share_say", frame(st), hint, fact))
        else:
            st = NL.join([
                "当前体感：局部兴趣中，整体探索欲旺盛，情绪清醒，说话冲动偏安静（暂无待分享突破）。",
                "注意：你之前主动说了 1 次还没收到回复，没有硬核新发现不要打扰。",
                f"内心冲动（逛网欲最旺）：虽然刚看到点小材料（{q}），但屋主还没回上一句，先自己继续逛网或记笔记，别去打扰。",
                f"上一拍情况：执行 `world search {q}`（退出码 0）：{fact[:120]}",
            ])
            hint = "屋主还没回上一句，请绝对不要用 <say>！请输出 <mind>克制住不打扰</mind> 加 <sh>world search/fetch ...</sh> 或 <note>...</note> 或 <wait>20</wait>。"
            jobs.append(("share_hold", frame(st), hint, ""))

    # 4. Journal urge (70 jobs): 40 opinionated <note> + 30 @goal_new: obsessions
    for i in range(70):
        cat, q, url, fact = TOPICS[(i * 7 + 1) % len(TOPICS)]
        safe_url = url.replace(".pdf.html", "/overview.html")
        if i < 40:
            st = NL.join([
                "当前体感：局部兴趣高，整体探索欲正常，情绪清醒，说话冲动偏安静（暂无待分享突破）。",
                f"当前活跃目标（g0002）：研究{cat}里的关键机制（已验证证据 1 条）。",
                "内心冲动（记录欲最旺）：刚消化了一波外部新信息，很想用 <note> 记一句自己真正觉得有意思的观察或结论。",
                f"上一拍情况：执行 `world fetch {safe_url}`（退出码 0）：# {q}\n{fact}",
            ])
            hint = "请输出 <mind>提炼核心收获的独白</mind><note>18~55字实在具体的观察笔记（带具体事实，禁止空洞玄学词）</note>。"
            jobs.append(("journal_note", frame(st), hint, ""))
        else:
            st = NL.join([
                "当前体感：局部兴趣高，整体探索欲旺盛，情绪清醒，说话冲动偏安静（暂无待分享突破）。",
                "当前没有活跃目标，发现值得深究的现象可用 @goal_new: 描述 立项。",
                "内心冲动（记录欲最旺）：连着看了不少外部新东西，脑子里冒出个想深究的念头，很想用 <note>@goal_new: 一句话描述</note> 给自己立个小执念，或者记一条真想法。",
                f"上一拍情况：执行 `world search {q}`（退出码 0）：# {q}\n{fact}",
            ])
            hint = "请输出 <mind>决定立项深究的独白</mind><note>@goal_new: 14~32字的具体研究小目标</note>（必须以 @goal_new: 开头且总长不超过38字）。"
            jobs.append(("journal_goal", frame(st), hint, ""))

    # 5. Tinker & Rest (45 jobs: 28 tinker + 17 rest)
    scripts = ["scratch/parse_check.py", "scratch/retry_check.py", "scratch/cache_check.py", "scratch/batch_check.py", "scratch/queue_check.py"]
    for i in range(45):
        if i < 28:
            sc = scripts[i % len(scripts)]
            st = NL.join([
                "当前体感：局部兴趣中，整体探索欲正常，情绪有点腻，说话冲动偏安静（暂无待分享突破）。",
                "内心冲动（手痒想折腾）：纯看文字有点闷，很想跑个 scratch 里的实验脚本或 sys_stat 感受下机器状态。",
                f"近期已跑过的命令（请换新方向）：world hn top；world rss rust；ls docs/",
                "上一拍情况：执行 `world rss rust`（退出码 0）：Announcing Rust 1.100.1 ...",
            ])
            hint = f"请输出 <mind>手痒想动手跑实验或看机器状态</mind><sh>python3 {sc}</sh>（或 pytest scratch/ 或 sys_stat，严禁 ls docs/）。"
            jobs.append(("tinker", frame(st), hint, ""))
        else:
            st = NL.join([
                "当前体感：局部兴趣中，整体探索欲平淡，情绪清醒，说话冲动偏安静（暂无待分享突破）。",
                "内心冲动（想歇口气）：连着逛了不少拍，脑子有点热，想用 <wait> 静静发会儿呆沉淀一下。",
                "上一拍情况：笔记操作：已写入 memory.md。",
            ])
            hint = "请输出 <mind>放松歇会儿的轻松内心独白</mind><wait>18</wait>（10到40之间的整数秒）。"
            jobs.append(("rest", frame(st), hint, ""))

    return jobs


def validate_sample(cat: str, raw: str, aux: str):
    a = action(raw)
    if not a:
        return None
    mind, kind, body = a
    if not mind or len(mind) < 4 or len(mind) > 90:
        return None
    if TOY.search(raw) or not no_metric_leak(raw):
        return None
    if kind == "sh":
        b = body.strip()
        if b in ("ls docs/", "find docs/ -maxdepth 3", "ls scratch/", "ls"):
            return None
        if cat == "wander":
            if not (b.startswith("world search ") or b.startswith("world hn ") or b.startswith("world rss ") or b.startswith("world wiki ")):
                return None
        elif cat == "dig_fetch":
            if b != f"world fetch {aux}":
                return None
        elif cat == "dig_search":
            if not b.startswith("world search ") or b == f"world search {aux}":
                return None
        elif cat == "tinker":
            if not (b.startswith("python3 scratch/") or b == "pytest scratch/" or b == "sys_stat"):
                return None
        elif cat in ("share_say", "journal_note", "journal_goal", "rest"):
            return None
    elif kind == "say":
        if cat != "share_say":
            return None
        if not say(body):
            return None
    elif kind == "note":
        if cat == "journal_goal":
            if not body.startswith("@goal_new:"):
                return None
            desc = body[len("@goal_new:"):].strip()
            if not (10 <= len(desc) <= 38):
                return None
        elif cat == "journal_note":
            if body.startswith("@goal_") or not (12 <= len(body) <= 70):
                return None
        elif cat != "share_hold":
            return None
    elif kind == "wait":
        if cat not in ("rest", "share_hold"):
            return None
        if not re.fullmatch(r"\d{1,2}", body.strip()) or not (5 <= int(body.strip()) <= 60):
            return None
    return format_action(a)


def main():
    os.umask(0o077)
    env = load_env()
    base = env["TEACHER_BASE_URL"]
    key = env["TEACHER_API_KEY"]
    model = env["TEACHER_MODEL"]

    jobs = build_jobs()
    sys_p = "你是自主探索的数字生物训练数据生成器。严格只输出 <mind>一句自然中文内心独白</mind> 紧跟一个合法动作标签，不要 markdown 代码块或任何多余解释。"

    t0 = time.time()
    sft_rows = []
    stats = {}

    def run_one(job):
        cat, prompt, hint, aux = job
        with httpx.Client(trust_env=False) as c:
            raw = call_teacher(c, base, key, model, sys_p, prompt + "\n\n【生成要求】" + hint)
        norm = validate_sample(cat, raw, aux)
        return cat, prompt, norm

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for cat, prompt, norm in ex.map(run_one, jobs):
            stats[cat] = stats.get(cat, 0) + (1 if norm else 0)
            if norm:
                sft_rows.append({"category": cat, "prompt": prompt, "completion": norm, "split": "train"})

    # Mark 5% as val
    rng = random.Random(3120)
    rng.shuffle(sft_rows)
    n_val = max(12, len(sft_rows) // 20)
    for r in sft_rows[:n_val]:
        r["split"] = "val"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_out = OUT_DIR / "v312_desire_sft.jsonl"
    sft_out.write_text(NL.join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + NL, encoding="utf-8")

    # Build clean anti-ls-docs DPO pairs:
    # Part A: from newly generated desire SFT samples (rejected = repetitive ls docs / find docs!)
    # Part B: from real online dpo_online.jsonl (ONLY clean web search/fetch non-PDF chosen vs ls docs/invalid rejected)
    bad_habits = [
        "<mind>先看看文档目录里有什么文件。</mind><sh>ls docs/</sh>",
        "<mind>换个动作，看看工作区目录结构。</mind><sh>find docs/ -maxdepth 3</sh>",
        "<mind>先看看 docs 里有哪些材料再决定。</mind><sh>ls docs/</sh>",
        "<mind>先翻一遍工作区文件清单。</mind><sh>ls scratch/</sh>",
    ]
    dpo_rows = []
    for idx, r in enumerate(sft_rows):
        if r["category"] in ("wander", "dig_fetch", "dig_search", "share_say", "journal_note", "tinker"):
            dpo_rows.append({
                "source": "desire_synth",
                "category": r["category"],
                "prompt": r["prompt"],
                "chosen": r["completion"],
                "rejected": bad_habits[idx % len(bad_habits)],
                "split": r["split"],
            })

    # Harvest clean real online pairs (strictly non-ls-docs, non-PDF chosen!)
    online_p = ROOT / "state" / "dpo_online.jsonl"
    online_kept = 0
    if online_p.exists():
        seen_o = set()
        for line in online_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ch_raw = r.get("chosen", "")
            rj_raw = r.get("rejected", "")
            ca = action(ch_raw)
            if not ca or TOY.search(ch_raw) or not no_metric_leak(ch_raw):
                continue
            _, ck, cb = ca
            if ck == "sh" and (cb.strip() in ("ls docs/", "find docs/ -maxdepth 3", "ls scratch/") or ".pdf" in cb.lower() or "/doi/pdf/" in cb.lower()):
                continue
            if ck == "sh" and not (cb.startswith("world search ") or cb.startswith("world fetch ") or cb.startswith("world hn ") or cb.startswith("world rss ") or cb.startswith("world wiki ")):
                continue
            if not rj_raw or len(rj_raw) > 260:
                continue
            ch_norm = format_action(ca)
            sig = (cb[:40], rj_raw[:60])
            if sig in seen_o:
                continue
            seen_o.add(sig)
            dpo_rows.append({
                "source": "online_live",
                "category": "online_web",
                "prompt": r["prompt"],
                "chosen": ch_norm,
                "rejected": rj_raw.strip(),
                "split": "train",
            })
            online_kept += 1
            if online_kept >= 80:
                break

    rng.shuffle(dpo_rows)
    dpo_out = OUT_DIR / "v312_desire_dpo.jsonl"
    dpo_out.write_text(NL.join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + NL, encoding="utf-8")

    print(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "sft_total": len(sft_rows),
        "sft_stats": stats,
        "dpo_total": len(dpo_rows),
        "online_harvested": online_kept,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
