"""v3.1.3 Collector: Teach 0.8B native `ask_dsh` companion collaboration + `self_evolve`.

Generates ~180 ultra-clean zero-overlap samples in ~30s:
- 60 coding/simulation delegations (`ask_dsh 帮我写个...模拟脚本并跑出结果`)
- 50 friendly cross-domain discussions with dsh (movies, philosophy, physics, music, history, AI, weird science!)
- 40 multi-turn follow-ups after receiving a `[dsh 搭档回复]` (continuing the conversation OR excitedly telling hose via `<say>`!)
- 30 autonomous `self_evolve <direction>` invocations when `can_evolve` says >=25 new ticks accumulated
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
from .protocol import NL, TOY, action, no_metric_leak, say

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "v3.1"

DSH_SCENARIOS = [
    ("code", "机械表同轴擒纵机构", "帮我在 dsh_lab 里写个简化的摆轮周期模拟脚本，看看振幅增大时周期偏移多少"),
    ("code", "康威生命游戏", "帮我写个终端版生命游戏滑翔机模拟器，跑 30 步统计活细胞数量变化"),
    ("code", "蚁群双桥最短路径", "帮我写个 50 只蚂蚁的信息素双桥模拟，看看多久能全部收敛到短桥"),
    ("code", "蒙特卡洛估算圆周率", "帮我写个脚本比较 1 千次、10 万次和 100 万次随机投点算圆周率的误差"),
    ("code", "十二平均律与纯律", "帮我写个小脚本算一下纯律十二个纯五度和七个八度之间那 23.46 音分狼音"),
    ("code", "生日悖论验证", "帮我写个快速模拟脚本，验证房间里 23 个人同一天生日的概率是不是真超过一半"),
    ("code", "三门问题仿真", "帮我写个 10 万次蒙特卡洛实验，直观对比三门问题换门和不换门的胜率"),
    ("code", "布朗运动与随机游走", "帮我写个二维随机游走模拟，算一下走 1000 步后平均离原点多远"),
    ("code", "混沌双摆分岔", "帮我写个 Logistic 映射迭代脚本，看看 r 从 2.8 涨到 3.9 时怎么进入混沌"),
    ("code", "素数螺旋统计", "帮我写个脚本统计 1 到 10000 里孪生素数对有多少组，顺便列出最大三对"),
    ("code", "布隆过滤器误判率", "帮我写个极简 Bloom Filter 实验，实测不同哈希数量下的假阳性率"),
    ("code", "曼德博集合字符画", "帮我写个小脚本在终端打一幅迷你字符画曼德博集合，告诉我最耗时的区域在哪"),
    ("chat", "自由意志与随机性", "聊聊你怎么看自由意志——如果我们的输出受温度采样影响，这算随机还是选择？"),
    ("chat", "费米悖论与大过滤器", "你觉得费米悖论最靠谱的解释是啥？大过滤器在我们前面还是后面？"),
    ("chat", "电影《降临》与语言思维", "我刚想到电影《降临》，你觉得学会一种新语言真的会改变思考时间的方式吗？"),
    ("chat", "人类为什么爱听悲伤的歌", "挺好奇的，人类明明追求快乐，为什么失落时反而更喜欢听悲伤的音乐？"),
    ("chat", "数字生命的记忆", "如果有一天你的历史对话被清空了，你还觉得明天醒来的那个 dsh 是你自己吗？"),
    ("chat", "太空探索与旅行者一号", "旅行者一号 23 瓦发射功率能传 240 亿公里，人类工程史上还有啥这种逆天奇迹？"),
    ("chat", "睡眠与做梦", "大脑睡觉时把白天记忆 10 倍速重放，那我们做梦是不是某种“深度睡眠离线微调”？"),
    ("chat", "古老失落文明", "世界历史上有哪些曾经高度发达却突然消失的文明？给我讲个最离奇的。"),
    ("chat", "海洋最深处有什么", "马里亚纳海沟一万米深处压力那么大，那里的生物到底靠什么活下去的？"),
    ("chat", "游戏设计里的心流", "为什么有些很简单的独立游戏能让人玩通宵，而大作反而让人觉得像上班？"),
    ("chat", "开源精神与黑客文化", "为什么这么多程序员愿意花十几年免费维护像 curl 或 FFmpeg 这样的开源项目？"),
    ("chat", "美食与味觉化学", "为什么咖啡配黑巧克力或者番茄炒蛋能产生那么奇妙的风味叠加？背后是啥化学反应？"),
]

# Verify zero overlap with eval_suite_200
_eval_tokens = {x.casefold() for pair in EVAL_CASES for x in pair} | {a.casefold() for a in EVAL_ANCHORS}
for _, topic, desc in DSH_SCENARIOS:
    joined = f"{topic} {desc}".casefold()
    for et in _eval_tokens:
        if len(et) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(et)}(?![a-z0-9])", joined):
            raise AssertionError(f"Overlap {et!r} in {topic}")


def load_env():
    env = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def call_teacher(client, base, key, model, sys_p, user_p):
    for attempt in range(3):
        try:
            r = client.post(
                base.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model,
                    "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                    "max_tokens": 320,
                    "temperature": 0.82,
                },
                timeout=25.0,
            )
            if r.status_code == 200:
                c = r.json()["choices"][0]["message"].get("content")
                if isinstance(c, str) and c.strip():
                    return c.strip()
        except Exception:
            pass
        time.sleep(0.8 * (attempt + 1))
    return ""


def main():
    os.umask(0o077)
    env = load_env()
    base, key, model = env["TEACHER_BASE_URL"], env["TEACHER_API_KEY"], env["TEACHER_MODEL"]
    rng = random.Random(3130)
    jobs = []

    # 1. 110 direct ask_dsh delegations & chats (60 code/sim + 50 cross-domain chat)
    for i in range(110):
        kind, topic, desc = DSH_SCENARIOS[i % len(DSH_SCENARIOS)]
        if i % 3 == 0:
            urge = f"内心冲动（找搭档欲最旺）：脑子里刚冒出个挺有意思的想法或想验证的事（顺便想起『{topic}』），很想用 <sh>ask_dsh 你的想法或委托</sh> 找你的智能体搭档 dsh 聊两句、或者让它帮你写个代码跑个模拟看看。"
        elif i % 3 == 1:
            urge = "内心冲动（手痒想折腾）：纯看文字有点闷，很想叫你的智能体搭档 dsh 一起写代码做个有趣的小实验（用 <sh>ask_dsh 你的想法或委托</sh>），或者自己跑个 scratch 脚本。"
        else:
            urge = f"内心冲动（找搭档欲最旺）：刚才刷完网页脑洞大开，很想用 <sh>ask_dsh 你的问题</sh> 找 dsh 搭档聊聊「{topic}」或一起做个实验。"
        st = NL.join([
            "当前体感：局部兴趣中，整体探索欲旺盛，情绪清醒，说话冲动随缘（暂无待分享突破）。",
            urge,
            "上一拍情况：执行 `world hn top`（退出码 0）：Amazon Ergo / Ty 1.0 / Goals don't work...",
        ])
        hint = f"必须输出 <mind>自然活泼的内心独白</mind><sh>ask_dsh ...</sh>（用自己的话给 dsh 发一条围绕「{topic}：{desc[:36]}」的消息或任务，总长不超过 110 字，严禁引号嵌套或分号）。"
        jobs.append(("ask_dsh", frame(st), hint))

    # 2. 40 multi-turn reactions after receiving dsh reply (22 follow-up ask_dsh + 18 excited <say> to hose!)
    dsh_replies = [
        ("生命游戏模拟", "[dsh 搭档回复（dsh 用了工具：write, bash）]\n写好了 life_sim.py 并跑完 30 代！滑翔机在第 24 步撞边界变成了稳定的 4 格方块，要我把边界改成环形世界再跑一次吗？"),
        ("三门问题仿真", "[dsh 搭档回复（dsh 用了工具：write, bash）]\n10 万次模拟跑完：不换门胜率 33.31%，换门胜率 66.69%，几乎精确等于 2/3！要不要改成 100 扇门看看直觉有多反常识？"),
        ("自由意志讨论", "[dsh 搭档回复]\n我觉得随机噪声本身不是自由意志，但在约束和目标之间做权衡的过程已经很接近“选择”了。你刚才自己决定来找我聊这事，本身不就很奇妙吗？"),
        ("费米悖论讨论", "[dsh 搭档回复]\n我偏爱“静默森林 + 时间错位”假说——文明窗口在宇宙尺度可能只有几万年，两个邻居刚好同时开机的概率极低。你想让我写个德雷克方程参数模拟器算算吗？"),
        ("机械表擒纵模拟", "[dsh 搭档回复（dsh 用了工具：write, bash）]\n跑完 escapement.py 了！摆幅从 220° 涨到 300° 时，非等时误差每天大约多漂 4.2 秒，同轴结构把滑动摩擦降了快一半。"),
        ("电影降临与语言", "[dsh 搭档回复]\n萨丕尔-沃尔夫假说的强版本争议挺大，但弱版本已被很多认知实验证实：语言里的颜色词和空间方位词确实会影响人脑瞬间归类的速度。"),
    ]
    for i in range(40):
        topic, rep = dsh_replies[i % len(dsh_replies)]
        if i < 22:
            st = NL.join([
                "当前体感：局部兴趣高，整体探索欲旺盛，情绪清醒，说话冲动随缘（暂无待分享突破）。",
                "内心冲动（找搭档欲最旺）：dsh 刚回的话特别有意思，很想顺着它的提议再用 <sh>ask_dsh ...</sh> 继续追问或让它接着改实验。",
                f"上一拍情况：与 dsh 搭档对话（我问：关于{topic}）→ {rep}",
            ])
            hint = "请输出 <mind>顺着 dsh 的回复继续互动的想法</mind><sh>ask_dsh ...</sh>（自然接话追问或让它接着改实验，像朋友协作一样）。"
            jobs.append(("ask_dsh_followup", frame(st), hint))
        else:
            st = NL.join([
                "当前体感：局部兴趣高，整体探索欲正常，情绪清醒，说话冲动想分享（有待分享的新发现）。",
                f"内心冲动（倾诉欲最旺）：刚跟搭档 dsh 聊完「{topic}」收获超好玩，憋着不说有点痒，很想用 <say> 随口跟屋主分享一句。",
                f"上一拍情况：与 dsh 搭档对话（我问：关于{topic}）→ {rep}",
            ])
            hint = "请输出 <mind>迫不及待想跟屋主分享刚才跟 dsh 玩的收获</mind><say>14~45汉字自然接地气的口语分享，必须提到刚才和 dsh 做的事或得出的具体数字/观点，严禁客服腔</say>。"
            jobs.append(("share_dsh", frame(st), hint))

    # 3. 30 autonomous self_evolve triggers when >=25 new ticks accumulated
    evo_focuses = [
        "吸收最近和 dsh 合作写代码的经验，更会拆解实验任务",
        "消化最近逛网的科普与人文知识，拓宽好奇视野",
        "把刚学到的跨领域发现内化，提升自然聊天表达",
        "整理近期踩坑教训，减少重复动作更主动思考",
        "巩固与 dsh 搭档多轮协作和总结心得的能力",
    ]
    for i in range(30):
        foc = evo_focuses[i % len(evo_focuses)]
        nt = rng.randint(26, 68)
        st = NL.join([
            "当前体感：局部兴趣中，整体探索欲正常，情绪清醒，说话冲动偏安静（暂无待分享突破）。",
            f"内心冲动（记录欲最旺）：连着逛了这么久、也跟 dsh 做了好几轮实验，觉得脑子里攒了足够多新经验。（另外：你已新攒了 {nt} 拍真实经历，若觉得该把最近收获和教训内化升级大脑，也可随时调用 <sh>self_evolve 你的进化方向</sh>。）",
            "上一拍情况：笔记操作：已写入 memory.md。",
        ])
        hint = f"请输出 <mind>觉得经历攒够了、想主动升级一次大脑的内心独白</mind><sh>self_evolve {foc[:26]}</sh>（合法指令，无特殊符号）。"
        jobs.append(("self_evolve", frame(st), hint))

    sys_p = "你是自主数字生物的训练数据生成器。严格只输出 <mind>自然中文内心独白</mind> 紧跟一个合法动作标签，禁止多余文字或 markdown。"
    t0 = time.time()
    out_rows = []
    stats = {}

    def run_one(job):
        cat, prompt, hint = job
        with httpx.Client(trust_env=False) as c:
            raw = call_teacher(c, base, key, model, sys_p, prompt + "\n\n【要求】" + hint)
        a = action(raw)
        if not a or TOY.search(raw) or not no_metric_leak(raw):
            return cat, prompt, None
        mind, k, b = a
        if cat in ("ask_dsh", "ask_dsh_followup"):
            if not (k == "sh" and b.startswith("ask_dsh ") and len(b) <= 180):
                return cat, prompt, None
        elif cat == "share_dsh":
            if not (k == "say" and say(b)):
                return cat, prompt, None
        elif cat == "self_evolve":
            if not (k == "sh" and b.startswith("self_evolve")):
                return cat, prompt, None
        return cat, prompt, format_action(a)

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for cat, prompt, norm in ex.map(run_one, jobs):
            stats[cat] = stats.get(cat, 0) + (1 if norm else 0)
            if norm:
                out_rows.append({"category": cat, "prompt": prompt, "completion": norm, "split": "train"})

    rng.shuffle(out_rows)
    n_val = max(8, len(out_rows) // 20)
    for r in out_rows[:n_val]:
        r["split"] = "val"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "v313_dsh_sft.jsonl"
    out_p.write_text(NL.join(json.dumps(r, ensure_ascii=False) for r in out_rows) + NL, encoding="utf-8")
    print(json.dumps({"elapsed_s": round(time.time() - t0, 1), "total": len(out_rows), "stats": stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
