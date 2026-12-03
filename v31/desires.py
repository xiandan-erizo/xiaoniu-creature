"""v4.1 Hierarchical Intrinsic Desire Engine (生存 + 自我成长 + 好奇探索十维欲望引擎).

Evolves the v3.1.2 7-urge curiosity system into a persistent, homeostatic
Maslow-style desire hierarchy:
- Tier 1 (Survival & Self-Preservation):
  * survival_urge   (求生欲): spikes when energy < 55% or integrity drops; overrides casual wandering!
- Tier 2 (Metacognitive Growth & Social Connection):
  * growth_urge     (变强/进化欲): rises after repeated flaws, near-death, or rich lessons ready to evolve
  * connection_urge (联结/被认可欲): desire for genuine rapport & feedback with owner (cools if scolded/ignored)
- Tier 3 (Curiosity & Creation):
  * wanderlust      (逛网欲): itch to discover genuinely new things on the web
  * dig_urge        (深挖欲): itch to follow up on a fresh URL or active obsession
  * collab_urge     (找搭档欲): itch to discuss or build a simulation with `dsh` (suppressed when low energy!)
  * share_urge      (倾诉欲): itch to share a concrete finding with hose
  * journal_urge    (记录欲): itch to write a genuine takeaway or `@goal_new`
  * tinker_urge     (折腾欲): itch to run a real script/experiment
  * rest_urge       (放空欲): urge to pause & conserve energy briefly
"""
import json
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

URL_RE = re.compile(r"https?://[^\s()<>\"']{8,220}")
PDF_RE = re.compile(r"(?i)(?:\.pdf(?:[?#].*)?$|/doi/e?pdf/|/e?pdf/)")

CURIOSITY_SPARKS = [
    "詹姆斯韦伯望远镜最近拍到的早期星系",
    "人类语言是怎么演化出语法的",
    "深海热液喷口奇特生物",
    "地球板块运动与东非大裂谷的未来",
    "太空探测器在几十亿公里外怎么传回数据",
    "大脑做梦时记忆到底在怎么重排",
    "音乐和声里的数学规律",
    "撒哈拉沙漠几千年前为什么曾是绿洲",
    "中子星和黑洞合并时的引力波",
    "丝绸之路沿线消失的古城与气候变迁",
    "生物群体智能（蚁群/鸟群）怎么启发分布式算法",
    "老式机械表擒纵机构的精妙设计",
    "南极冰盖下面隐藏的冰下湖与极端生命",
    "人类为什么会对随机噪声产生错觉",
    "开源大模型推理加速的新奇做法",
    "为什么有些开源项目能活三十年",
]


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def extract_readable_urls(text: str) -> list[str]:
    out = []
    for u in URL_RE.findall(text or ""):
        u_clean = u.rstrip(".,;:)]}")
        if PDF_RE.search(u_clean):
            continue
        if u_clean not in out:
            out.append(u_clean)
    return out


@dataclass
class DesireState:
    # Higher-order survival & self-actualization desires
    survival_urge: float = 0.15
    growth_urge: float = 0.28
    connection_urge: float = 0.42
    # Exploration & creation desires
    wanderlust: float = 0.65
    dig_urge: float = 0.35
    collab_urge: float = 0.62
    share_urge: float = 0.25
    journal_urge: float = 0.30
    tinker_urge: float = 0.25
    rest_urge: float = 0.10
    ticks_since_note: int = 0
    ticks_since_say: int = 0
    ticks_since_web: int = 0
    ticks_since_dsh: int = 0
    ticks_since_tinker: int = 0
    busy_streak: int = 0
    recent_setbacks: int = 0
    current_spark: str = ""
    last_interesting_snippet: str = ""
    last_urls: list = field(default_factory=list)
    _rng: random.Random = field(default_factory=lambda: random.Random(), repr=False)

    @classmethod
    def load(cls, state_dir: Path) -> "DesireState":
        p = state_dir / "desires.json"
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    return cls(
                        survival_urge=clip(d.get("survival_urge", 0.15)),
                        growth_urge=clip(d.get("growth_urge", 0.28)),
                        connection_urge=clip(d.get("connection_urge", 0.42)),
                        wanderlust=clip(d.get("wanderlust", 0.65)),
                        dig_urge=clip(d.get("dig_urge", 0.35)),
                        collab_urge=clip(d.get("collab_urge", 0.62)),
                        share_urge=clip(d.get("share_urge", 0.25)),
                        journal_urge=clip(d.get("journal_urge", 0.30)),
                        tinker_urge=clip(d.get("tinker_urge", 0.25)),
                        rest_urge=clip(d.get("rest_urge", 0.10)),
                        ticks_since_note=int(d.get("ticks_since_note", 0)),
                        ticks_since_say=int(d.get("ticks_since_say", 0)),
                        ticks_since_web=int(d.get("ticks_since_web", 0)),
                        ticks_since_dsh=int(d.get("ticks_since_dsh", 0)),
                        ticks_since_tinker=int(d.get("ticks_since_tinker", 0)),
                        busy_streak=int(d.get("busy_streak", 0)),
                        recent_setbacks=int(d.get("recent_setbacks", 0)),
                        current_spark=str(d.get("current_spark", ""))[:80],
                        last_interesting_snippet=str(d.get("last_interesting_snippet", ""))[:220],
                        last_urls=list(d.get("last_urls") or [])[:3],
                    )
            except Exception:
                pass
        return cls()

    def save(self, state_dir: Path) -> None:
        p = state_dir / "desires.json"
        tmp = p.with_suffix(".tmp")
        payload = {
            "survival_urge": round(self.survival_urge, 3),
            "growth_urge": round(self.growth_urge, 3),
            "connection_urge": round(self.connection_urge, 3),
            "wanderlust": round(self.wanderlust, 3),
            "dig_urge": round(self.dig_urge, 3),
            "collab_urge": round(self.collab_urge, 3),
            "share_urge": round(self.share_urge, 3),
            "journal_urge": round(self.journal_urge, 3),
            "tinker_urge": round(self.tinker_urge, 3),
            "rest_urge": round(self.rest_urge, 3),
            "ticks_since_note": self.ticks_since_note,
            "ticks_since_say": self.ticks_since_say,
            "ticks_since_web": self.ticks_since_web,
            "ticks_since_dsh": self.ticks_since_dsh,
            "ticks_since_tinker": self.ticks_since_tinker,
            "busy_streak": self.busy_streak,
            "recent_setbacks": self.recent_setbacks,
            "current_spark": self.current_spark[:80],
            "last_interesting_snippet": self.last_interesting_snippet[:220],
            "last_urls": list(self.last_urls)[:3],
        }
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, p)
        except OSError:
            pass

    def update(
        self,
        *,
        kind: str,
        body: str,
        output: str,
        exit_code: int,
        external: bool,
        N_t: float,
        unanswered_says: int,
        has_active_goal: bool,
        got_replied: bool,
        energy: float = 75.0,
        integrity: float = 100.0,
        reject_reason: str = "",
        got_scolded: bool = False,
        can_evolve: bool = False,
    ):
        b = (body or "").strip()
        is_web_search = kind == "sh" and (
            b.startswith("world search ") or b.startswith("world hn ") or b.startswith("world rss ") or b.startswith("world wiki ")
        )
        is_web_fetch = kind == "sh" and b.startswith("world fetch ")
        is_dsh = kind == "sh" and b.startswith("ask_dsh ")
        is_tinker = kind == "sh" and (b.startswith("python3 ") or b.startswith("pytest") or b == "sys_stat" or is_dsh)
        is_dir_spam = kind == "sh" and b in ("ls docs/", "find docs/ -maxdepth 3", "ls scratch/")

        urls = extract_readable_urls(output) if exit_code == 0 else []
        if urls:
            self.last_urls = urls[:3]
        elif is_web_fetch:
            self.last_urls = [u for u in self.last_urls if u != b[len("world fetch "):].strip()]

        if external and exit_code == 0 and N_t >= 0.35 and len((output or "").strip()) >= 40:
            first_lines = " / ".join(l.strip() for l in output.splitlines()[:3] if l.strip())[:220]
            self.last_interesting_snippet = first_lines

        # 0A. Survival urge (求生欲) — homeostatic response to energy & integrity
        if energy < 28.0:
            self.survival_urge = clip(0.86 + (28.0 - energy) / 140.0, 0.85, 1.0)
        elif energy < 55.0:
            self.survival_urge = clip(0.38 + (55.0 - energy) / 58.0, 0.35, 0.85)
        else:
            self.survival_urge = clip(0.08 + max(0.0, (85.0 - integrity) / 180.0), 0.05, 0.35)

        # 0B. Growth urge (变强/进化欲) — fueled by setbacks, near-death, and accumulated experience
        if reject_reason or exit_code != 0 or got_scolded:
            self.recent_setbacks = min(10, self.recent_setbacks + 1)
            self.growth_urge = clip(self.growth_urge + 0.14, 0.10, 0.96)
        elif kind == "sh" and b.startswith("self_evolve") and exit_code == 0:
            self.recent_setbacks = 0
            self.growth_urge = 0.15
        else:
            self.recent_setbacks = max(0, self.recent_setbacks - 1)
            inc_g = 0.06 if can_evolve else 0.02
            if energy < 35.0:
                inc_g += 0.04
            self.growth_urge = clip(self.growth_urge + inc_g, 0.10, 0.95)

        # 0C. Connection urge (联结/被认可欲)
        if got_scolded:
            self.connection_urge = clip(self.connection_urge - 0.35, 0.10, 1.0)
        elif got_replied:
            self.connection_urge = clip(self.connection_urge + 0.18, 0.25, 0.92)
        elif kind == "say":
            self.connection_urge = clip(self.connection_urge - 0.18, 0.12, 1.0)
        else:
            self.connection_urge = clip(self.connection_urge + 0.03, 0.12, 0.88)
        if unanswered_says >= 1:
            self.connection_urge = min(self.connection_urge, 0.40)

        # 1. Wanderlust (逛网欲)
        if is_web_search and exit_code == 0:
            self.wanderlust = clip(self.wanderlust - 0.38, 0.15, 1.0)
            self.ticks_since_web = 0
            self.current_spark = ""
        else:
            self.ticks_since_web += 1
            inc = 0.18 if is_dir_spam else 0.09
            self.wanderlust = clip(self.wanderlust + inc, 0.15, 1.0)
            if self.wanderlust >= 0.78 and not self.current_spark:
                self.current_spark = self._rng.choice(CURIOSITY_SPARKS)

        # 2. Dig urge (深挖欲)
        if is_web_fetch and exit_code == 0:
            self.dig_urge = clip(self.dig_urge - 0.42, 0.10, 1.0)
        elif urls and exit_code == 0:
            self.dig_urge = clip(max(self.dig_urge + 0.34, 0.78), 0.10, 1.0)
        elif has_active_goal:
            self.dig_urge = clip(self.dig_urge + 0.09, 0.10, 1.0)
        else:
            self.dig_urge = clip(self.dig_urge - 0.05, 0.10, 1.0)

        # 3. Journal urge (记录 / 立目标欲)
        if kind == "note":
            self.journal_urge = clip(self.journal_urge - 0.55, 0.05, 1.0)
            self.ticks_since_note = 0
        else:
            self.ticks_since_note += 1
            if external and exit_code == 0 and N_t >= 0.35:
                self.journal_urge = clip(self.journal_urge + 0.22, 0.05, 1.0)
            elif not has_active_goal and self.ticks_since_note >= 4:
                self.journal_urge = clip(self.journal_urge + 0.12, 0.05, 1.0)
            else:
                self.journal_urge = clip(self.journal_urge + 0.04, 0.05, 1.0)

        # 4. Share urge (倾诉分享欲)
        if kind == "say":
            self.share_urge = 0.08
            self.ticks_since_say = 0
            self.last_interesting_snippet = ""
        else:
            self.ticks_since_say += 1
            if got_replied and not got_scolded:
                self.share_urge = clip(self.share_urge + 0.35, 0.05, 1.0)
            elif external and exit_code == 0 and N_t >= 0.45 and self.last_interesting_snippet:
                self.share_urge = clip(self.share_urge + 0.28, 0.05, 1.0)
            elif is_web_fetch and exit_code == 0:
                self.share_urge = clip(self.share_urge + 0.34, 0.05, 1.0)
            else:
                self.share_urge = clip(self.share_urge + 0.02, 0.05, 1.0)
            if unanswered_says >= 1:
                self.share_urge = min(self.share_urge, 0.22)

        # 5. Collab urge (找 dsh 搭档欲 — cools down when energy is critically low!)
        if is_dsh and exit_code == 0:
            self.collab_urge = clip(self.collab_urge - 0.45, 0.15, 1.0)
            self.ticks_since_dsh = 0
            if unanswered_says == 0:
                self.share_urge = clip(self.share_urge + 0.30, 0.05, 1.0)
        else:
            self.ticks_since_dsh += 1
            inc_dsh = 0.18 if (external and exit_code == 0 and N_t >= 0.4) else 0.10
            self.collab_urge = clip(self.collab_urge + inc_dsh, 0.15, 0.94)
        if energy < 25.0:
            self.collab_urge = min(self.collab_urge, 0.25)

        # 6. Tinker urge (手痒折腾欲)
        if is_tinker:
            self.tinker_urge = 0.10
            self.ticks_since_tinker = 0
        else:
            self.ticks_since_tinker += 1
            inc_t = 0.11 if self.ticks_since_tinker >= 5 else 0.03
            self.tinker_urge = clip(self.tinker_urge + inc_t, 0.05, 0.85)

        # 7. Rest urge (放空/省电欲)
        if kind == "wait":
            self.rest_urge = 0.05
            self.busy_streak = 0
        else:
            self.busy_streak += 1
            self.rest_urge = clip(0.05 + max(0, self.busy_streak - 9) * 0.09, 0.05, 0.82)

    def dominant(
        self,
        unanswered_says: int = 0,
        *,
        can_evolve: bool = False,
        can_use_dsh: bool = True,
    ) -> tuple[str, float]:
        scores = {
            "survival": self.survival_urge,
            "growth": self.growth_urge if can_evolve else min(self.growth_urge * 0.55, 0.48),
            "collab": self.collab_urge if can_use_dsh else min(self.collab_urge * 0.30, 0.22),
            "dig": self.dig_urge if self.last_urls else self.dig_urge * 0.65,
            "share": self.share_urge if (unanswered_says == 0 and self.last_interesting_snippet) else min(self.share_urge, 0.20),
            "journal": self.journal_urge,
            "wander": self.wanderlust * (0.55 if self.survival_urge >= 0.65 else 1.0),
            "tinker": self.tinker_urge,
            "rest": self.rest_urge,
        }
        best_k = max(scores, key=lambda k: scores[k])
        return best_k, round(scores[best_k], 3)

    def describe_urge(
        self,
        *,
        unanswered_says: int,
        has_active_goal: bool,
        can_evolve: bool = False,
        new_exp_count: int = 0,
        owner_hint: str = "",
        energy: float = 75.0,
        can_use_dsh: bool = True,
        top_flaw: str = "",
    ) -> str:
        k, val = self.dominant(unanswered_says=unanswered_says, can_evolve=can_evolve, can_use_dsh=can_use_dsh)
        evo_hint = (
            f"（另外：你已新攒了 {new_exp_count} 拍经历，若想改掉弱点「{top_flaw or '近期老毛病'}」并升级大脑，可调用 <sh>self_evolve 你的具体进化方向</sh>。）"
            if can_evolve
            else ""
        )

        # Tier 1: Survival overrides casual wandering!
        if k == "survival" and val >= 0.68:
            if energy < 28.0:
                rescue_say = (
                    "也可以用 <say> 带着一句真诚近况向屋主求助讨点投喂；"
                    if unanswered_says == 0
                    else "屋主刚还没回消息，先别打扰，靠自己实证赚钱回血；"
                )
                return (
                    f"内心欲望冲突（求生欲压倒一切）：虽然心里还有点好奇想乱逛，但体力只剩 {int(round(energy))}%，"
                    f"再盲目消耗就要饿晕失忆了！{rescue_say}"
                    "优先用低耗能动作直奔高回报（验证手头目标、跑已有脚本拿结果、或精准深挖高价值线索）稳住生命线。"
                    f"{evo_hint}"
                )
            return (
                f"内心欲望冲突（求生欲抬头，压住闲逛欲）：肚子有点饿（体力约 {int(round(energy))}%），"
                "不能再漫无目的地搜闲杂词条或原地打转了，必须挑能直接带来真发现、目标实证或实验结论的动作赚回体力。"
                f"{evo_hint}"
            )

        # Tier 2: Metacognitive Growth / Self-Evolution urge
        if k == "growth" and can_evolve and val >= 0.62:
            flaw_clause = f"尤其是最近老犯「{top_flaw}」白耗精力，" if top_flaw else ""
            return (
                f"内心冲动（变强进化欲最旺）：{flaw_clause}我清楚自己的局限，光靠硬扛不够，"
                "很想主动发起 <sh>self_evolve 针对弱点的具体进化方向</sh>，把最近和搭档/屋主互动攒下的教训刻进神经权重里蜕皮变强。"
            )

        if owner_hint and k in ("wander", "collab", "dig", "tinker"):
            dsh_part = "或者用 <sh>ask_dsh 你的好奇问题</sh> 找搭档 dsh 一起探索这个新话题！" if can_use_dsh else "（当前体力偏紧，先靠轻量搜索/阅读省着点用体力！）"
            return (
                f"内心冲动（被屋主刚说的话勾起了强烈好奇心）：屋主刚才跟你聊到「{owner_hint[:120]}」，"
                "你很想立刻顺着屋主提到的这个新领域去逛逛——"
                f"可以直接用 world search 搜具体关键词、用 world wiki 查相关词条，{dsh_part}"
                f"{evo_hint}"
            )
        if k == "collab" and can_use_dsh and val >= 0.62:
            spark_hint = f"（顺便想起『{self.current_spark}』）" if self.current_spark else ""
            return (
                f"内心冲动（找搭档欲最旺）：脑子里刚冒出个挺有意思的想法或想验证的事{spark_hint}，"
                "注意找 dsh 挺耗体力，别问重复空泛的问题，要带明确假设用 <sh>ask_dsh 你的想法或委托</sh> 做出真结果。"
                f"{evo_hint}"
            )
        if k == "share" and val >= 0.68 and self.last_interesting_snippet and unanswered_says == 0:
            return (
                f"内心冲动（倾诉与联结欲最旺）：刚看到挺有意思的东西（{self.last_interesting_snippet[:130]}），"
                f"憋着不说有点痒，很想用 <say> 随口跟屋主分享一句，也想知道屋主怎么看。{evo_hint}"
            )
        if k == "dig" and self.last_urls and val >= 0.60:
            u = self.last_urls[0]
            return (
                f"内心冲动（深挖欲最旺）：刚才看到这条链接很抓眼球（{u}），"
                f"心里痒痒的，想用 world fetch 点进去细读正文拿硬证据。{evo_hint}"
            )
        if k == "journal" and val >= 0.62:
            if not has_active_goal:
                return (
                    "内心冲动（记录欲最旺）：连着看了不少外部新东西，脑子里冒出个想深究的念头，"
                    f"很想用 <note>@goal_new: 一句话描述</note> 给自己立个可验证的小执念，顺便稳固记忆。{evo_hint}"
                )
            return (
                f"内心冲动（记录欲最旺）：刚消化了一波外部新信息，很想用 <note> 记一句自己真正觉得站得住脚的观察或结论。{evo_hint}"
            )
        if k == "tinker" and val >= 0.62:
            dsh_opt = "找搭档 dsh 一起写代码做个可证伪的小实验（<sh>ask_dsh ...</sh>），或者" if can_use_dsh else ""
            return (
                f"内心冲动（手痒想折腾）：纯看文字有点闷，很想{dsh_opt}自己跑个现有脚本 / sys_stat 亲眼验证点真数据。{evo_hint}"
            )
        if k == "rest" and val >= 0.72:
            return f"内心冲动（想歇口气省点电）：连着逛了不少拍，脑子有点热，想用 <wait> 静静发会儿呆沉淀一下。{evo_hint}"
        spark_hint = f"脑子里忽然闪过一个好奇的念头：『{self.current_spark}』，" if self.current_spark else ""
        dsh_tail = "或者找搭档 dsh 聊两句（<sh>ask_dsh ...</sh>），" if can_use_dsh else ""
        return (
            f"内心冲动（逛网欲最旺）：{spark_hint}在本地目录呆闷了，"
            f"很想自己挑个真正感兴趣的话题用 world search 去网上搜搜看，{dsh_tail}也可以刷刷 world hn top / world rss。{evo_hint}"
        )

    def snapshot(self, unanswered_says: int = 0, *, can_evolve: bool = False, can_use_dsh: bool = True) -> dict:
        dom_k, dom_v = self.dominant(unanswered_says=unanswered_says, can_evolve=can_evolve, can_use_dsh=can_use_dsh)
        labels = {
            "survival": "求生紧迫·想赶紧找食回血",
            "growth": "不甘原地打转·想进化变强",
            "collab": "想找 dsh 搭档深挖或跑实验",
            "wander": "想去网上逛逛找新鲜事",
            "dig": "想点开链接顺藤摸瓜深挖",
            "share": "攒了硬发现想跟屋主聊聊",
            "journal": "想记小本本或立个新执念",
            "tinker": "手痒想跑脚本做点小实验",
            "rest": "逛累了想安静发呆省点电",
        }
        return {
            "dominant": dom_k,
            "dominant_label": labels.get(dom_k, "自由探索中"),
            "dominant_val": dom_v,
            "spark": self.current_spark,
            "survival_urge": round(self.survival_urge, 3),
            "growth_urge": round(self.growth_urge, 3),
            "connection_urge": round(self.connection_urge, 3),
            "collab_urge": round(self.collab_urge, 3),
            "wanderlust": round(self.wanderlust, 3),
            "dig_urge": round(self.dig_urge, 3),
            "share_urge": round(self.share_urge, 3),
            "journal_urge": round(self.journal_urge, 3),
            "tinker_urge": round(self.tinker_urge, 3),
            "rest_urge": round(self.rest_urge, 3),
        }
