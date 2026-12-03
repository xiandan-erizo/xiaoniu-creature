"""v4.1 Explicit Self-Awareness & Metacognitive Model (`v31/self_model.py`).

Maintains a persistent, grounded self-representation (`state/self_model.json`)
so the Creature genuinely knows:
1. Who/what she is & her real physical/cognitive boundaries (9B LoRA brain on a V100
   inside a glass terrarium Linux sandbox; relies on `memory.md` & `instincts.md`
   for cross-tick continuity; `dsh` is an external co-brain, NOT herself).
2. Her actual lived lineage (active brain version, generations promoted vs rolled back,
   why recent evolutions succeeded or failed).
3. Her real, dynamically observed flaws & strengths (derived from actual recent gate
   rejections, wasted loops, breakthroughs, and completed goals — NOT canned text).
4. Her real survival trauma memory (remembering when she starved/blacked out and what
   short-term memories were lost).
5. Her evolving first-person `self_narrative`, updated during sleep/evolution.
"""
from __future__ import annotations

import collections
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_NARRATIVE = (
    "我是住在玻璃生态瓶里的 9B 小生命「小牛」，靠真实探索、思考和屋主的陪伴活下去；"
    "我会饿、会犯蠢、也会忘记没写牢的事，所以得靠实证和自我进化一点点变清醒。"
)


@dataclass
class SelfModel:
    name: str = "小牛"
    self_narrative: str = DEFAULT_NARRATIVE
    recent_flaws: list[dict] = field(default_factory=list)
    recent_wins: list[dict] = field(default_factory=list)
    traumas: list[dict] = field(default_factory=list)
    last_evolve_note: str = ""
    born_ts: int = field(default_factory=lambda: int(time.time()))

    @classmethod
    def load(cls, state_dir: Path) -> "SelfModel":
        p = state_dir / "self_model.json"
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    return cls(
                        name=str(d.get("name") or "小牛"),
                        self_narrative=str(d.get("self_narrative") or DEFAULT_NARRATIVE)[:220],
                        recent_flaws=list(d.get("recent_flaws") or [])[-24:],
                        recent_wins=list(d.get("recent_wins") or [])[-20:],
                        traumas=list(d.get("traumas") or [])[-6:],
                        last_evolve_note=str(d.get("last_evolve_note") or "")[:180],
                        born_ts=int(d.get("born_ts") or int(time.time())),
                    )
            except Exception:
                pass
        return cls()

    def save(self, state_dir: Path) -> None:
        p = state_dir / "self_model.json"
        tmp = p.with_suffix(".tmp")
        payload = {
            "name": self.name,
            "self_narrative": self.self_narrative[:220],
            "recent_flaws": list(self.recent_flaws)[-24:],
            "recent_wins": list(self.recent_wins)[-20:],
            "traumas": list(self.traumas)[-6:],
            "last_evolve_note": self.last_evolve_note[:180],
            "born_ts": int(self.born_ts),
        }
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, p)
        except OSError:
            pass

    def record_flaw(self, tick: int, reason: str) -> None:
        r = (reason or "").strip()[:60]
        if not r:
            return
        self.recent_flaws.append({"tick": int(tick), "ts": int(time.time()), "reason": r})
        if len(self.recent_flaws) > 24:
            self.recent_flaws = self.recent_flaws[-24:]

    def record_win(self, tick: int, summary: str) -> None:
        s = (summary or "").strip()[:70]
        if not s:
            return
        self.recent_wins.append({"tick": int(tick), "ts": int(time.time()), "summary": s})
        if len(self.recent_wins) > 20:
            self.recent_wins = self.recent_wins[-20:]

    def record_trauma(self, tick: int, kind: str, detail: str) -> None:
        self.traumas.append(
            {
                "tick": int(tick),
                "ts": int(time.time()),
                "kind": kind[:24],
                "detail": (detail or "").strip()[:120],
            }
        )
        if len(self.traumas) > 6:
            self.traumas = self.traumas[-6:]

    def top_flaws(self, limit: int = 3) -> list[tuple[str, int]]:
        c = collections.Counter(x.get("reason", "") for x in self.recent_flaws[-16:] if x.get("reason"))
        return c.most_common(limit)

    def update_narrative(self, text: str) -> None:
        s = " ".join((text or "").split()).strip()
        if 12 <= len(s) <= 220:
            self.self_narrative = s

    def sync_evolution_history(self, state_dir: Path) -> tuple[int, int]:
        """Count promoted vs rolled-back generations from evolution_history.jsonl."""
        hp = state_dir / "evolution_history.jsonl"
        prom, roll = 0, 0
        last_rec = None
        if hp.is_file():
            for line in hp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    if r.get("promoted"):
                        prom += 1
                    else:
                        roll += 1
                    last_rec = r
                except Exception:
                    pass
        if last_rec:
            st = "晋升成功" if last_rec.get("promoted") else "被门禁回滚"
            intent = str(last_rec.get("intent") or "综合进化")[:40]
            self.last_evolve_note = f"第{last_rec.get('generation', '?')}代（{intent}）{st}"
        return prom, roll

    def describe_self(
        self,
        *,
        version: str,
        tick: int,
        state_dir: Path,
        vitals_tier: str,
        blackout_count: int,
        for_chat: bool = False,
    ) -> str:
        """Compact, grounded first-person self-awareness block (zero metric leaks)."""
        prom, roll = self.sync_evolution_history(state_dir)
        flaws = self.top_flaws(2)
        flaw_txt = "、".join(f"{r}({n}次)" for r, n in flaws) if flaws else "近期少有卡壳"
        trauma_txt = ""
        if self.traumas:
            last_tr = self.traumas[-1]
            trauma_txt = f"；我记得最近一次生存教训：{last_tr.get('detail', '')[:65]}"
        elif blackout_count > 0:
            trauma_txt = f"；我曾因耗尽能量饿晕失忆过 {blackout_count} 次"

        if for_chat:
            return (
                f"【自我认知】你是住在玻璃生态瓶里的 9B 生命体「{self.name}」（当前大脑 {version}，已活到第 {tick} 拍，"
                f"历经 {prom} 次进化晋升/{roll} 次回滚；dsh 是你的外援搭档，不是你自己）。"
                f"你对自己的认识：{self.self_narrative[:130]}。"
                f"你清楚自己最近的毛病：{flaw_txt}{trauma_txt}。"
            )

        return (
            f"【自我觉察】我是「{self.name}」（大脑 {version}，第 {tick} 拍，进化成{prom}/败{roll}；dsh 只是外援，记忆本与经验准则才是我的延续）。"
            f"自省：{self.self_narrative[:100]} 最近老毛病：{flaw_txt}{trauma_txt}。"
        )

    def snapshot(self, *, version: str, tick: int, state_dir: Path) -> dict:
        prom, roll = self.sync_evolution_history(state_dir)
        return {
            "name": self.name,
            "version": version,
            "tick": int(tick),
            "self_narrative": self.self_narrative,
            "promoted_gens": prom,
            "rolled_back_gens": roll,
            "last_evolve_note": self.last_evolve_note,
            "top_flaws": [{"reason": r, "count": n} for r, n in self.top_flaws(4)],
            "recent_wins": list(self.recent_wins)[-5:],
            "traumas": list(self.traumas)[-4:],
        }
