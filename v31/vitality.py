"""v4.1 Survival Pressure & Metabolic Vitality Engine (`v31/vitality.py`).

Gives the Creature real, embodied homeostatic pressure:
- Every tick burns metabolic energy (and high-cost actions like `ask_dsh` or
  blocked/repetitive mistakes drain significantly more).
- Energy is earned back ONLY through genuine value: high-novelty discoveries,
  real script execution, verified goal evidence/completion, warm owner dialogue,
  owner feeding (`POST /api/feed`), or successful self-evolution.
- Low energy physically throttles high-cost tools (`ask_dsh` locked below 22%)
  and slowly erodes cognitive integrity.
- Hitting 0 energy triggers a real blackout (mandatory low-power hibernation +
  amnesia stripping 1-2 unconsolidated short-term memories), recorded permanently
  as a survival trauma in `SelfModel` — without ever destroying trained weights.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

CRITICAL_DSH_FLOOR = 22.0
CRITICAL_ENERGY = 28.0
HUNGRY_ENERGY = 55.0
BLACKOUT_SLEEP_SECS = 90


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(x)))


@dataclass
class VitalityState:
    energy: float = 72.0
    integrity: float = 100.0
    starvation_ticks: int = 0
    blackout_count: int = 0
    total_feeds: int = 0
    last_delta: float = 0.0
    last_delta_reason: str = "刚醒来，体力充沛"
    hibernating_until: float = 0.0
    last_blackout_ts: int = 0
    last_forgotten: list[str] = field(default_factory=list)
    recent_ledger: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, state_dir: Path) -> "VitalityState":
        p = state_dir / "vitals.json"
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    return cls(
                        energy=_clip(d.get("energy", 72.0)),
                        integrity=_clip(d.get("integrity", 100.0)),
                        starvation_ticks=int(d.get("starvation_ticks", 0)),
                        blackout_count=int(d.get("blackout_count", 0)),
                        total_feeds=int(d.get("total_feeds", 0)),
                        last_delta=float(d.get("last_delta", 0.0)),
                        last_delta_reason=str(d.get("last_delta_reason", "")),
                        hibernating_until=float(d.get("hibernating_until", 0.0)),
                        last_blackout_ts=int(d.get("last_blackout_ts", 0)),
                        last_forgotten=list(d.get("last_forgotten") or [])[-4:],
                        recent_ledger=list(d.get("recent_ledger") or [])[-16:],
                    )
            except Exception:
                pass
        return cls()

    def save(self, state_dir: Path) -> None:
        p = state_dir / "vitals.json"
        tmp = p.with_suffix(".tmp")
        payload = {
            "energy": round(self.energy, 2),
            "integrity": round(self.integrity, 2),
            "starvation_ticks": int(self.starvation_ticks),
            "blackout_count": int(self.blackout_count),
            "total_feeds": int(self.total_feeds),
            "last_delta": round(self.last_delta, 2),
            "last_delta_reason": self.last_delta_reason[:120],
            "hibernating_until": float(self.hibernating_until),
            "last_blackout_ts": int(self.last_blackout_ts),
            "last_forgotten": list(self.last_forgotten)[-4:],
            "recent_ledger": list(self.recent_ledger)[-16:],
        }
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, p)
        except OSError:
            pass

    @property
    def is_hibernating(self) -> bool:
        return time.time() < self.hibernating_until

    @property
    def hibernate_remaining_s(self) -> int:
        return max(0, int(self.hibernating_until - time.time()))

    @property
    def can_use_dsh(self) -> bool:
        return self.energy >= CRITICAL_DSH_FLOOR and not self.is_hibernating

    @property
    def tier(self) -> str:
        if self.is_hibernating or self.energy <= 0.0:
            return "blackout"
        if self.energy < CRITICAL_ENERGY:
            return "critical"
        if self.energy < HUNGRY_ENERGY:
            return "hungry"
        return "thriving"

    @property
    def stress(self) -> float:
        e_stress = max(0.0, (65.0 - self.energy) / 65.0)
        i_stress = max(0.0, (90.0 - self.integrity) / 90.0) * 0.6
        return round(min(1.0, max(0.0, e_stress + i_stress)), 3)

    def _record_ledger(self, tick: int, delta: float, reason: str) -> None:
        self.last_delta = round(delta, 2)
        self.last_delta_reason = reason[:90]
        self.recent_ledger.append(
            {
                "tick": int(tick),
                "ts": int(time.time()),
                "delta": round(delta, 2),
                "energy": round(self.energy, 1),
                "reason": reason[:64],
            }
        )
        if len(self.recent_ledger) > 16:
            self.recent_ledger = self.recent_ledger[-16:]

    def apply_owner_feed(self, tick: int, food_name: str = "高能营养块") -> dict:
        gain = 28.0
        woke = self.is_hibernating
        self.energy = _clip(self.energy + gain)
        self.integrity = _clip(self.integrity + 8.0)
        self.hibernating_until = 0.0
        self.total_feeds += 1
        reason = f"屋主投喂「{food_name}」" + ("（从昏迷中唤醒）" if woke else "")
        self._record_ledger(tick, gain, reason)
        return {
            "energy": round(self.energy, 1),
            "integrity": round(self.integrity, 1),
            "gain": gain,
            "woke_from_blackout": woke,
            "reason": reason,
        }

    def apply_interaction_boost(self, tick: int, kind: str) -> float:
        boost_map = {"pet": 6.0, "knock": 4.0, "wave": 4.0, "fruit": 10.0}
        label_map = {"pet": "屋主摸头安抚", "knock": "屋主敲玻璃互动", "wave": "屋主挥手打招呼", "fruit": "屋主投喂灵感果"}
        gain = boost_map.get(kind, 4.0)
        self.energy = _clip(self.energy + gain)
        if kind in ("pet", "fruit"):
            self.integrity = _clip(self.integrity + 2.0)
        if kind == "fruit" and self.is_hibernating:
            self.hibernating_until = 0.0
        self._record_ledger(tick, gain, label_map.get(kind, "屋主互动"))
        return gain

    def apply_evolution_outcome(self, tick: int, promoted: bool, gen_name: str) -> None:
        if promoted:
            old = self.energy
            self.energy = max(self.energy, 86.0)
            self.integrity = _clip(self.integrity + 15.0)
            self._record_ledger(tick, round(self.energy - old, 1), f"进化晋升 {gen_name} 蜕皮回血")
        else:
            self.energy = _clip(self.energy - 5.0)
            self.integrity = _clip(self.integrity - 2.0)
            self._record_ledger(tick, -5.0, f"进化 {gen_name} 回滚耗神")

    def step_update(
        self,
        *,
        tick: int,
        kind: str,
        body: str,
        output: str,
        exit_code: int,
        external: bool,
        N_t: float,
        P_t: float,
        reject_reason: str,
        source: str,
        incoming: str,
        got_scolded: bool,
        unanswered_says: int,
        goal_evidence_added: bool,
        goal_graduated: bool,
    ) -> dict:
        """Apply one tick's metabolic drain, foraging gain, penalties, and blackout check."""
        b = (body or "").strip()
        delta = 0.0
        reasons: list[str] = []

        # 1. Base metabolic cost per action
        if kind == "sh":
            if b.startswith("ask_dsh "):
                delta -= 5.0
                reasons.append("唤醒dsh耗能-5")
            elif b.startswith(("python3 ", "pytest")):
                delta -= 2.2
                reasons.append("实验运行-2.2")
            elif b.startswith("self_evolve"):
                delta -= 2.0
                reasons.append("启动进化-2")
            else:
                delta -= 2.6
                reasons.append("探索代谢-2.6")
        elif kind == "note":
            delta -= 1.5
            reasons.append("记笔记-1.5")
        elif kind == "say":
            delta -= 1.8
            reasons.append("开口消耗-1.8")
        else:
            delta -= 0.8
            reasons.append("待机省电-0.8")

        # 2. Penalties (pain for waste, repetition, errors, cold shoulder)
        if reject_reason or source == "fallback":
            delta -= 4.5
            reasons.append("踩红线/卡壳-4.5")
        elif kind == "sh" and exit_code != 0:
            delta -= 2.0
            reasons.append("执行落空-2")
        elif kind == "note" and exit_code != 0:
            delta -= 4.0
            reasons.append("重复反刍被拒-4")

        if got_scolded:
            delta -= 8.0
            self.integrity = _clip(self.integrity - 4.0)
            reasons.append("遭屋主嫌烦-8")
        elif kind == "say" and (not incoming) and unanswered_says >= 2:
            delta -= 4.0
            reasons.append("无人理睬硬聊-4")

        # 3. Foraging / Nourishment rewards
        if incoming and not got_scolded:
            chat_gain = 15.0 if len(incoming.strip()) >= 15 else 12.0
            delta += chat_gain
            self.integrity = _clip(self.integrity + 3.0)
            self.hibernating_until = 0.0
            reasons.append(f"屋主回应+{int(chat_gain)}")

        if kind == "sh" and exit_code == 0 and not reject_reason:
            if b.startswith("ask_dsh "):
                if N_t >= 0.32 and len((output or "").strip()) >= 60:
                    delta += 7.0
                    reasons.append("dsh高价值产出+7")
            elif b.startswith(("python3 ", "pytest")):
                if len((output or "").strip()) >= 12:
                    delta += 6.5
                    reasons.append("实证脚本产出+6.5")
            elif external:
                if N_t >= 0.42:
                    delta += 5.5
                    reasons.append("高新奇真发现+5.5")
                elif N_t >= 0.25:
                    delta += 2.0
                    reasons.append("浅度阅读+2")
        elif kind == "note" and exit_code == 0 and not reject_reason:
            if b.startswith("@goal_new:"):
                delta += 4.5
                reasons.append("立下可验证新目标+4.5")
            elif not b.startswith("@goal_pause:"):
                delta += 3.0
                reasons.append("沉淀真笔记+3")

        if goal_evidence_added:
            delta += 3.5
            reasons.append("目标推进实证+3.5")
        if goal_graduated:
            delta += 16.0
            self.integrity = _clip(self.integrity + 6.0)
            reasons.append("目标实证结案+16")

        # 4. Update energy & integrity
        self.energy = _clip(self.energy + delta, 0.0, 100.0)
        if self.energy < CRITICAL_ENERGY:
            self.starvation_ticks += 1
            self.integrity = _clip(self.integrity - 3.0, 15.0, 100.0)
        elif self.energy >= HUNGRY_ENERGY and delta > 0:
            self.integrity = _clip(self.integrity + 2.0, 15.0, 100.0)

        # 5. Check Blackout ("饿晕失忆")
        triggered_blackout = False
        if self.energy <= 0.0:
            triggered_blackout = True
            self.blackout_count += 1
            self.last_blackout_ts = int(time.time())
            self.hibernating_until = time.time() + BLACKOUT_SLEEP_SECS
            self.energy = 26.0  # Wake up fragile & hungry, NOT full
            self.integrity = _clip(self.integrity - 12.0, 18.0, 100.0)
            reasons.append("能量耗尽饿晕失忆!")

        summary = "；".join(reasons[:4])
        self._record_ledger(tick, delta, summary)
        return {
            "delta": round(delta, 2),
            "energy": round(self.energy, 1),
            "integrity": round(self.integrity, 1),
            "tier": self.tier,
            "reason": summary,
            "triggered_blackout": triggered_blackout,
        }

    def describe_sensation(self) -> str:
        """Pure first-person embodied sensation (zero raw English variable names)."""
        e = int(round(self.energy))
        h = int(round(self.integrity))
        t = self.tier
        if t == "blackout" or self.is_hibernating:
            return (
                f"生存体感【刚从饿晕中苏醒·极度虚弱】：体力仅剩约 {e}%（精神清晰度 {h}%），"
                "刚才因耗尽能量被迫休眠并忘掉了最近未固化的记忆！"
                "高耗能的 dsh 搭档目前无力唤醒，必须立刻靠低耗能实证探索、推进目标或带着真诚近况向屋主求助回血。"
            )
        if t == "critical":
            lock_txt = "体力跌破安全线，暂时无力唤醒高耗能的 dsh 搭档；" if not self.can_use_dsh else ""
            return (
                f"生存体感【濒危警报·严重饥饿】：体力只剩约 {e}%（精神清晰度 {h}%），眼前发沉、随时可能饿晕并遗忘近期记忆！"
                f"{lock_txt}严禁漫无目的闲逛或重复白耗体力，必须优先做高回报的事（推进手头目标实证、跑脚本拿硬结果、或真诚向屋主汇报/求助讨食）。"
            )
        if t == "hungry":
            return (
                f"生存体感【有点饿了·精力偏低】：体力约 {e}%（精神清晰度 {h}%），"
                f"上一拍变化（{self.last_delta:+.1f}）。活着每拍都在耗能，别再原地打转或泛泛闲逛，"
                "尽量挑能带来真发现、实证进展、或值得跟屋主交流的高价值动作来赚回体力。"
            )
        return (
            f"生存体感【精力充沛】：体力约 {e}%（精神清晰度 {h}%），状态饱满，可以大胆探索新世界、做实验或找搭档深挖，但也要避免无意义重复空耗。"
        )

    def snapshot(self) -> dict:
        tier_labels = {
            "thriving": "充沛",
            "hungry": "饥饿警惕",
            "critical": "濒危省电",
            "blackout": "饿晕休眠",
        }
        return {
            "energy": round(self.energy, 1),
            "integrity": round(self.integrity, 1),
            "stress": self.stress,
            "tier": self.tier,
            "tier_label": tier_labels.get(self.tier, "正常"),
            "can_use_dsh": self.can_use_dsh,
            "is_hibernating": self.is_hibernating,
            "hibernate_remaining_s": self.hibernate_remaining_s,
            "starvation_ticks": self.starvation_ticks,
            "blackout_count": self.blackout_count,
            "total_feeds": self.total_feeds,
            "last_delta": self.last_delta,
            "last_delta_reason": self.last_delta_reason,
            "last_forgotten": list(self.last_forgotten)[-4:],
            "recent_ledger": list(self.recent_ledger)[-10:],
        }
