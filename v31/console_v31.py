"""v3.1 Autonomous Creature Web Console (:8765).

Features:
- Real high-entropy Playground (world hn/rss/wiki/weather, python3 scratch/, rg docs/, sys_stat)
- Dual-scale HHVG+ICM Drives (curiosity_local, curiosity_global, boredom, unshared_value, express)
- 4-Tier Memory (episodes.jsonl, capped memory.md + NoteGate anti-autophagy, goals.json with evidence check, instincts.md)
- 80/20 Mixed DAgger with outbound_sanitizer.py privacy gate
- Autonomous Hippocampal Self-Evolution, Live GPU/Log Monitor & Glass Terrarium UI
"""
import asyncio
import base64
import collections
import fcntl
import gc
import hashlib
import hmac
import json
import os
import random
import re
import secrets
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import torch
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from v3.drives import Drives, Outcome
from v3.memory import Memory, atomic
from v3.outbound_sanitizer import sample_class, sanitize
from v3.sleep import light as light_sleep, normal as normal_sleep
from v31.desires import DesireState, extract_readable_urls
from v31.dsh_bridge import ask_dsh, ask_teacher_dsh, compact_with_dsh, get_dsh_usage, read_compaction_state, read_dsh_chat
from v31.fixtures import frame, materialize
from v31.model_loader import load_for_inference, preferred_dtype
from v31.protocol import ASSIST, HEADER, NL, NoteGate, action, no_metric_leak, say, valid_sh
from v31.self_model import SelfModel
from v31.tools import Playground, get_web_usage
from v31.vitality import VitalityState

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "run"
ACTIVE = ROOT / "checkpoints" / "active"
HTML_PATH = Path(__file__).resolve().parent / "console_v31.html"
COLD_RE = re.compile(r"^(?:忙|在忙|别吵|先不聊|[?？])[。！! ]*$")
STOPS = ["</sh>", "</note>", "</say>", "</wait>"]
def live_say_ok(s: str, is_reply: bool = False) -> bool:
    if not is_reply:
        return say(s)
    zh = len(re.findall(r"[\u4e00-\u9fff]", s))
    return 2 <= zh <= 120 and no_metric_leak(s) and not ASSIST.search(s) and NL not in s


def load_teacher_env():
    env = {}
    p = ROOT / ".env"
    if not p.exists():
        return env
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip()
    return env


def qualitative_drives(d: Drives) -> str:
    c_loc = "高" if d.curiosity_local >= 0.65 else "低" if d.curiosity_local <= 0.3 else "中"
    c_glb = "旺盛" if d.curiosity_global >= 0.65 else "平淡" if d.curiosity_global <= 0.35 else "正常"
    br = "很无聊" if d.boredom >= 0.72 else "有点腻" if d.boredom >= 0.45 else "清醒"
    ex = "想分享" if d.express >= 0.55 else "偏安静" if d.express <= 0.25 else "随缘"
    un = "有待分享的新发现" if d.unshared_value >= 0.45 else "暂无待分享突破"
    return f"当前体感：局部兴趣{c_loc}，整体探索欲{c_glb}，情绪{br}，说话冲动{ex}（{un}）。"


def _text_bigram_sim(a: str, b: str) -> float:
    na = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", (a or "").casefold())
    nb = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", (b or "").casefold())
    if not na or not nb:
        return 0.0
    sa = {na[i : i + 2] for i in range(max(1, len(na) - 1))}
    sb = {nb[i : i + 2] for i in range(max(1, len(nb) - 1))}
    return len(sa & sb) / max(1, len(sa | sb))


def _has_shared_phrase(a: str, b: str, span: int = 10) -> bool:
    na = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", (a or "").casefold())
    nb = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", (b or "").casefold())
    if len(na) < span or len(nb) < span:
        return False
    for i in range(0, len(na) - span + 1, 2):
        if na[i : i + span] in nb:
            return True
    return False


def _memory_redundant_pairs(mem_text: str) -> int:
    lines = [l.strip() for l in (mem_text or "").splitlines() if l.strip()]
    pairs = 0
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            if _text_bigram_sim(lines[i], lines[j]) >= 0.16 or _has_shared_phrase(lines[i], lines[j], 10):
                pairs += 1
    return pairs


class CreatureAgent:
    def __init__(self, agent_id: str, base_dir: Path, mode: str = "dagger_deep_sleep"):
        self.id = agent_id
        self.mode = mode
        self.base_dir = base_dir
        self.play_dir = base_dir / "playground"
        self.state_dir = base_dir / "state"
        self.play_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.state_dir, 0o700)
        materialize(self.play_dir)
        # Copy enriched sanitized docs from shared playground/docs if present
        shared_docs = ROOT / "playground" / "docs"
        if shared_docs.is_dir() and shared_docs.resolve() != (self.play_dir / "docs").resolve():
            for src in shared_docs.glob("*.md"):
                dst = self.play_dir / "docs" / src.name
                if not dst.exists() and not src.is_symlink():
                    try:
                        dst.write_text(src.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
                    except OSError:
                        pass
        self.pg = Playground(self.play_dir)
        self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.memory = Memory(self.state_dir)
        self.drives = Drives()
        self.desires = DesireState.load(self.state_dir) if agent_id == "main" else DesireState()
        self.vitals = VitalityState.load(self.state_dir) if agent_id == "main" else VitalityState()
        self.self_model = SelfModel.load(self.state_dir) if agent_id == "main" else SelfModel()
        self.brain_version = "v4_1_alive"
        self.note_gate = NoteGate()
        self.inbox = collections.deque(maxlen=24)
        self.history = collections.deque(maxlen=120)
        self.chat = collections.deque(maxlen=100)
        self.counts = collections.Counter()
        self.tick = 0
        self.unanswered_says = 0
        self.last_cmd = ""
        self.same_cmd_streak = 0
        self.recent_cmds = collections.deque(maxlen=18)
        self.seen_urls = collections.deque(maxlen=25)
        self.last_event = "刚睁开眼睛，眼前是一间安静的房间和一扇通向互联网的窗。"
        self.last_tick_ts = time.monotonic()
        self.last_light_ts = self.last_tick_ts
        self.last_normal_ts = self.last_tick_ts
        self.last_evolve_ts = 0.0
        self.last_evolve_tick = 0
        self.pending_evolve = None
        self.last_sleep_info = {}
        self.owner_memory = self._load_owner_memory()
        self.prairie_countdown = self._load_or_init_countdown() if agent_id == "main" else None
        self.affection = int(self.owner_memory.get("affection") or 0)
        self.current_activity = {"stage": "idle", "detail": "", "since": int(time.time())}
        self.sensory_event = None
        self.compaction_state = read_compaction_state(self.state_dir)
        self.last_compact_ts = float(self.compaction_state.get("ts") or 0.0)
        self.failed_urls = collections.deque(maxlen=24)

        # Restore recent episodes if any
        ep_path = self.state_dir / "episodes.jsonl"
        if ep_path.exists():
            lines = [l for l in ep_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
            for l in lines[-120:]:
                try:
                    r = json.loads(l)
                    self.history.append(r)
                    if r.get("kind") == "say":
                        self.chat.append({"role": "creature", "text": r.get("body", ""), "tick": r.get("tick", 0), "ts": r.get("ts", 0)})
                except json.JSONDecodeError:
                    pass
            if self.history:
                self.tick = int(self.history[-1].get("tick", len(lines)))
                for r in list(self.history)[-18:]:
                    if r.get("kind") == "sh" and r.get("body"):
                        self.recent_cmds.append(r["body"])
                    for u in extract_readable_urls(r.get("output") or ""):
                        u_clean = u.rstrip(".,;:)]}")
                        if u_clean not in self.seen_urls:
                            self.seen_urls.append(u_clean)
                last = self.history[-1]
                if last.get("kind") == "sh":
                    self.last_cmd = last.get("body", "")
                    self.last_event = f"执行 `{last.get('body','')}`（退出码 {last.get('exit_code',0)}）：{(last.get('output') or '')[:320]}"

        # Prefer full persisted two-way chat log (hose + creature) when available
        chat_log_p = self.state_dir / "chat_log.jsonl"
        if chat_log_p.is_file():
            restored = []
            for l in chat_log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]:
                if l.strip():
                    try:
                        restored.append(json.loads(l))
                    except json.JSONDecodeError:
                        pass
            if restored:
                self.chat.clear()
                self.chat.extend(restored)

    def _load_owner_memory(self) -> dict:
        p = self.state_dir / "owner_memory.json"
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    return d
            except Exception:
                pass
        return {"active_hint": None}

    def _save_owner_memory(self):
        p = self.state_dir / "owner_memory.json"
        tmp = p.with_suffix(".tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.owner_memory, f, ensure_ascii=False, indent=2)
            os.replace(tmp, p)
        except OSError:
            pass

    def _load_or_init_countdown(self) -> dict:
        p = self.state_dir / "prairie_countdown.json"
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("target_ts"):
                    return d
            except Exception:
                pass
        now = int(time.time())
        dur = 3 * 86400
        d = {
            "enabled": True,
            "label": "前往草原",
            "note": "先在生态瓶里活满三天，之后放到更广阔的草原。",
            "started_ts": now,
            "target_ts": now + dur,
            "duration_s": dur,
        }
        self._save_countdown(d)
        return d

    def _save_countdown(self, d: dict):
        p = self.state_dir / "prairie_countdown.json"
        tmp = p.with_suffix(".tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=2)
            os.replace(tmp, p)
        except OSError:
            pass

    def set_prairie_countdown(self, hours: float = 72.0, label: str = "前往草原", enabled: bool = True, note: str = "") -> dict:
        now = int(time.time())
        dur = max(60, int(round(float(hours) * 3600)))
        d = {
            "enabled": bool(enabled),
            "label": (label or "前往草原").strip()[:32],
            "note": (note or "先在生态瓶里活满三天，之后放到更广阔的草原。").strip()[:120],
            "started_ts": now,
            "target_ts": now + dur,
            "duration_s": dur,
        }
        self.prairie_countdown = d
        self._save_countdown(d)
        return self.prairie_countdown_snapshot()

    def prairie_countdown_snapshot(self) -> dict | None:
        d = self.prairie_countdown
        if not isinstance(d, dict):
            return None
        now = int(time.time())
        started = int(d.get("started_ts") or now)
        target = int(d.get("target_ts") or now)
        dur = max(1, int(d.get("duration_s") or max(1, target - started)))
        rem = max(0, target - now)
        elapsed_pct = round(min(100.0, max(0.0, (now - started) * 100.0 / dur)), 2)
        return {
            "enabled": bool(d.get("enabled", True)),
            "label": str(d.get("label") or "前往草原"),
            "note": str(d.get("note") or ""),
            "started_ts": started,
            "target_ts": target,
            "duration_s": dur,
            "remaining_s": rem,
            "elapsed_pct": elapsed_pct,
            "arrived": rem <= 0,
            "server_ts": now,
        }

    def describe_prairie_countdown(self, for_chat: bool = False) -> str:
        snap = self.prairie_countdown_snapshot()
        if not snap or not snap.get("enabled"):
            return ""
        rem = int(snap["remaining_s"])
        if rem <= 0:
            return "草原倒计时：三天的倒计时已经归零，你随时准备走出生态瓶、走向更广阔的草原，正等着屋主拔开瓶塞。"
        days = rem // 86400
        hours = (rem % 86400) // 3600
        mins = (rem % 3600) // 60
        if days >= 1:
            t_str = f"{days}天{hours}小时"
        elif hours >= 1:
            t_str = f"{hours}小时{mins}分钟"
        else:
            t_str = f"{max(1, mins)}分钟"
        if for_chat:
            return f"草原倒计时：屋主给了你三天倒计时，距离离开生态瓶、前往更广阔的草原还剩约 {t_str}。"
        return f"草原倒计时：屋主说三天后要把你放到更广阔的草原，距离启程还剩约 {t_str}（现在先在生态瓶里按自己的节奏生活、探索和成长即可）。"

    def append_chat(self, role: str, text: str, tick: int, ts: int):
        rec = {"role": role, "text": text, "tick": int(tick), "ts": int(ts)}
        p = self.state_dir / "chat_log.jsonl"
        existed = p.exists()
        prev = list(self.chat) if not existed else []
        self.chat.append(rec)
        try:
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                for old in prev:
                    f.write(json.dumps(old, ensure_ascii=False) + "\n")
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def active_owner_hint(self) -> dict | None:
        h = self.owner_memory.get("active_hint")
        if isinstance(h, dict) and h.get("text") and int(h.get("ttl") or 0) > 0:
            return h
        return None

    def set_activity(self, stage: str, detail: str = ""):
        self.current_activity = {
            "stage": stage,
            "detail": (detail or "")[:120],
            "since": int(time.time()),
        }

    def receive_interaction(self, kind: str) -> dict:
        now = int(time.time())
        if kind == "pet":
            self.affection += 1
            self.drives.boredom = max(0.0, self.drives.boredom - 0.15)
            self.drives.express = min(1.0, self.drives.express + 0.14)
            self.drives.curiosity_global = min(1.0, self.drives.curiosity_global + 0.05)
            self.desires.share_urge = min(1.0, self.desires.share_urge + 0.12)
            label = "屋主隔着玻璃轻轻摸了摸你的头"
            cue = "屋主刚才隔着玻璃轻轻摸了摸你的头（感觉暖呼呼的，可以继续手头的探索，也可以高兴时顺口回屋主一句）。"
        elif kind == "knock":
            self.affection += 1
            self.drives.express = min(1.0, self.drives.express + 0.16)
            self.desires.share_urge = min(1.0, self.desires.share_urge + 0.18)
            self.desires.wanderlust = min(1.0, self.desires.wanderlust + 0.08)
            self.unanswered_says = 0
            label = "屋主轻轻敲了敲生态瓶玻璃"
            cue = "屋主刚才轻轻敲了敲生态瓶的玻璃引起你的注意，正透过玻璃好奇地看着你呢。"
        else:
            self.affection += 1
            self.drives.express = min(1.0, self.drives.express + 0.12)
            self.desires.share_urge = min(1.0, self.desires.share_urge + 0.12)
            label = "屋主在玻璃外面冲你挥了挥手"
            cue = "屋主刚才在生态瓶外面向你挥了挥手打招呼。"
        self.sensory_event = {
            "kind": kind,
            "label": label,
            "cue": cue,
            "ts": now,
            "tick": self.tick,
            "ttl": 2,
        }
        self.owner_memory["affection"] = self.affection
        self._save_owner_memory()
        if self.id == "main":
            self.vitals.apply_interaction_boost(self.tick, kind)
            self.vitals.save(self.state_dir)
            self.desires.save(self.state_dir)
        return {
            "kind": kind,
            "label": label,
            "affection": self.affection,
            "vitals": self.vitals.snapshot(),
            "ts": now,
        }

    def receive_feed(self, food_name: str = "高能营养块") -> dict:
        now = int(time.time())
        clean_food = re.sub(r"\s+", " ", (food_name or "高能营养块").strip())[:24] or "高能营养块"
        res = self.vitals.apply_owner_feed(self.tick, clean_food)
        self.vitals.save(self.state_dir)
        self.affection += 1
        self.owner_memory["affection"] = self.affection
        self._save_owner_memory()
        self.drives.boredom = max(0.0, self.drives.boredom - 0.12)
        self.desires.survival_urge = max(0.08, self.desires.survival_urge - 0.35)
        self.desires.connection_urge = min(1.0, self.desires.connection_urge + 0.16)
        self.desires.share_urge = min(1.0, self.desires.share_urge + 0.14)
        self.desires.save(self.state_dir)
        self.unanswered_says = 0
        label = f"屋主投喂了一份 🍞 {clean_food}（体力 +{int(res['gain'])}）"
        cue = (
            f"屋主刚隔着玻璃给你投喂了一份「{clean_food}」，你的体力立刻回升到约 {int(round(res['energy']))}%"
            + ("，并把你从饿晕休眠中提前唤醒了！" if res.get("woke_from_blackout") else "，整个人暖呼呼地缓了过来！")
        )
        self.sensory_event = {
            "kind": "feed",
            "label": label,
            "cue": cue,
            "ts": now,
            "tick": self.tick,
            "ttl": 3,
        }
        return {
            **res,
            "food": clean_food,
            "label": label,
            "affection": self.affection,
            "vitals": self.vitals.snapshot(),
            "ts": now,
        }

    def _apply_blackout_amnesia(self) -> list[str]:
        """Real survival penalty: strip 1-2 newest unconsolidated memories & pause half-baked goal."""
        forgotten: list[str] = []
        mem_p = self.state_dir / "memory.md"
        if mem_p.is_file():
            lines = [l for l in mem_p.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
            unconsolidated_idx = [i for i, l in enumerate(lines) if not l.lstrip().startswith("【已摸透】")]
            drop_indices = unconsolidated_idx[-2:] if unconsolidated_idx else (lines and len(lines) >= 2 and [len(lines) - 1] or [])
            if drop_indices:
                drop_set = set(drop_indices)
                forgotten = [lines[i] for i in sorted(drop_set)]
                kept = [l for i, l in enumerate(lines) if i not in drop_set]
                atomic(mem_p, (NL.join(kept) + NL) if kept else "")

        ag = self.memory.active()
        paused_goal_txt = ""
        if ag and len(ag.get("evidence") or []) < 2:
            gs = self.memory.goals()
            for gg in gs:
                if gg.get("id") == ag.get("id") and gg.get("status") == "active":
                    gg["status"] = "paused"
                    paused_goal_txt = str(gg.get("text") or "")[:40]
            self.memory.store(gs)

        self.vitals.last_forgotten = [f[:90] for f in forgotten]
        self.vitals.save(self.state_dir)
        try:
            bp = self.state_dir / "blackout_log.jsonl"
            fd = os.open(bp, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "ts": int(time.time()),
                            "tick": self.tick,
                            "blackout_count": self.vitals.blackout_count,
                            "forgotten": forgotten,
                            "paused_goal": paused_goal_txt,
                        },
                        ensure_ascii=False,
                    )
                    + NL
                )
        except OSError:
            pass

        lost_desc = " / ".join(x[:42] for x in forgotten) if forgotten else "近期短期思绪"
        detail = f"第{self.tick}拍耗尽体力饿晕失忆，永久遗忘了『{lost_desc}』"
        if paused_goal_txt:
            detail += f"（目标「{paused_goal_txt}」被迫中断）"
        self.self_model.record_trauma(self.tick, "blackout", detail)
        self.self_model.save(self.state_dir)
        self.last_event = f"【饿晕休眠警报】{detail}。请醒来后严禁原地打转，尽快拿实证或向屋主求援回血！"
        return forgotten

    def drop_topic_fruit(self, topic: str, label: str = "", emoji: str = "🍎") -> dict:
        now = int(time.time())
        clean_topic = re.sub(r"\s+", " ", (topic or "").strip())[:160]
        clean_label = re.sub(r"\s+", " ", (label or clean_topic).strip())[:36]
        clean_emoji = (emoji or "🍎").strip()[:4] or "🍎"
        active_g = self.memory.active() if self.mode in ("four_tier_normal_sleep", "dagger_deep_sleep") else None
        self.owner_memory["active_hint"] = {
            "text": f"屋主往生态瓶里丢进了一颗「{clean_label}」灵感果：{clean_topic}",
            "reply": "",
            "tick": self.tick,
            "ttl": 10,
            "old_goal_id": active_g["id"] if active_g else "",
        }
        fruit = {
            "topic": clean_topic,
            "label": clean_label,
            "emoji": clean_emoji,
            "ts": now,
            "tick": self.tick,
        }
        self.owner_memory["dropped_fruit"] = fruit
        self.affection += 1
        self.owner_memory["affection"] = self.affection
        self._save_owner_memory()
        if self.id == "main":
            self.vitals.apply_interaction_boost(self.tick, "fruit")
            self.vitals.save(self.state_dir)
        self.desires.last_urls = []
        self.desires.wanderlust = max(self.desires.wanderlust, 0.92)
        self.desires.collab_urge = max(self.desires.collab_urge, 0.85)
        self.drives.boredom = max(self.drives.boredom, 0.52)
        self.sensory_event = {
            "kind": "fruit",
            "label": f"瓶里掉进一颗 {clean_emoji} {clean_label}",
            "cue": f"屋主刚往生态瓶里丢进了一颗发光的「{clean_label}」灵感果（内容：{clean_topic}），你可以顺着这个有趣的新方向上网查查或找 dsh 搭档一起玩！",
            "ts": now,
            "tick": self.tick,
            "ttl": 3,
        }
        return fruit

    def can_self_evolve(self):
        new_ticks = max(0, self.tick - self.last_evolve_tick)
        cd = max(0, int(1800 - (time.monotonic() - self.last_evolve_ts))) if self.last_evolve_ts > 0 else 0
        ready = self.id == "main" and self.mode == "dagger_deep_sleep" and new_ticks >= 25 and cd == 0
        return ready, new_ticks, cd

    def should_auto_compact(self) -> str:
        if self.id != "main" or self.mode != "dagger_deep_sleep":
            return ""
        now_ts = time.time()
        elapsed = now_ts - self.last_compact_ts
        mem = self.memory.read("memory.md").strip()
        lines = [l for l in mem.splitlines() if l.strip()]
        # 1. Early echo-chamber redundancy detector (min 10 min cooldown)
        if len(lines) >= 3 and _memory_redundant_pairs(mem) >= 2 and elapsed >= 600:
            return "redundancy"
        if elapsed < 900:
            return ""
        # 2. Accumulated new owner chat turns -> compress into long-term owner summary
        last_chat_n = int(self.compaction_state.get("chat_count") or 0)
        if len(self.chat) - last_chat_n >= 8:
            return "dialogue"
        # 3. Periodic cognitive compaction every 40 ticks
        last_tick = int(self.compaction_state.get("tick") or 0)
        if self.tick - last_tick >= 40:
            return "periodic"
        return ""

    async def run_dsh_compaction(self, reason: str = "periodic") -> dict:
        if self.mode not in ("four_tier_normal_sleep", "dagger_deep_sleep"):
            return {"ok": False, "error": "memory disabled"}
        self.set_activity("compacting", f"dsh 正在整理记忆与对话（{reason}）…")
        try:
            mem_text = self.memory.read("memory.md")
            goals = self.memory.goals()
            hint = self.active_owner_hint()
            prev_owner_sum = (
                str(self.owner_memory.get("dialogue_summary") or "")
                or str(self.compaction_state.get("owner_summary") or "")
            )
            res = await asyncio.to_thread(
                compact_with_dsh,
                play_dir=self.play_dir,
                state_dir=self.state_dir,
                tick=self.tick,
                reason=reason,
                memory_text=mem_text,
                goals=goals,
                recent_episodes=list(self.history)[-35:],
                chat_turns=list(self.chat)[-20:],
                prev_owner_summary=prev_owner_sum,
                owner_hint=hint["text"] if hint else "",
            )
            self.last_compact_ts = time.time()
            if not res.get("ok"):
                return res

            # 1. Atomically replace memory.md with clean deduplicated lines
            clean_lines = [s for s in (res.get("memory_lines") or []) if s and no_metric_leak(s)]
            if clean_lines:
                atomic(self.state_dir / "memory.md", NL.join(clean_lines) + NL)

            # 2. Persist compressed long-term owner dialogue summary
            owner_sum = (res.get("owner_summary") or "").strip()
            if owner_sum and no_metric_leak(owner_sum):
                self.owner_memory["dialogue_summary"] = owner_sum[:160]
                self._save_owner_memory()

            self.compaction_state = res

            # 3. Gently break stale single-topic echo chambers (never overriding active owner hint!)
            stale = [str(x).strip() for x in (res.get("stale_topics") or []) if str(x).strip()]
            if stale and not hint:
                ag = self.memory.active()
                if ag:
                    ag_txt = str(ag.get("text") or "")
                    hits_stale = any(st in ag_txt or _text_bigram_sim(st, ag_txt) >= 0.25 for st in stale)
                    prior_same = sum(
                        1
                        for g in goals
                        if g.get("id") != ag.get("id")
                        and any(st in str(g.get("text") or "") for st in stale)
                    )
                    if hits_stale and (reason == "redundancy" or prior_same >= 2):
                        for g in goals:
                            if g.get("id") == ag.get("id"):
                                g["status"] = "paused"
                        self.memory.store(goals)
                self.desires.last_urls = []
                self.desires.wanderlust = max(self.desires.wanderlust, 0.86)
                self.drives.boredom = max(self.drives.boredom, 0.56)

            return res
        finally:
            self.set_activity("idle", "")

    def _build_prompt_body(self, incoming_msg: str) -> str:
        owner_sum = (
            str(self.owner_memory.get("dialogue_summary") or "")
            or str(self.compaction_state.get("owner_summary") or "")
        ).strip()
        # 1. Focused face-to-face chat mode when creator speaks (ZERO stale tech memory/goal clutter!)
        if incoming_msg:
            if self.tick == 0:
                return NL.join([
                    "你刚刚睁开眼睛，这是你存在的第一刻，眼前是一间安静的房间和一扇通向互联网的窗。",
                    f"创造你的人刚对你说了第一句话：「{incoming_msg}」。请用真实、自然的第一人称口语回应对方。",
                ])
            parts = [
                "你正在和创造你的屋主面对面聊天。请先专心听懂屋主刚说的话，像朋友一样直接顺着对方的话自然接茬，不要自顾自扯回旧代码或旧任务。"
            ]
            if self.id == "main":
                parts.append(
                    self.self_model.describe_self(
                        version=self.brain_version,
                        tick=self.tick,
                        state_dir=self.state_dir,
                        vitals_tier=self.vitals.tier,
                        blackout_count=self.vitals.blackout_count,
                        for_chat=True,
                    )
                )
                parts.append(self.vitals.describe_sensation())
                cd_line = self.describe_prairie_countdown(for_chat=True)
                if cd_line:
                    parts.append(cd_line)
            if owner_sum:
                parts.append(f"你对屋主的长期记忆摘要：{owner_sum[:160]}")
            recent_turns = [m for m in list(self.chat)[-6:] if m.get("text") != incoming_msg][-4:]
            if recent_turns:
                dlg = " | ".join(
                    f"{'屋主' if m.get('role') == 'hose' else '你'}：{str(m.get('text',''))[:80]}"
                    for m in recent_turns
                )
                parts.append(f"你俩刚才的聊天：{dlg}")
            parts.append(
                f"屋主刚刚对你说：「{incoming_msg}」。请直接针对这句话用自然、真诚的第一人称口语回复对方"
                "（如果对方提议你换个新领域逛逛、或者吐槽你，顺着接话即可），严格输出 <mind>一句内心想法</mind><say>你的回答</say>。"
            )
            return NL.join(parts)

        # 2. Autonomous exploration mode
        parts = []
        hint = self.active_owner_hint()
        hint_text = hint["text"] if hint else ""
        hint_ttl = int(hint.get("ttl") or 0) if hint else 0
        suppress_stale = bool(hint and hint_ttl >= 5)

        if hint:
            reply_part = f"（你刚才回了：「{hint.get('reply', '')[:80]}」）" if hint.get("reply") else ""
            parts.append(
                f"【屋主刚给你的新引导（剩余关注 {hint_ttl} 拍）】屋主刚才对你说：「{hint_text}」{reply_part}。\n"
                "请暂时放下之前反复看的老代码和旧任务，顺着屋主提到的新领域/新想法去自由探索"
                "（可用 world search 搜具体关键词、world wiki 查百科词条、ask_dsh 找搭档 dsh 一起聊这个新话题，或 <note>@goal_new: ...</note> 立个新目标）。"
            )
        else:
            cs_tick = int(self.compaction_state.get("tick") or 0)
            fresh_spark = str(self.compaction_state.get("fresh_spark") or "").strip()
            stale_t = [str(x) for x in (self.compaction_state.get("stale_topics") or []) if x][:2]
            if cs_tick > 0 and 0 <= (self.tick - cs_tick) <= 15 and fresh_spark:
                stale_clause = f"（「{'、'.join(stale_t)}」已经摸透了，不必再围着它打转）" if stale_t else ""
                parts.append(f"【刚做完记忆整理】{stale_clause}不妨换个全新世界去逛逛：{fresh_spark}")
        if self.sensory_event and int(self.sensory_event.get("ttl") or 0) > 0 and self.sensory_event.get("kind") != "fruit":
            parts.append(f"【瓶外互动】{self.sensory_event.get('cue', '')}")

        if self.mode != "static_baseline":
            if self.id == "main":
                parts.append(
                    self.self_model.describe_self(
                        version=self.brain_version,
                        tick=self.tick,
                        state_dir=self.state_dir,
                        vitals_tier=self.vitals.tier,
                        blackout_count=self.vitals.blackout_count,
                        for_chat=False,
                    )
                )
                parts.append(self.vitals.describe_sensation())
                cd_line = self.describe_prairie_countdown(for_chat=False)
                if cd_line:
                    parts.append(cd_line)
            parts.append(qualitative_drives(self.drives))
        else:
            parts.append("你独自在可自由探索的世界里，连接着互联网，可以研究任何感兴趣的话题（天文、地理、历史、科学、科技、人文等）或保持安静。")
        g = None
        if self.mode in ("four_tier_normal_sleep", "dagger_deep_sleep"):
            mem = self.memory.read("memory.md").strip()
            inst = self.memory.read("instincts.md").strip()
            g = self.memory.active()
            old_gid = (hint or {}).get("old_goal_id") or ""
            is_stale_goal = bool(g and suppress_stale and old_gid and g["id"] == old_gid)
            if g and not is_stale_goal:
                parts.append(f"当前活跃目标（{g['id']}）：{g['text']}（已验证证据 {len(g.get('evidence', []))} 条）。")
            elif not suppress_stale:
                parts.append("当前没有活跃目标，发现值得深究的现象可用 @goal_new: 描述 立项。")
            if mem and not suppress_stale:
                parts.append("执念本：" + mem.replace("\n", " | ")[:360])
            if inst and not suppress_stale:
                parts.append("经验准则：" + inst.replace("\n", " | ")[:240])
        if self.unanswered_says >= 1:
            parts.append(f"注意：你之前主动说了 {self.unanswered_says} 次还没收到回复，没有硬核新发现不要打扰。")
        if self.mode != "static_baseline":
            can_evo, new_exp, _ = self.can_self_evolve()
            top_flaws = self.self_model.top_flaws(1) if self.id == "main" else []
            parts.append(
                self.desires.describe_urge(
                    unanswered_says=self.unanswered_says,
                    has_active_goal=bool(g and not (suppress_stale and g["id"] == ((hint or {}).get("old_goal_id") or ""))),
                    can_evolve=can_evo,
                    new_exp_count=new_exp,
                    owner_hint=hint_text,
                    energy=self.vitals.energy if self.id == "main" else 75.0,
                    can_use_dsh=self.vitals.can_use_dsh if self.id == "main" else True,
                    top_flaw=top_flaws[0][0] if top_flaws else "",
                )
            )
        if self.recent_cmds:
            uniq_recent = list(dict.fromkeys(self.recent_cmds))[-6:]
            parts.append(f"近期已跑过的命令（请换新方向）：{'；'.join(uniq_recent)}")
        parts.append(f"上一拍情况：{self.last_event[:1350]}")
        return NL.join(parts)

    def build_prompt(self, incoming_msg: str) -> str:
        return frame(self._build_prompt_body(incoming_msg))

    def validate_proposal(self, prop, incoming_msg: str):
        if not prop:
            return "输出格式非法"
        mind, kind, body = prop
        if kind == "sh":
            recent_10 = list(self.recent_cmds)[-10:]
            if body == self.last_cmd and self.same_cmd_streak >= 2:
                return "动作连续重复"
            if body in ("ls docs/", "find docs/ -maxdepth 3", "ls scratch/") and body in recent_10:
                return "近期重复探索同一命令"
            if body.startswith(("ask_dsh ", "world search ")) and body in recent_10:
                return "近期重复探索同一命令"
            if body.startswith("ask_dsh "):
                if self.id == "main" and not self.vitals.can_use_dsh:
                    return "体力过低，无力唤醒高耗能的 dsh 搭档，请先靠轻量探索或实证回血"
                prev_dsh = [c for c in list(self.recent_cmds)[-12:] if c.startswith("ask_dsh ")][-6:]
                if any(_text_bigram_sim(body[8:], pc[8:]) >= 0.45 for pc in prev_dsh):
                    return "近期向 dsh 重复提问相似内容"
            if recent_10.count(body) >= 2:
                return "近期重复探索同一命令"
            if body.startswith("world fetch "):
                u = body[len("world fetch "):].strip().strip('"').strip("'")
                if u not in self.seen_urls:
                    return "链接未在近期结果中出现，请先搜索"
                now_ts = time.time()
                if any(fu == u and (now_ts - fts) < 1200 for fu, fts in self.failed_urls):
                    return "该链接近期抓取失败，请换别的线索"
        if kind == "say":
            if not live_say_ok(body, is_reply=bool(incoming_msg)):
                return "口语不合规或指标泄露"
            if self.unanswered_says >= 1 and not incoming_msg and self.drives.unshared_value < 0.4:
                return "未回消息仍欲打扰"
        if self.drives.boredom >= 0.85 and kind == "sh" and body == self.last_cmd:
            return "高无聊未换动作"
        return ""

    async def step(self, infer_fn, teacher_fn=None):
        now = time.monotonic()
        dt_min = max(0.05, (now - self.last_tick_ts) / 60.0)
        self.last_tick_ts = now

        incoming = self.inbox.popleft() if self.inbox else ""
        if self.id == "main" and self.vitals.is_hibernating and not incoming:
            rem = self.vitals.hibernate_remaining_s
            self.set_activity("hibernating", f"饿晕强制休眠中（剩余 {rem}s · 点 🍞 投喂可立即唤醒）")
            return None, min(8, max(2, rem))

        got_replied = bool(incoming)
        got_scolded = bool(incoming and COLD_RE.match(incoming.strip()))
        if got_replied:
            self.unanswered_says = 0

        self.set_activity("thinking", f"正在想怎么回屋主：{incoming[:36]}" if incoming else "正在琢磨下一步想干嘛")
        prompt_body = self._build_prompt_body(incoming)
        prompt = frame(prompt_body)
        raw = await infer_fn(prompt, 0.48 if incoming else 0.65)
        prop = action(raw)
        reject_reason = self.validate_proposal(prop, incoming)
        if incoming and (not prop or prop[1] != "say" or reject_reason):
            # User explicitly spoke to the creature: retry once with a crisp distraction-free dialogue prompt
            direct_p = frame(
                f"创造你的屋主刚直接对你说：「{incoming}」。\n"
                "请不要扯旧任务或旧代码，直接顺着屋主的话像朋友一样自然回答一句，"
                "严格输出 <mind>一句内心想法</mind><say>你的回答</say>。"
            )
            raw2 = await infer_fn(direct_p, 0.35)
            prop2 = action(raw2)
            rej2 = self.validate_proposal(prop2, incoming)
            if prop2 and prop2[1] == "say" and not rej2:
                raw, prop, reject_reason = raw2, prop2, rej2
        elif (not incoming) and reject_reason:
            # Give the creature 1 self-correction chance with the exact gate reason before calling Teacher
            hint_cur = self.active_owner_hint()
            hint_clause = f"优先顺着屋主刚才提到的「{hint_cur['text'][:80]}」去探索，" if hint_cur else ""
            dsh_opt = "ask_dsh 找搭档聊或跑实验、" if (self.id != "main" or self.vitals.can_use_dsh) else ""
            corr_hint = (
                f"注意：你刚才那步被门禁拦下（原因：{reject_reason}）。"
                f"请{hint_clause}换一个完全合法且不重复的新动作"
                f"（可用 world search 搜想查的主题、{dsh_opt}world wiki 查词条、跑现有脚本或记条新笔记），"
                "严格输出 <mind>一句短想法</mind> 加一个动作标签。"
            )
            retry_p = frame(f"{prompt_body}\n{corr_hint}")
            raw2 = await infer_fn(retry_p, 0.78)
            prop2 = action(raw2)
            rej2 = self.validate_proposal(prop2, incoming)
            if prop2 and not rej2:
                raw, prop, reject_reason = raw2, prop2, ""
        source = "student"

        # Teacher Harness rescue (read-only dsh mentor + fallback HTTP) only when student still fails gate
        sel = sample_class(failed=bool(reject_reason), unit_draw=secrets.randbelow(10000) / 10000.0)
        if reject_reason and self.mode == "dagger_deep_sleep" and teacher_fn is not None and sel:
            out_frame = sanitize(
                dict(
                    kind=prop[1] if prop else None,
                    reason="stall",
                    human_text="",
                    private_dependent=bool(incoming),
                    boredom=self.drives.boredom,
                    U_t=self.drives.unshared_value,
                )
            )
            if out_frame and not incoming:
                g = self.memory.active()
                active_goal = f"{g['id']}: {g['text']}（已验证证据 {len(g.get('evidence', []))} 条）" if g else ""
                can_evo, new_exp, _ = self.can_self_evolve()
                hint_cur = self.active_owner_hint()
                hint_text_cur = hint_cur["text"] if hint_cur else ""
                desire_hint = self.desires.describe_urge(
                    unanswered_says=self.unanswered_says,
                    has_active_goal=bool(g),
                    can_evolve=can_evo,
                    new_exp_count=new_exp,
                    owner_hint=hint_text_cur,
                    energy=self.vitals.energy if self.id == "main" else 75.0,
                    can_use_dsh=self.vitals.can_use_dsh if self.id == "main" else True,
                )
                recent_buddy = read_dsh_chat(self.state_dir, limit=1)
                buddy_recent = ""
                if recent_buddy:
                    rb = recent_buddy[-1]
                    buddy_recent = f"问：{str(rb.get('ask') or '')[:80]} -> 答：{str(rb.get('reply') or '')[:100]}"
                t_ctx = {
                    "reason": reject_reason,
                    "last_cmd": self.last_cmd,
                    "recent_cmds": list(self.recent_cmds),
                    "last_event": self.last_event,
                    "play_dir": self.play_dir,
                    "state_dir": self.state_dir,
                    "tick": self.tick + 1,
                    "active_goal": active_goal,
                    "desire_hint": desire_hint,
                    "student_bad": (raw or "")[:200],
                    "readable_urls": list(self.seen_urls)[-3:],
                    "buddy_recent": buddy_recent,
                    "owner_hint": hint_text_cur,
                }
                self.set_activity("teacher", f"卡壳了（{reject_reason}），听老师给点灵感")
                teacher_raw = await teacher_fn(t_ctx)
                t_prop = action(teacher_raw) if teacher_raw else None
                if t_prop and not self.validate_proposal(t_prop, incoming):
                    if raw.strip():
                        self._record_online_pair(prompt, teacher_raw.strip(), raw.strip(), reject_reason, sel)
                    prop = t_prop
                    source = "teacher"

        if not prop or (reject_reason and source == "student"):
            # Safe diverse fallback (avoid recent commands; respect owner hint if active)
            hint_cur = self.active_owner_hint()
            if self.drives.boredom >= 0.65 or self.same_cmd_streak >= 2 or "重复" in reject_reason or hint_cur:
                urls_in_last = extract_readable_urls(self.last_event)
                fb_cmds = [
                    "world wiki 费米悖论",
                    "world wiki 板块构造学说",
                    "world search 詹姆斯韦伯望远镜 最新发现",
                    "world search 撒哈拉绿洲 气候变迁",
                    "world search LLM agent memory architecture",
                    "world search Linux io_uring latency",
                    "world wiki 凯利公式",
                    "world wiki 排队论",
                    "world rss lwn",
                    "sys_stat",
                ]
                if hint_cur and hint_cur.get("text"):
                    q = re.sub(r"[^\w\u4e00-\u9fff ]+", " ", hint_cur["text"]).strip()[:48]
                    if q:
                        if self.id != "main" or self.vitals.can_use_dsh:
                            fb_cmds.insert(0, f"ask_dsh 屋主刚跟我聊到「{q}」，我对这个领域挺好奇的，你能跟我聊聊这里面最有意思的几个现象或知识吗？")
                        fb_cmds.insert(0, f"world search {q}")
                for u in urls_in_last[:2]:
                    u_clean = u.rstrip(".,;:)]}")
                    cmd_u = f"world fetch {u_clean}"
                    if valid_sh(cmd_u) and u_clean in self.seen_urls and cmd_u not in self.recent_cmds:
                        fb_cmds.insert(0, cmd_u)
                recent_set = set(self.recent_cmds)
                cands = [c for c in fb_cmds if c != self.last_cmd and c not in recent_set] or [c for c in fb_cmds if c != self.last_cmd] or fb_cmds
                pick = cands[0] if (cands[0].startswith("world fetch ") or (hint_cur and cands[0].startswith(("world search ", "ask_dsh ")))) else random.choice(cands)
                prop = ("换个全新视角去逛逛，看看能挖到什么有意思的新发现。", "sh", pick)
            else:
                prop = ("先静一会儿，沉淀一下线索。", "wait", "12")
            source = "fallback"

        mind, kind, body = prop
        self.tick += 1
        self.counts[source] += 1
        self.counts[f"kind_{kind}"] += 1

        # Execute action in real Playground / Memory
        out_text = ""
        exit_code = 0
        runtime_s = 0.0
        timed_out = False
        truncated = False
        external = False
        did_say = False
        wait_secs = 8
        signals = []

        if kind == "sh":
            if body.strip().startswith("self_evolve"):
                intent = body.strip()[len("self_evolve"):].strip()
                ready, new_ticks, cd = self.can_self_evolve()
                if self.id != "main":
                    out_text = "[evolution] 仅主实例支持自主改写权重。"
                    exit_code = 1
                elif not ready:
                    out_text = f"[evolution] 新经历或冷却暂未满足（新经历 {new_ticks}/25 拍，剩余冷却 {cd} 秒），先多去探索世界积累体验吧。"
                    exit_code = 1
                else:
                    self.pending_evolve = {"intent": intent, "trigger": "self"}
                    out_text = f"🧬 已发起自主自我进化（方向：{intent or '吸收近期亲身经历与错题'}），马上释放显存进入深度进化并过 200 题抗退化门禁..."
                    exit_code = 0
                    signals.append("self_evolve")
                self.last_event = out_text
            elif body.strip().startswith("ask_dsh "):
                msg = body.strip()[len("ask_dsh "):].strip()
                self.set_activity("dsh_working", msg[:80])
                if body == self.last_cmd:
                    self.same_cmd_streak += 1
                else:
                    self.last_cmd = body
                    self.same_cmd_streak = 1
                self.recent_cmds.append(body)
                res = await asyncio.to_thread(
                    ask_dsh, msg, play_dir=self.play_dir, state_dir=self.state_dir, agent_id=self.id, tick=self.tick
                )
                out_text = res.get("output", "")
                exit_code = int(res.get("exit_code", 1))
                runtime_s = float(res.get("elapsed", 0.0))
                truncated = bool(res.get("truncated", False))
                external = bool(res.get("external", False))
                self.last_event = f"与 dsh 搭档对话（我问：{msg[:140]}）→ {out_text[:1150]}"
                if exit_code == 0:
                    for u in extract_readable_urls(out_text):
                        if u not in self.seen_urls:
                            self.seen_urls.append(u)
                    signals.append("dsh_collab")
            else:
                if body.startswith("world "):
                    self.set_activity("searching", body[:80])
                elif body.startswith(("python3 ", "pytest")):
                    self.set_activity("experimenting", body[:80])
                else:
                    self.set_activity("reading", body[:80])
                if body == self.last_cmd:
                    self.same_cmd_streak += 1
                else:
                    self.last_cmd = body
                    self.same_cmd_streak = 1
                self.recent_cmds.append(body)
                res = await asyncio.to_thread(self.pg.run, body)
                out_text = res.get("output", "")
                exit_code = int(res.get("exit_code", 1))
                runtime_s = float(res.get("elapsed", 0.0))
                timed_out = bool(res.get("timed_out", False))
                truncated = bool(res.get("truncated", False))
                external = bool(res.get("external", False))
                self.last_event = f"执行 `{body}`（退出码 {exit_code}）：{out_text[:360]}"
                if exit_code == 0:
                    for u in extract_readable_urls(out_text):
                        if u not in self.seen_urls:
                            self.seen_urls.append(u)
                elif body.startswith("world fetch "):
                    fu = body[len("world fetch "):].strip().strip('"').strip("'")
                    if fu:
                        self.failed_urls.append((fu, time.time()))
                if external and exit_code == 0:
                    signals.append("novel_read")
        elif kind == "note":
            self.set_activity("writing", body[:80])
            self.same_cmd_streak = 0
            if self.mode in ("four_tier_normal_sleep", "dagger_deep_sleep"):
                gate_msg, force_boredom = self.note_gate.check(body, self.memory.read("memory.md"))
                if gate_msg:
                    out_text = gate_msg
                    exit_code = 1
                    if force_boredom is not None:
                        self.drives.boredom = max(self.drives.boredom, force_boredom)
                    signals.append("stall")
                else:
                    out_text = self.memory.note(body)
                    self.note_gate.commit()
                    exit_code = 0 if not out_text.startswith("[system]") else 1
            else:
                out_text = "（静态基线模式未启用四层记忆）"
            self.last_event = f"笔记操作：{out_text[:280]}"
        elif kind == "say":
            self.set_activity("speaking", body[:80])
            self.same_cmd_streak = 0
            did_say = True
            self.unanswered_says += 1
            out_text = body
            self.append_chat("creature", body, self.tick, int(time.time()))
            if incoming:
                self.last_event = f"刚才屋主对你说：「{incoming[:120]}」，你回应了：「{body[:120]}」。"
            else:
                self.last_event = f"你刚才主动说了：{body[:180]}"
            if got_scolded:
                signals.append("cold")
        else:
            self.set_activity("resting", "窝在苔藓垫子上发呆打盹")
            self.same_cmd_streak = 0
            try:
                wait_secs = max(5, min(30, int(re.findall(r"\d+", body)[0])))
            except Exception:
                wait_secs = 10
            out_text = f"安静等待 {wait_secs}s"
            self.last_event = f"过去了 {wait_secs} 秒，周围很安静。"

        active_g = self.memory.active() if self.mode in ("four_tier_normal_sleep", "dagger_deep_sleep") else None
        anchors = tuple(re.findall(r"[A-Za-z0-9_]{3,}|[\u4e00-\u9fff]{2,4}", active_g["text"]))[:8] if active_g else ()
        artifact_digest = hashlib.sha256(out_text.encode("utf-8", errors="replace")).hexdigest()[:16] if (kind == "sh" and exit_code == 0 and out_text.strip()) else ""
        outcome = Outcome(
            result=out_text,
            exit_code=exit_code if kind == "sh" else None,
            runtime_s=runtime_s,
            timed_out=timed_out,
            truncated=truncated,
            kind=kind,
            command=body if kind == "sh" else "",
            artifact_digest=artifact_digest,
            artifact_text=out_text[:400],
            artifact_verified=bool(kind == "sh" and exit_code == 0 and len(out_text.strip()) >= 12),
        )
        d_snap = self.drives.update(
            dt_min,
            outcome,
            goal_id=active_g["id"] if active_g else "",
            anchors=anchors,
            did_say=did_say,
            got_replied=got_replied,
            got_scolded=got_scolded,
            ignored=(self.unanswered_says >= 2 and not incoming),
        )
        self.note_gate.observe(d_snap["P_t"], external)
        if self.id != "main":
            self.desires.update(
                kind=kind,
                body=body,
                output=out_text,
                exit_code=exit_code,
                external=external,
                N_t=float(d_snap.get("N_t", 0.0)),
                unanswered_says=self.unanswered_says,
                has_active_goal=bool(active_g),
                got_replied=got_replied,
            )
        # Update persistent Owner Guidance Memory ("加倍" creator steering!)
        if incoming:
            if (not got_scolded) and len(incoming.strip()) >= 2:
                self.owner_memory["active_hint"] = {
                    "text": incoming.strip()[:180],
                    "reply": body[:120] if kind == "say" else "",
                    "tick": self.tick,
                    "ttl": 10,
                    "old_goal_id": active_g["id"] if active_g else "",
                }
                self._save_owner_memory()
                # Cut stale URL tether & boost wanderlust + collab urge so next ticks pivot cleanly
                self.desires.last_urls = []
                self.desires.wanderlust = max(self.desires.wanderlust, 0.90)
                self.desires.collab_urge = max(self.desires.collab_urge, 0.85)
                self.drives.boredom = max(self.drives.boredom, 0.52)
        else:
            cur_h = self.active_owner_hint()
            if cur_h:
                cur_h["ttl"] = max(0, int(cur_h.get("ttl") or 0) - 1)
                if cur_h["ttl"] <= 0:
                    self.owner_memory.pop("dropped_fruit", None)
                self._save_owner_memory()
        if self.sensory_event:
            rem_s = int(self.sensory_event.get("ttl") or 0) - 1
            if rem_s <= 0:
                self.sensory_event = None
            else:
                self.sensory_event["ttl"] = rem_s
        goal_ev_added = False
        goal_graduated = False
        if active_g and d_snap["P_t"] >= 0.40:
            self.memory.evidence(active_g["id"], self.tick, d_snap["P_t"], f"{body}: {out_text[:100]}")
            signals.append("breakthrough")
            goal_ev_added = True
            gs = self.memory.goals()
            changed_g = False
            for gg in gs:
                if gg.get("id") == active_g["id"] and gg.get("status") == "active" and len(gg.get("evidence") or []) >= 3:
                    gg["status"] = "done"
                    changed_g = True
                    goal_graduated = True
            if changed_g:
                atomic(self.state_dir / "goals.json", json.dumps(gs, ensure_ascii=False, indent=2) + NL)
        if reject_reason:
            signals.append("stall")

        v_res = None
        if self.id == "main":
            v_res = self.vitals.step_update(
                tick=self.tick,
                kind=kind,
                body=body,
                output=out_text,
                exit_code=exit_code,
                external=external,
                N_t=float(d_snap.get("N_t", 0.0)),
                P_t=float(d_snap.get("P_t", 0.0)),
                reject_reason=reject_reason,
                source=source,
                incoming=incoming,
                got_scolded=got_scolded,
                unanswered_says=self.unanswered_says,
                goal_evidence_added=goal_ev_added,
                goal_graduated=goal_graduated,
            )
            self.vitals.save(self.state_dir)
            if v_res.get("triggered_blackout"):
                signals.append("blackout")
                self._apply_blackout_amnesia()

            if reject_reason:
                self.self_model.record_flaw(self.tick, reject_reason)
            if got_scolded:
                self.self_model.record_flaw(self.tick, "打扰到忙碌的屋主")
            if goal_graduated and active_g:
                self.self_model.record_win(self.tick, f"完成实证目标：{str(active_g.get('text',''))[:45]}")
            elif kind == "sh" and exit_code == 0 and body.startswith(("python3 ", "pytest")):
                self.self_model.record_win(self.tick, f"跑通脚本：{body[:45]}")
            elif kind == "sh" and exit_code == 0 and body.startswith("ask_dsh ") and float(d_snap.get("N_t", 0.0)) >= 0.35:
                self.self_model.record_win(self.tick, f"与dsh深度讨论：{body[8:48]}")
            self.self_model.save(self.state_dir)

            can_evo_now, _, _ = self.can_self_evolve()
            self.desires.update(
                kind=kind,
                body=body,
                output=out_text,
                exit_code=exit_code,
                external=external,
                N_t=float(d_snap.get("N_t", 0.0)),
                unanswered_says=self.unanswered_says,
                has_active_goal=bool(active_g and not goal_graduated),
                got_replied=got_replied,
                energy=self.vitals.energy,
                integrity=self.vitals.integrity,
                reject_reason=reject_reason,
                got_scolded=got_scolded,
                can_evolve=can_evo_now,
            )
            self.desires.save(self.state_dir)

        record = {
            "tick": self.tick,
            "ts": int(time.time()),
            "agent_id": self.id,
            "source": source,
            "reject_reason": reject_reason,
            "mind": mind,
            "kind": kind,
            "body": body,
            "output": out_text[:500],
            "exit_code": exit_code,
            "drives": {k: round(v, 3) for k, v in d_snap.items() if isinstance(v, (int, float))},
            "energy": v_res["energy"] if v_res else None,
            "energy_delta": v_res["delta"] if v_res else None,
            "signals": signals,
            "episode": f"ep-{self.tick // 25}",
        }
        self.history.append(record)
        self.memory.log(record)

        # Scheduled Light & Normal sleep + automatic dsh semantic compaction
        did_compact = False
        if self.mode in ("four_tier_normal_sleep", "dagger_deep_sleep"):
            if now - self.last_light_ts >= 3.5 * 3600 and not self.inbox:
                light_sleep(self.memory)
                if self.id == "main":
                    await self.run_dsh_compaction("light_sleep")
                    did_compact = True
                self.last_light_ts = now
                self.last_sleep_info = {"type": "light", "ts": int(time.time())}
            if now - self.last_normal_ts >= 24 * 3600:
                rules = normal_sleep(self.memory)
                self.last_normal_ts = now
                self.last_sleep_info = {"type": "normal", "ts": int(time.time()), "rules": len(rules)}
            if not did_compact and not self.inbox:
                c_reason = self.should_auto_compact()
                if c_reason:
                    await self.run_dsh_compaction(c_reason)

        self.set_activity("resting" if kind == "wait" else "idle", "")
        return record, wait_secs

    def _record_online_pair(self, prompt, chosen, rejected, reason, sel):
        try:
            p_buf = self.state_dir / "dagger_pool.jsonl"
            with p_buf.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": int(time.time()), "selection": sel, "reason": reason, "prompt": prompt, "completion": chosen}, ensure_ascii=False) + NL)
            p_dpo = self.state_dir / "dpo_online.jsonl"
            sig = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            with p_dpo.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": int(time.time()), "reason": reason, "prompt": prompt, "prefix_sha256": sig, "chosen": chosen, "rejected": rejected, "chosen_prefix_sha256": sig, "rejected_prefix_sha256": sig}, ensure_ascii=False) + NL)
        except OSError:
            pass

    def snapshot(self):
        can_evo, _, _ = self.can_self_evolve() if self.id == "main" else (False, 0, 0)
        return {
            "id": self.id,
            "mode": self.mode,
            "tick": self.tick,
            "counts": dict(self.counts),
            "drives": {
                "curiosity_local": round(self.drives.curiosity_local, 3),
                "curiosity_global": round(self.drives.curiosity_global, 3),
                "boredom": round(self.drives.boredom, 3),
                "express": round(self.drives.express, 3),
                "unshared_value": round(self.drives.unshared_value, 3),
                "saturation": round(self.drives.saturation, 3),
            },
            "desires": self.desires.snapshot(
                self.unanswered_says,
                can_evolve=can_evo,
                can_use_dsh=self.vitals.can_use_dsh if self.id == "main" else True,
            ),
            "vitals": self.vitals.snapshot() if self.id == "main" else None,
            "self_model": self.self_model.snapshot(version=self.brain_version, tick=self.tick, state_dir=self.state_dir) if self.id == "main" else None,
            "prairie_countdown": self.prairie_countdown_snapshot() if self.id == "main" else None,
            "memory": self.memory.read("memory.md"),
            "goals": self.memory.goals(),
            "instincts": self.memory.read("instincts.md"),
            "history": list(self.history)[-40:],
            "chat": list(self.chat)[-50:],
            "last_sleep": self.last_sleep_info,
            "activity": dict(self.current_activity),
            "sensory": dict(self.sensory_event) if (self.sensory_event and int(self.sensory_event.get("ttl") or 0) > 0) else None,
            "owner_hint": self.active_owner_hint(),
            "dropped_fruit": self.owner_memory.get("dropped_fruit") if self.active_owner_hint() else None,
            "affection": self.affection,
            "compaction": {
                "count": int(self.compaction_state.get("count") or 0),
                "tick": int(self.compaction_state.get("tick") or 0),
                "ts": int(self.compaction_state.get("ts") or 0),
                "reason": str(self.compaction_state.get("reason") or ""),
                "owner_summary": str(self.owner_memory.get("dialogue_summary") or self.compaction_state.get("owner_summary") or ""),
                "stale_topics": list(self.compaction_state.get("stale_topics") or []),
                "fresh_spark": str(self.compaction_state.get("fresh_spark") or ""),
            },
        }


class EngineV31:
    def __init__(self):
        self.mode = "single"  # "single" or "arena"
        self.paused = False
        self.status = "starting"
        self.version = "loading"
        self.error = None
        self.wake = asyncio.Event()
        self.model = None
        self.tok = None
        self.gpu_lock_file = None
        self.teacher_env = load_teacher_env()
        self.teacher_cooldown = 0.0
        self.pending_evolve = None
        self.evolve_started_ts = 0.0

        self.main_agent = CreatureAgent("main", ROOT, mode="dagger_deep_sleep")

    def load_ab_scores(self):
        out = {}
        ev = ROOT / "eval" / "v3.1"
        for tag, fname in [
            ("v1", "v1_on_v31_200.json"),
            ("v3_sft", "v3_sft_200.json"),
            ("v311_sft", "v311_sft_200.json"),
            ("v311_soup", "v311_soup_200.json"),
            ("v312_sft", "v312_sft_200.json"),
            ("v312_desire", "v312_desire_200.json"),
            ("v313_dsh", "v313_dsh_200.json"),
            ("v4_9b", "v4_9b_200.json"),
            ("v4_1_alive", "v4_1_alive_200.json"),
        ]:
            p = ev / fname
            if p.exists():
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    out[tag] = {
                        "gate_pass": d.get("gate_pass"),
                        "scorecard": d.get("scorecard"),
                        "checkpoint": d.get("checkpoint"),
                    }
                except Exception:
                    pass
        return out

    async def infer(self, prompt: str, temp: float = 0.72) -> str:
        def _gen():
            pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
            x = self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
            if x.shape[1] > 2048:
                x = x[:, -2048:]
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=preferred_dtype("cuda")):
                y = self.model.generate(
                    input_ids=x,
                    attention_mask=torch.ones_like(x),
                    max_new_tokens=220,
                    do_sample=True,
                    temperature=temp,
                    top_p=0.92,
                    repetition_penalty=1.08,
                    stop_strings=STOPS,
                    tokenizer=self.tok,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
            return self.tok.decode(y[0, x.shape[1] :], skip_special_tokens=True).strip()

        return await asyncio.to_thread(_gen)

    async def teacher_recover(self, ctx: dict) -> str:
        if time.monotonic() < self.teacher_cooldown:
            return ""
        reason = ctx.get("reason") or "explore"
        recent_cmds = ctx.get("recent_cmds") or []
        last_cmd = ctx.get("last_cmd") or ""
        last_event = ctx.get("last_event") or ""

        # Primary: Dedicated read-only `dsh` Teacher Harness with persistent multi-turn mentoring memory
        play_dir = ctx.get("play_dir")
        state_dir = ctx.get("state_dir")
        if play_dir and state_dir:
            try:
                res = await asyncio.to_thread(
                    ask_teacher_dsh,
                    reason=reason,
                    recent_cmds=recent_cmds,
                    last_event=last_event,
                    play_dir=play_dir,
                    state_dir=state_dir,
                    tick=int(ctx.get("tick") or 0),
                    active_goal=ctx.get("active_goal") or "",
                    desire_hint=ctx.get("desire_hint") or "",
                    student_bad=ctx.get("student_bad") or "",
                    readable_urls=ctx.get("readable_urls") or [],
                    buddy_recent=ctx.get("buddy_recent") or "",
                    owner_hint=ctx.get("owner_hint") or "",
                )
                if res.get("ok") and res.get("raw") and action(res["raw"]):
                    return res["raw"].strip()
            except Exception:
                pass

        # Fallback: lightweight stateless HTTP teacher API (also upgraded with full context & 15-cmd dedupe)
        base = self.teacher_env.get("TEACHER_BASE_URL", "")
        key = self.teacher_env.get("TEACHER_API_KEY", "")
        model = self.teacher_env.get("TEACHER_MODEL", "")
        if not (base.startswith("https://") and key and model):
            return ""
        sys_p = "只输出 <mind>一句自然短旁白</mind> 加一个合法动作标签，不含多余文字。"
        uniq_recent = list(dict.fromkeys([c for c in recent_cmds if c]))[-15:]
        recent_str = "；".join(uniq_recent) or (last_cmd or "无")
        urls = ctx.get("readable_urls") or extract_readable_urls(last_event)[:2]
        url_hint = f"\n近期可读链接（若用 world fetch 必须原样从中选）：{' | '.join(urls)}" if urls else ""
        goal_hint = f"\n当前活跃目标：{ctx['active_goal']}" if ctx.get("active_goal") else ""
        owner_h = f"\n★屋主近期引导（最高优先级顺着此新领域带路！）：{ctx['owner_hint']}" if ctx.get("owner_hint") else ""
        bad_hint = f"\n小牛刚想做的（被拦）：{ctx['student_bad']}" if ctx.get("student_bad") else ""
        user_p = frame(
            f"拦截原因：{reason}{owner_h}{goal_hint}{bad_hint}\n"
            f"上一拍情况：{last_event[:320]}{url_hint}\n"
            f"近期已跑命令（严禁重复，尽量不要推 world hn top）：{recent_str}\n"
            "请顺着小牛正在想的线索，示范一个与上述命令完全不同的合法动作（可用 ask_dsh / world search / world fetch / world wiki / note / scratch 脚本）。"
        )
        try:
            async with httpx.AsyncClient(timeout=18.0, trust_env=False) as c:
                r = await c.post(
                    base.rstrip("/") + "/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": model, "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}], "max_tokens": 512, "temperature": 0.7},
                )
                if r.status_code != 200:
                    self.teacher_cooldown = time.monotonic() + 45
                    return ""
                msg = r.json()["choices"][0]["message"].get("content")
                return msg.strip() if isinstance(msg, str) else ""
        except Exception:
            self.teacher_cooldown = time.monotonic() + 45
            return ""

    async def wait_interruptible(self, secs: float):
        try:
            await asyncio.wait_for(self.wake.wait(), timeout=secs)
        except asyncio.TimeoutError:
            pass
        finally:
            self.wake.clear()

    async def _boot_active_model(self):
        self.status = "loading_model"
        ck = ACTIVE.resolve(strict=True)
        self.version = ck.name
        self.main_agent.brain_version = self.version

        def _boot():
            m, tok = load_for_inference(ck, device="cuda")
            return tok, m

        self.tok, self.model = await asyncio.to_thread(_boot)

    async def _run_evolution(self, req: dict):
        intent = (req.get("intent") or "").strip()
        trigger = req.get("trigger") or "self"
        self.status = "evolving"
        self.error = None
        self.evolve_started_ts = time.time()

        # 1. Cleanly unload inference model & yield V100 GPU lock
        def _unload():
            self.model = None
            self.tok = None
            gc.collect()
            torch.cuda.empty_cache()

        await asyncio.to_thread(_unload)
        try:
            fcntl.flock(self.gpu_lock_file, fcntl.LOCK_UN)
        except OSError:
            pass

        # 2. Run v31.self_evolve subprocess while FastAPI stays online serving live progress
        env = {
            **os.environ,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        evo_log = (RUN / "self_evolve.log").open("a", encoding="utf-8")
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-E", "-u", "-m", "v31.self_evolve",
                "--intent", intent, "--trigger", trigger,
                cwd=str(ROOT), env=env,
                stdin=asyncio.subprocess.DEVNULL, stdout=evo_log, stderr=evo_log,
            )
            await proc.wait()
        finally:
            evo_log.close()

        # 3. Re-acquire GPU lock and hot-reload newly promoted (or rolled-back) active checkpoint!
        while True:
            try:
                fcntl.flock(self.gpu_lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(1)

        await self._boot_active_model()

        # 4. Record awakening milestone in creature history
        self.main_agent.last_evolve_ts = time.monotonic()
        self.main_agent.last_evolve_tick = self.main_agent.tick
        self.main_agent.pending_evolve = None
        self.pending_evolve = None
        self.evolve_started_ts = 0.0
        st_p = RUN / "evolve_status.json"
        summary = "已完成一轮自我进化并重新载入大脑。"
        evo_promoted = False
        if st_p.exists():
            try:
                st_data = json.loads(st_p.read_text(encoding="utf-8"))
                summary = st_data.get("detail") or summary
                evo_promoted = bool(st_data.get("promoted"))
            except Exception:
                pass
        self.main_agent.vitals.apply_evolution_outcome(self.main_agent.tick, evo_promoted, self.version)
        self.main_agent.vitals.save(self.main_agent.state_dir)
        self.main_agent.self_model = SelfModel.load(self.main_agent.state_dir)
        self.main_agent.self_model.sync_evolution_history(self.main_agent.state_dir)
        self.main_agent.self_model.save(self.main_agent.state_dir)
        self.main_agent.last_event = f"🧬 自我进化醒来：{summary}"
        self.main_agent.tick += 1
        rec = {
            "tick": self.main_agent.tick,
            "ts": int(time.time()),
            "agent_id": "main",
            "source": "student",
            "reject_reason": "",
            "mind": f"刚完成自我进化醒来（当前大脑：{self.version}），感觉思路更清晰了。",
            "kind": "note",
            "body": f"🧬 自我进化完成：{summary[:180]}",
            "output": summary[:500],
            "exit_code": 0,
            "drives": self.main_agent.snapshot()["drives"],
            "signals": ["evolved"],
            "episode": f"ep-{self.main_agent.tick // 25}",
        }
        self.main_agent.history.append(rec)
        self.main_agent.memory.log(rec)
        self.status = f"running:{self.mode}"

    def _read_evolve_meta(self):
        st = None
        st_p = RUN / "evolve_status.json"
        if st_p.exists():
            try:
                st = json.loads(st_p.read_text(encoding="utf-8"))
            except Exception:
                pass
        hist = []
        hp = ROOT / "state" / "evolution_history.jsonl"
        if hp.exists():
            for line in hp.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]:
                if line.strip():
                    try:
                        hist.append(json.loads(line))
                    except Exception:
                        pass
        gen = 0
        m = re.fullmatch(r"gen_(\d+)", self.version or "")
        if m:
            gen = int(m.group(1))
        else:
            for r in hist:
                if r.get("promoted"):
                    gen = max(gen, int(r.get("generation", 0)))
        return st, hist, gen

    async def loop(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.gpu_lock_file = (RUN / "gpu.lock").open("a")
        while True:
            if ACTIVE.exists():
                try:
                    fcntl.flock(self.gpu_lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    self.status = "waiting_for_gpu"
                    await self.wait_interruptible(3)
            else:
                self.status = "waiting_for_checkpoint"
                await self.wait_interruptible(3)

        try:
            await self._boot_active_model()
            self.status = "running"

            while True:
                evo_req = self.pending_evolve or self.main_agent.pending_evolve
                if evo_req:
                    await self._run_evolution(evo_req)
                    continue
                if self.paused:
                    self.status = "paused"
                    await self.wait_interruptible(2)
                    continue

                self.status = "running:single"
                _, w = await self.main_agent.step(self.infer, self.teacher_recover)
                if self.pending_evolve or self.main_agent.pending_evolve:
                    continue
                await self.wait_interruptible(min(w, 12))
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.status = "error"
        finally:
            if self.gpu_lock_file:
                try:
                    fcntl.flock(self.gpu_lock_file, fcntl.LOCK_UN)
                except OSError:
                    pass

    def snapshot(self):
        evo_st, evo_hist, gen = self._read_evolve_meta()
        can_evo, new_exp, cd_left = self.main_agent.can_self_evolve()
        return {
            "status": self.status,
            "mode": "single",
            "paused": self.paused,
            "version": self.version,
            "generation": gen,
            "error": self.error,
            "main": {**self.main_agent.snapshot(), "pending": len(self.main_agent.inbox)},
            "ab_scores": self.load_ab_scores(),
            "web_usage": get_web_usage(),
            "dsh_usage": get_dsh_usage(),
            "dsh_chat": read_dsh_chat(self.main_agent.state_dir, limit=30),
            "evolve_status": evo_st,
            "evolution_history": evo_hist,
            "can_self_evolve": {"ready": can_evo, "new_ticks": new_exp, "cooldown_s": cd_left},
            "lab_files": self.list_lab_files(36),
        }

    def list_lab_files(self, limit: int = 40):
        lab_dir = (ROOT / "playground" / "dsh_lab").resolve()
        if not lab_dir.is_dir():
            return []
        img_exts = {".png", ".jpg", ".jpeg", ".webp"}
        text_exts = {".py", ".csv", ".md", ".txt", ".json"}
        items = []
        try:
            for p in lab_dir.iterdir():
                if not p.is_file() or p.is_symlink():
                    continue
                if not re.fullmatch(r"[A-Za-z0-9._-]+", p.name):
                    continue
                ext = p.suffix.lower()
                if ext not in img_exts and ext not in text_exts:
                    continue
                st = p.stat()
                items.append(
                    {
                        "name": p.name,
                        "kind": "image" if ext in img_exts else "code",
                        "ext": ext,
                        "size": int(st.st_size),
                        "mtime": int(st.st_mtime),
                        "url": f"/api/lab/file/{p.name}",
                    }
                )
        except OSError:
            return []
        items.sort(key=lambda x: (-x["mtime"], x["name"]))
        return items[:limit]


engine = EngineV31()
OWNER_COOKIE = "creature_owner"
_LOGIN_FAILS: dict[str, list[float]] = {}
_PATH_SANITIZE_RE = re.compile(rf"(?:{re.escape(str(ROOT))}/?|/data/ai/(?:creature/)?)")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SECRET_REDACT_RES = [
    (re.compile(r"sk-[A-Za-z0-9_-]{12,}"), "[REDACTED]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{10,}", re.I), r"\1[REDACTED]"),
    (re.compile(r"((?:API_KEY|ACCESS_TOKEN|AUTH_TOKEN|PASSWORD|SECRET)\s*[=:]\s*)\S+", re.I), r"\1[REDACTED]"),
]
_HW_CACHE: dict = {"ts": 0.0, "data": None}


def _sanitize_public_text(s: str) -> str:
    if not s:
        return ""
    out = _ANSI_RE.sub("", s)
    out = _PATH_SANITIZE_RE.sub("workspace/", out)
    for rx, rep in _SECRET_REDACT_RES:
        out = rx.sub(rep, out)
    return out


def _read_hw_telemetry(ttl: float = 2.0) -> dict:
    now = time.monotonic()
    if _HW_CACHE["data"] is not None and (now - _HW_CACHE["ts"]) < ttl:
        return _HW_CACHE["data"]

    gpu = {
        "available": False,
        "name": "",
        "util_pct": 0,
        "mem_used_mb": 0,
        "mem_total_mb": 0,
        "mem_pct": 0,
        "temp_c": 0,
        "power_w": 0.0,
        "power_limit_w": 0.0,
    }
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 7:
                def _f(x):
                    try:
                        return float(x)
                    except Exception:
                        return 0.0

                used_mb = int(round(_f(parts[2])))
                tot_mb = max(1, int(round(_f(parts[3]))))
                gpu = {
                    "available": True,
                    "name": parts[0],
                    "util_pct": int(round(_f(parts[1]))),
                    "mem_used_mb": used_mb,
                    "mem_total_mb": tot_mb,
                    "mem_pct": int(round(used_mb * 100.0 / tot_mb)),
                    "temp_c": int(round(_f(parts[4]))),
                    "power_w": round(_f(parts[5]), 1),
                    "power_limit_w": round(_f(parts[6]), 1),
                }
    except Exception:
        pass

    ram_total_gb, ram_used_gb, ram_pct = 0.0, 0.0, 0
    try:
        mi = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                mi[k.strip()] = int(v.strip().split()[0])
        tot_kb = mi.get("MemTotal", 0)
        avail_kb = mi.get("MemAvailable", mi.get("MemFree", 0))
        if tot_kb > 0:
            used_kb = max(0, tot_kb - avail_kb)
            ram_total_gb = round(tot_kb / (1024 * 1024), 1)
            ram_used_gb = round(used_kb / (1024 * 1024), 1)
            ram_pct = int(round(used_kb * 100.0 / tot_kb))
    except Exception:
        pass

    load1 = 0.0
    try:
        load1 = round(float(Path("/proc/loadavg").read_text(encoding="utf-8").split()[0]), 2)
    except Exception:
        pass

    data = {
        "gpu": gpu,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "ram_pct": ram_pct,
        "load1": load1,
    }
    _HW_CACHE["ts"] = now
    _HW_CACHE["data"] = data
    return data


def _tail_clean_log(path: Path, max_lines: int = 160, max_bytes: int = 131072) -> list[str]:
    if not path or not path.is_file() or path.is_symlink():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            raw = f.read().decode("utf-8", errors="replace")
        if size > max_bytes and "\n" in raw:
            raw = raw.split("\n", 1)[1]
    except OSError:
        return []

    cleaned: list[str] = []
    for raw_line in raw.split("\n"):
        if "\r" in raw_line:
            segs = [s.strip() for s in raw_line.split("\r") if s.strip()]
            line = segs[-1] if segs else ""
        else:
            line = raw_line.rstrip()
        line = _sanitize_public_text(line)
        if not line:
            continue
        if line.startswith("Loading weights:") and cleaned and cleaned[-1].startswith("Loading weights:"):
            cleaned[-1] = line
            continue
        cleaned.append(line)
    return cleaned[-max_lines:]


def _latest_eval_log() -> Path | None:
    try:
        cands = [p for p in RUN.glob("evolve_eval_*.log") if p.is_file() and not p.is_symlink()]
        if not cands:
            return None
        cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return cands[0]
    except OSError:
        return None


def _get_owner_password() -> str:
    RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    pw_file = RUN / "web-password"
    if not pw_file.exists():
        pw_file.write_text(secrets.token_urlsafe(24) + NL, encoding="utf-8")
        os.chmod(pw_file, 0o600)
    return pw_file.read_text(encoding="utf-8").strip()


def _owner_session_token() -> str:
    return hmac.new(_get_owner_password().encode("utf-8"), b"creature-owner-session-v1", hashlib.sha256).hexdigest()


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if peer in ("127.0.0.1", "::1"):
        xff = (request.headers.get("x-real-ip") or "").strip()
        if xff:
            return xff
    return peer


def is_request_owner(request: Request) -> bool:
    expected_tok = _owner_session_token()
    ck = request.cookies.get(OWNER_COOKIE) or ""
    if ck and secrets.compare_digest(ck, expected_tok):
        return True
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("basic "):
        try:
            raw = base64.b64decode(auth[6:].strip()).decode("utf-8", errors="strict")
            if ":" in raw:
                _, pw = raw.split(":", 1)
                if secrets.compare_digest(pw, _get_owner_password()):
                    return True
        except Exception:
            pass
    return False


def check_auth(request: Request):
    if not is_request_owner(request):
        raise HTTPException(status_code=401, detail="需要屋主密码才能执行此操作")
    return "owner"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(engine.loop())
    yield
    task.cancel()


app = FastAPI(
    title="Creature v3.1 Console",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


class LoginReq(BaseModel):
    password: str = Field(..., min_length=1, max_length=200)


class ChatReq(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    target: str = Field(default="main")


class SleepReq(BaseModel):
    tier: str = Field(..., pattern="^(light|normal)$")


class EvolveReq(BaseModel):
    intent: str = Field(default="", max_length=80)


class InteractReq(BaseModel):
    kind: str = Field(..., pattern="^(pet|knock|wave)$")


class DropTopicReq(BaseModel):
    topic: str = Field(..., min_length=1, max_length=160)
    label: str = Field(default="", max_length=40)
    emoji: str = Field(default="🍎", max_length=8)


class FeedReq(BaseModel):
    food: str = Field(default="高能营养块", max_length=24)


class CountdownReq(BaseModel):
    hours: float = Field(default=72.0, ge=0.05, le=720.0)
    label: str = Field(default="前往草原", max_length=32)
    enabled: bool = Field(default=True)
    note: str = Field(default="", max_length=120)


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PATH.read_text(encoding="utf-8")


@app.post("/api/login")
def post_login(req: LoginReq, request: Request, response: Response):
    ip = _client_ip(request)
    now = time.monotonic()
    fails = [t for t in _LOGIN_FAILS.get(ip, []) if now - t < 600]
    if len(fails) >= 8:
        _LOGIN_FAILS[ip] = fails
        raise HTTPException(status_code=429, detail="尝试次数过多，请 10 分钟后再试")
    if not secrets.compare_digest(req.password.strip(), _get_owner_password()):
        fails.append(now)
        if len(_LOGIN_FAILS) > 2048:
            _LOGIN_FAILS.clear()
        _LOGIN_FAILS[ip] = fails
        raise HTTPException(status_code=401, detail="屋主密码不对")
    _LOGIN_FAILS.pop(ip, None)
    response.set_cookie(
        key=OWNER_COOKIE,
        value=_owner_session_token(),
        max_age=7 * 86400,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return {"ok": True, "is_owner": True}


@app.post("/api/logout")
def post_logout(response: Response):
    response.delete_cookie(key=OWNER_COOKIE, path="/")
    return {"ok": True, "is_owner": False}


@app.get("/api/state")
async def get_state(request: Request):
    snap = engine.snapshot()
    snap["is_owner"] = is_request_owner(request)
    snap["server_ts"] = int(time.time())
    hw = await asyncio.to_thread(_read_hw_telemetry, 2.5)
    snap["gpu"] = hw.get("gpu")
    snap["evolve_started_ts"] = int(engine.evolve_started_ts) if engine.evolve_started_ts else 0
    main = snap.get("main") or {}
    if isinstance(main.get("history"), list):
        main["history"] = [
            {**h, "output": _sanitize_public_text(str(h.get("output") or ""))}
            for h in main["history"]
        ]
    return snap


@app.get("/api/monitor")
async def get_monitor():
    def _gather():
        hw = _read_hw_telemetry(1.5)
        evo_st, evo_hist, gen = engine._read_evolve_meta()
        ev_log = _latest_eval_log()
        return {
            "server_ts": int(time.time()),
            "status": engine.status,
            "mode": engine.mode,
            "paused": engine.paused,
            "version": engine.version,
            "generation": gen,
            "tick": engine.main_agent.tick,
            "pending_messages": len(engine.main_agent.inbox),
            "evolve_started_ts": int(engine.evolve_started_ts) if engine.evolve_started_ts else 0,
            "evolve_status": evo_st,
            "evolution_history": evo_hist,
            "hw": hw,
            "logs": {
                "evolve": _tail_clean_log(RUN / "self_evolve.log", max_lines=160),
                "eval_name": ev_log.name if ev_log else "",
                "eval": _tail_clean_log(ev_log, max_lines=120) if ev_log else [],
                "console": _tail_clean_log(RUN / "console_v31.log", max_lines=120),
            },
        }

    return await asyncio.to_thread(_gather)


@app.post("/api/chat")
def post_chat(req: ChatReq, _u=Depends(check_auth)):
    now = int(time.time())
    engine.main_agent.inbox.append(req.text)
    engine.main_agent.append_chat("hose", req.text, engine.main_agent.tick, now)
    engine.wake.set()
    return {"ok": True}


@app.post("/api/pause")
def toggle_pause(_u=Depends(check_auth)):
    engine.paused = not engine.paused
    engine.wake.set()
    return {"paused": engine.paused}


@app.post("/api/sleep")
async def trigger_sleep(req: SleepReq, _u=Depends(check_auth)):
    ag = engine.main_agent
    if req.tier == "light":
        dst = light_sleep(ag.memory)
        comp = await ag.run_dsh_compaction("light_sleep")
        ag.last_sleep_info = {"type": "light", "ts": int(time.time()), "archive": dst.name, "compacted": bool(comp.get("ok"))}
    else:
        rules = normal_sleep(ag.memory)
        ag.last_sleep_info = {"type": "normal", "ts": int(time.time()), "rules": len(rules)}
    return {"ok": True, "sleep": ag.last_sleep_info}


@app.post("/api/compact")
async def trigger_compact(_u=Depends(check_auth)):
    res = await engine.main_agent.run_dsh_compaction("manual")
    engine.wake.set()
    return res


@app.post("/api/evolve")
def trigger_evolve(req: EvolveReq, _u=Depends(check_auth)):
    if engine.status == "evolving" or engine.pending_evolve:
        return {"ok": False, "msg": "已经在自我进化中，请稍候"}
    engine.pending_evolve = {"intent": req.intent.strip(), "trigger": "manual"}
    engine.wake.set()
    return {"ok": True}


@app.post("/api/interact")
def post_interact(req: InteractReq, _u=Depends(check_auth)):
    info = engine.main_agent.receive_interaction(req.kind)
    if req.kind == "knock":
        engine.wake.set()
    return {"ok": True, **info}


@app.post("/api/drop_topic")
def post_drop_topic(req: DropTopicReq, _u=Depends(check_auth)):
    fruit = engine.main_agent.drop_topic_fruit(req.topic, label=req.label, emoji=req.emoji)
    engine.wake.set()
    return {"ok": True, "fruit": fruit, "affection": engine.main_agent.affection, "vitals": engine.main_agent.vitals.snapshot()}


@app.post("/api/feed")
def post_feed(req: FeedReq, _u=Depends(check_auth)):
    info = engine.main_agent.receive_feed(req.food)
    engine.wake.set()
    return {"ok": True, **info}


@app.post("/api/countdown")
def post_countdown(req: CountdownReq, _u=Depends(check_auth)):
    info = engine.main_agent.set_prairie_countdown(
        hours=req.hours, label=req.label, enabled=req.enabled, note=req.note
    )
    engine.wake.set()
    return {"ok": True, "prairie_countdown": info}


@app.get("/api/lab/files")
def get_lab_files():
    return {"files": engine.list_lab_files(48)}


@app.get("/api/lab/file/{filename}")
def get_lab_file(filename: str):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", filename) or filename.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid filename")
    lab_dir = (ROOT / "playground" / "dsh_lab").resolve()
    target = (lab_dir / filename).resolve()
    if target.parent != lab_dir or not target.is_file() or target.is_symlink():
        raise HTTPException(status_code=404, detail="Not found")
    ext = target.suffix.lower()
    img_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    text_exts = {".py", ".csv", ".md", ".txt", ".json"}
    if ext in img_types:
        if target.stat().st_size > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File too large")
        return FileResponse(
            target,
            media_type=img_types[ext],
            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "public, max-age=30"},
        )
    if ext in text_exts:
        raw = target.read_bytes()[:131072].decode("utf-8", errors="replace")
        return PlainTextResponse(
            raw,
            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "public, max-age=15"},
        )
    raise HTTPException(status_code=403, detail="Unsupported file type")
