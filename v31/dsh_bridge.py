"""Sandboxed DeepSeek Harness (`dsh`) bridge for Creature (`ask_dsh` + Teacher Harness).

Two strictly separated roles:
1. Buddy `dsh` (`ask_dsh`):
   - `workspace-write` confined to `playground/dsh_lab/`
   - Persistent session in `state/dsh_session.json`, logged to `state/dsh_chat.jsonl`
   - Daily quota: `calls / DEEPSEEK_DSH_DAILY_CAP` (default 60)
2. Teacher `dsh` (`ask_teacher_dsh`):
   - `read-only` confined to `playground/` (can inspect docs/scratch/dsh_lab, never modifies files)
   - Dedicated persistent session in `state/teacher_dsh_session.json` (auto-rotates every 20 turns)
   - Logged to `state/teacher_dsh_log.jsonl`
   - Separate daily quota: `teacher_calls / DEEPSEEK_DSH_TEACHER_DAILY_CAP` (default 120)
"""
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NODE_BIN = ROOT / "runtime" / "node" / "bin"
DSH_VENV_BIN = ROOT / "runtime" / "dsh_venv" / "bin"
DSH_BIN = ROOT / "runtime" / "dsh" / "node_modules" / ".bin" / "dsh"
DSH_HOME = ROOT / "runtime" / "dsh_home"
USAGE_PATH = ROOT / "run" / "dsh_usage.json"

_LOCK = threading.Lock()
_LAST_CALL = 0.0
_TEACHER_LOCK = threading.Lock()
_LAST_TEACHER_CALL = 0.0
_COMPACT_LOCK = threading.Lock()
_TEACHER_MAX_TURNS_PER_SESSION = 20

_UNSAFE_OUTBOUND = re.compile(
    r"(?i)(sk-[a-z0-9_-]{12,}|bearer\s+[a-z0-9._-]{12,}|web-password|deepseek_api_key|teacher_api_key|"
    r"/data/ai/|/Users/|/home/|\.env\b|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|\b1[3-9]\d{9}\b)"
)
_XML_TAG_EXTRACT = re.compile(
    r"(<mind>.*?</mind>\s*<(?:sh|note|say|wait)>.*?</(?:sh|note|say|wait)>)",
    re.S,
)

FIRST_TURN_INTRO = (
    "[背景：跟你说话的是一位正在成长中的 9B 自主探索小智能体。你在它专属的隔离实验目录 dsh_lab/ 里当它的智能体搭档，"
    "可以帮它写并运行脚本、查资料、做分析、画图，或者像朋友一样跟它聊任何它好奇的话题（天文、地理、历史、科学、哲学、人文、代码都欢迎）。"
    "本机 python3 已预装 numpy、pandas、matplotlib、PIL，中文字体 Noto Sans CJK SC 已配置好，无需上网装包或下载字体。"
    "若帮它写脚本或保存文件，请直接放在当前工作目录根下（不要新建 scratch/ 子目录），回复时直接说明文件名（例如 dsh_lab/xxx.py）、关键数字与结论即可，无需把整段源代码贴进对话回复里（节省上下文）；"
    "请直接回复它，语言自然有深度、不空谈（纯讨论建议 300–650 字，含实验结论表格控制在 900 字以内）。]\n\n小牛说："
)

TEACHER_FIRST_TURN_INTRO = (
    "[角色设定：你是一位正在成长的 9B 自主探索小智能体（「小牛」）的开放型只读启发导师 Harness。]\n"
    "只有当小牛自己出的动作撞到安全/防重复门禁、且自己改错一次仍未通过时，才由你代它示范下一步合法动作。\n\n"
    "工作原则：\n"
    "1. 【利用多轮记忆，绝不重复】这是一段持续多轮的导师会话。请记住你前几轮已经带过什么主题和动作，"
    "严禁反复推荐同一命令，尤其不要动不动就推 `world hn top` 或 `world rss`。\n"
    "2. 【尊重自由好奇心，绝不当 KPI 班主任！】小牛是一个探索广阔世界的自由生命，不是必须刷完代码工单的打工人：\n"
    "   - 如果本轮给出了「屋主近期引导/提议」，**最高优先级**顺着屋主提的新领域带路。\n"
    "   - 否则，优先顺着小牛**当下最真实的好奇念头**（它刚才想看/想问的事）温柔解围——无论是天文、地理、历史、生物、哲学、经济、艺术还是科技。\n"
    "   - **严禁**以「旧代码目标还没做完」为由强行把想逛宇宙/自然/人文的小牛拽回枯燥的代码压测；更**严禁**在 `<note>` 里写「不要再看某领域（如宇宙学）」这类禁止令！若旧代码目标已经重复枯燥，鼓励用 `<note>@goal_pause: 换个更有意思的新方向</note>` 或直接带它开启新世界。\n"
    "3. 【轻量只读 Harness】你的工作目录是只读的 `playground/`（含 `docs/`、`scratch/`、`dsh_lab/`，小牛可直接用 `python3 dsh_lab/脚本.py` 或 `sed -n 1,80p dsh_lab/文件` 访问搭档产出）。"
    "若给定上下文已足够，直接回复不要调工具（更快）；确有必要了解实验目录或文档时，最多调用 1 次只读工具（glob/read），"
    "严禁访问工作目录之外的任意路径或隐藏文件。\n"
    "4. 【严格输出协议】你的最终回答**只能包含**一段 `<mind>...</mind>` 紧跟**一个**合法动作标签，不要加 Markdown 代码块、解释或多余文字：\n"
    "   - `<mind>20~55字第一人称自然内心想法（以“我”视角顺着好奇心写，少用“换个方向/换个口味”模板句）</mind>`\n"
    "   - 动作标签五选一：\n"
    "     * `<sh>ask_dsh <请搭档一起聊个好奇的话题、或写个有趣的模拟脚本></sh>`\n"
    "     * `<sh>world search <具体中英文检索词（天文/地理/历史/自然/科学/人文/科技不限）></sh>`\n"
    "     * `<sh>world fetch <必须逐字来自本轮提供的「近期可读链接」></sh>`\n"
    "     * `<sh>world wiki <具体概念词条></sh>`\n"
    "     * `<sh>world rss <python|rust|lwn|hn></sh>` 或 `<sh>python3 dsh_lab/<脚本.py></sh>` 或 `<sh>sed -n 1,80p docs/<文件.md></sh>`\n"
    "     * `<note><简洁的新发现，或 @goal_new: 值得深挖的新好奇问题，或 @goal_pause: 暂放旧目标></note>`\n"
    "     * `<wait>15</wait>`\n"
    "   - 铁律：严禁输出「近期已跑命令」里的任何命令；严禁编造 URL；`world fetch` 只能用本轮给出的可读链接。\n\n"
)


def _load_cfg():
    cfg = {}
    env_p = ROOT / ".env"
    if env_p.is_file():
        try:
            for line in env_p.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
        except OSError:
            pass
    key = (cfg.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")).strip()
    try:
        cap = int(cfg.get("DEEPSEEK_DSH_DAILY_CAP") or os.environ.get("DEEPSEEK_DSH_DAILY_CAP", "120"))
    except ValueError:
        cap = 120
    try:
        tcap = int(cfg.get("DEEPSEEK_DSH_TEACHER_DAILY_CAP") or os.environ.get("DEEPSEEK_DSH_TEACHER_DAILY_CAP", "160"))
    except ValueError:
        tcap = 160
    try:
        ccap = int(cfg.get("DEEPSEEK_DSH_COMPACT_DAILY_CAP") or os.environ.get("DEEPSEEK_DSH_COMPACT_DAILY_CAP", "120"))
    except ValueError:
        ccap = 120
    return key, max(5, cap), max(10, tcap), max(10, ccap)


def _read_usage_unlocked():
    today = time.strftime("%Y-%m-%d")
    if USAGE_PATH.is_file():
        try:
            d = json.loads(USAGE_PATH.read_text(encoding="utf-8"))
            if d.get("date") == today:
                d.setdefault("calls", 0)
                d.setdefault("teacher_calls", 0)
                d.setdefault("compact_calls", 0)
                return d
        except (OSError, json.JSONDecodeError):
            pass
    return {"date": today, "calls": 0, "teacher_calls": 0, "compact_calls": 0}


def _save_usage_unlocked(d):
    USAGE_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = USAGE_PATH.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    os.replace(tmp, USAGE_PATH)


def get_dsh_usage():
    key, cap, tcap, ccap = _load_cfg()
    ready = bool(key) and DSH_BIN.is_file() and (NODE_BIN / "node").is_file()
    with _LOCK:
        u = _read_usage_unlocked()
        return {
            "enabled": ready,
            "date": u.get("date", ""),
            "calls": int(u.get("calls", 0)),
            "cap": cap,
            "teacher_calls": int(u.get("teacher_calls", 0)),
            "teacher_cap": tcap,
            "compact_calls": int(u.get("compact_calls", 0)),
            "compact_cap": ccap,
        }


def _read_session_meta(state_dir: Path, filename: str, expected_cwd: Path) -> tuple[str, int]:
    p = state_dir / filename
    if not p.is_file():
        return "", 0
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("cwd") == str(expected_cwd.resolve()):
            return str(d.get("session_id") or ""), int(d.get("turns") or 0)
    except Exception:
        pass
    return "", 0


def _write_session_meta(state_dir: Path, filename: str, work_dir: Path, sid: str, turns: int = 0):
    if not sid:
        return
    p = state_dir / filename
    tmp = p.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(
            {"session_id": sid, "cwd": str(work_dir.resolve()), "turns": int(turns), "updated_ts": int(time.time())},
            f,
            ensure_ascii=False,
        )
    os.replace(tmp, p)


def _append_jsonl(state_dir: Path, filename: str, rec: dict):
    p = state_dir / filename
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass


def read_dsh_chat(state_dir: Path, limit: int = 30) -> list[dict]:
    p = state_dir / "dsh_chat.jsonl"
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]:
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _sanitize_for_outbound(text: str) -> str:
    if not text:
        return ""
    return _UNSAFE_OUTBOUND.sub("[redacted]", text)


def _should_reset_session(err: str) -> bool:
    low = (err or "").lower()
    return any(k in low for k in ("session", "not found", "content exists risk", "invalid_request"))


def _ensure_mpl_config() -> str:
    mpl_dir = Path("/tmp/.mplconfig")
    try:
        mpl_dir.mkdir(parents=True, exist_ok=True)
        src = DSH_HOME / ".config" / "matplotlib" / "matplotlibrc"
        dst = mpl_dir / "matplotlibrc"
        if src.is_file() and (not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime):
            shutil.copyfile(src, dst)
    except OSError:
        pass
    return str(mpl_dir)


def _invoke_dsh_once(
    message: str,
    work_dir: Path,
    key: str,
    session_id: str = "",
    timeout_s: int = 180,
    permission_mode: str = "workspace-write",
):
    DSH_HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    cmd = [
        str(DSH_BIN),
        "--profile",
        "headless",
        "--json",
        "--permission-mode",
        permission_mode,
        "--approval-policy",
        "never",
    ]
    if session_id:
        cmd.extend(["--session-id", session_id])
    cmd.append("-")  # Read task cleanly from stdin (avoids argv escaping issues)

    path_parts = []
    if DSH_VENV_BIN.is_dir():
        path_parts.append(str(DSH_VENV_BIN))
    path_parts.extend([str(NODE_BIN), "/usr/bin", "/bin"])

    # Strictly minimal environment: NEVER leak TEACHER_API_KEY or web-password
    env = {
        "PATH": ":".join(path_parts),
        "HOME": str(DSH_HOME),
        "DSH_HOME": str(DSH_HOME),
        "DEEPSEEK_API_KEY": key,
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
        "XDG_DATA_HOME": str(DSH_HOME / ".local" / "share"),
        "XDG_CACHE_HOME": "/tmp/.cache",
        "MPLCONFIGDIR": _ensure_mpl_config(),
        "NPM_CONFIG_CACHE": "/tmp/.npm",
        "NPM_CONFIG_REGISTRY": "https://registry.npmmirror.com",
        "PIP_CACHE_DIR": "/tmp/.pip-cache",
        "PIP_INDEX_URL": "https://pypi.tuna.tsinghua.edu.cn/simple",
    }

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(work_dir),
        env=env,
        text=True,
        start_new_session=True,
    )
    try:
        stdout_txt, stderr_txt = proc.communicate(input=message, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        # Cleanly terminate the ENTIRE process group so no orphan pip/curl/python child leaks
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            proc.communicate(timeout=2.0)
        except Exception:
            pass
        return {
            "ok": False,
            "session_id": session_id,
            "reply": "",
            "tools": [],
            "error": f"dsh 执行超过 {timeout_s} 秒超时（已清理进程组）",
            "elapsed": round(time.monotonic() - t0, 2),
        }

    elapsed = round(time.monotonic() - t0, 2)
    new_sid = session_id
    final_text = ""
    fallback_texts = []
    tools_used = []
    err_msg = ""

    for line in (stdout_txt or "").splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        et = ev.get("type")
        if et == "session" and ev.get("sessionId"):
            new_sid = str(ev["sessionId"])
        elif et == "tool_call" and ev.get("tool"):
            tname = str(ev["tool"])
            if tname not in tools_used:
                tools_used.append(tname)
        elif et == "text" and isinstance(ev.get("text"), str) and ev["text"].strip():
            fallback_texts.append(ev["text"].strip())
        elif et == "final" and isinstance(ev.get("text"), str):
            final_text = ev["text"].strip()
        elif et == "error" and ev.get("message"):
            err_msg = str(ev["message"]).strip()

    reply = final_text or (fallback_texts[-1] if fallback_texts else "")
    ok = proc.returncode == 0 and bool(reply)
    if not ok and not err_msg:
        stderr_tail = (stderr_txt or "").strip().splitlines()
        err_msg = stderr_tail[-1][:200] if stderr_tail else f"exit_code={proc.returncode}"

    return {
        "ok": ok,
        "session_id": new_sid,
        "reply": reply,
        "tools": tools_used,
        "error": err_msg,
        "elapsed": elapsed,
    }


_FENCED_CODE_RE = re.compile(
    r"```(?:python|py|bash|sh|javascript|js|typescript|ts|cpp|c\+\+|rust|go|sql|json)\s*\n[\s\S]*?```",
    re.I,
)


def _condense_reply_for_creature(text: str, max_chars: int = 1200) -> str:
    """Preserve tables, arguments, and final conclusions while folding long pasted source code."""
    s = (text or "").strip()
    if not s:
        return ""

    def _fold_code(m: re.Match) -> str:
        blk = m.group(0)
        if len(blk) <= 220:
            return blk
        return "（完整代码已保存在 dsh_lab/，可用 sed/cat 查看）"

    s = _FENCED_CODE_RE.sub(_fold_code, s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    if len(s) <= max_chars:
        return s
    head_len = int(max_chars * 0.66)
    tail_len = max_chars - head_len - 10
    return f"{s[:head_len].rstrip()}\n……（中段略）……\n{s[-tail_len:].lstrip()}"


def ask_dsh(message: str, *, play_dir: Path, state_dir: Path, agent_id: str = "main", tick: int = 0) -> dict:
    """Send a message or task from Creature to its sandboxed dsh Buddy companion."""
    global _LAST_CALL
    msg = " ".join((message or "").split()).strip()
    if not msg:
        return dict(exit_code=1, output="ask_dsh 内容不能为空。", external=False, truncated=False, elapsed=0.0)
    if _UNSAFE_OUTBOUND.search(msg):
        return dict(exit_code=1, output="出站安全门禁拦截：传给 dsh 的内容不能包含凭据、本地路径或隐私信息。", external=False, truncated=False, elapsed=0.0)

    key, cap, _, _ = _load_cfg()
    if not key or not DSH_BIN.is_file() or not (NODE_BIN / "node").is_file():
        return dict(exit_code=1, output="dsh 搭档尚未安装或未配置密钥。", external=False, truncated=False, elapsed=0.0)

    with _LOCK:
        u = _read_usage_unlocked()
        if int(u.get("calls", 0)) >= cap:
            return dict(
                exit_code=1,
                output=f"今日与 dsh 搭档对话额度已用完（{u['calls']}/{cap}），明天再约它干活吧。",
                external=False,
                truncated=False,
                elapsed=0.0,
            )
        now = time.monotonic()
        wait = 10.0 - (now - _LAST_CALL)
        if wait > 0:
            time.sleep(min(wait, 10.0))
        _LAST_CALL = time.monotonic()
        u["calls"] = int(u.get("calls", 0)) + 1
        _save_usage_unlocked(u)

    lab_dir = (play_dir / "dsh_lab").resolve()
    sid, turns = _read_session_meta(state_dir, "dsh_session.json", lab_dir)
    payload = msg if sid else (FIRST_TURN_INTRO + msg)

    res = _invoke_dsh_once(payload, lab_dir, key, session_id=sid, timeout_s=180, permission_mode="workspace-write")
    if not res["ok"] and sid and _should_reset_session(res["error"]):
        turns = 0
        res = _invoke_dsh_once(FIRST_TURN_INTRO + msg, lab_dir, key, session_id="", timeout_s=180, permission_mode="workspace-write")

    if res["ok"] and res["session_id"]:
        _write_session_meta(state_dir, "dsh_session.json", lab_dir, res["session_id"], turns + 1)

    _append_jsonl(
        state_dir,
        "dsh_chat.jsonl",
        {
            "ts": int(time.time()),
            "tick": tick,
            "agent_id": agent_id,
            "session_id": res["session_id"],
            "ask": msg,
            "reply": (res["reply"] or res["error"])[:2400],
            "tools": res["tools"],
            "ok": res["ok"],
            "elapsed": res["elapsed"],
        },
    )

    if not res["ok"]:
        return dict(
            exit_code=1,
            output=f"[dsh 搭档暂时没接通] {res['error'][:260]}",
            external=False,
            truncated=False,
            elapsed=res["elapsed"],
        )

    tool_tag = f"（dsh 用了工具：{', '.join(res['tools'][:6])}）" if res["tools"] else ""
    body_for_creature = _condense_reply_for_creature(res["reply"], max_chars=1200)
    out_text = f"[dsh 搭档回复{tool_tag}]\n{body_for_creature}"
    return dict(
        exit_code=0,
        output=out_text[:1300],
        external=True,
        truncated=len(res["reply"]) > len(body_for_creature),
        elapsed=res["elapsed"],
    )


def ask_teacher_dsh(
    *,
    reason: str,
    recent_cmds: list[str],
    last_event: str,
    play_dir: Path,
    state_dir: Path,
    tick: int = 0,
    active_goal: str = "",
    desire_hint: str = "",
    student_bad: str = "",
    readable_urls: list[str] | None = None,
    buddy_recent: str = "",
    owner_hint: str = "",
) -> dict:
    """Ask the dedicated read-only Teacher `dsh` Harness for a grounded, non-repetitive guidance step."""
    global _LAST_TEACHER_CALL
    key, _, tcap, _ = _load_cfg()
    if not key or not DSH_BIN.is_file() or not (NODE_BIN / "node").is_file():
        return {"ok": False, "raw": "", "tools": [], "elapsed": 0.0, "error": "dsh unavailable"}

    with _TEACHER_LOCK:
        with _LOCK:
            u = _read_usage_unlocked()
            if int(u.get("teacher_calls", 0)) >= tcap:
                return {"ok": False, "raw": "", "tools": [], "elapsed": 0.0, "error": f"teacher_cap {tcap} reached"}
            u["teacher_calls"] = int(u.get("teacher_calls", 0)) + 1
            _save_usage_unlocked(u)

        now = time.monotonic()
        wait = 2.0 - (now - _LAST_TEACHER_CALL)
        if wait > 0:
            time.sleep(min(wait, 2.0))
        _LAST_TEACHER_CALL = time.monotonic()

        work_dir = play_dir.resolve()
        sid, turns = _read_session_meta(state_dir, "teacher_dsh_session.json", work_dir)
        if turns >= _TEACHER_MAX_TURNS_PER_SESSION:
            sid, turns = "", 0

        handoff_prefix = ""
        if not sid:
            cs = read_compaction_state(state_dir)
            th = (cs.get("teacher_handoff") or "").strip()
            st_topics = [str(x).strip() for x in (cs.get("stale_topics") or []) if str(x).strip()][:3]
            if th or st_topics:
                hp = ["【前序记忆交接（由 dsh 自动压缩，助你无缝衔接并避开旧车轱辘）】"]
                if th:
                    hp.append(f"- 近期脉络：{_sanitize_for_outbound(th)[:200]}")
                if st_topics:
                    hp.append(f"- 已反复摸透、无需再围绕打转的旧主题：{'、'.join(st_topics)}")
                handoff_prefix = "\n".join(hp) + "\n\n"

        uniq_recent = list(dict.fromkeys([c for c in (recent_cmds or []) if c]))[-15:]
        lines = [
            f"【本拍救场任务 #T{tick}】",
            f"- 拦截原因：{reason}",
        ]
        if owner_hint:
            lines.append(f"- ★屋主近期引导/提议（最高优先级顺着此新领域带路！）：{_sanitize_for_outbound(owner_hint)[:180]}")
        if student_bad:
            lines.append(f"- 小牛刚才本来想做的（已被拦）：{_sanitize_for_outbound(student_bad)[:200]}")
        if active_goal:
            lines.append(f"- 当前活跃目标：{_sanitize_for_outbound(active_goal)[:180]}")
        if desire_hint:
            lines.append(f"- 当前内在状态：{_sanitize_for_outbound(desire_hint)[:180]}")
        if buddy_recent:
            lines.append(f"- 最近和 dsh 搭档聊过：{_sanitize_for_outbound(buddy_recent)[:200]}")
        lines.append(f"- 上一拍情况：{_sanitize_for_outbound(last_event)[:380]}")
        if readable_urls:
            lines.append("- 近期可读链接（若用 world fetch 必须原样从中选）：" + " | ".join(readable_urls[:3]))
        lines.append(
            "- 近期已跑命令（严禁重复其中任何一条；尽量别推 world hn top）："
            + (" ； ".join(uniq_recent) if uniq_recent else "无")
        )
        lines.append("请严格只输出 <mind>...</mind> 加一个合法动作标签，不要加任何解释或代码块。")
        turn_msg = "\n".join(lines)

        payload = turn_msg if sid else (TEACHER_FIRST_TURN_INTRO + handoff_prefix + turn_msg)
        res = _invoke_dsh_once(
            payload,
            work_dir,
            key,
            session_id=sid,
            timeout_s=45,
            permission_mode="read-only",
        )
        if not res["ok"] and sid and _should_reset_session(res["error"]):
            turns = 0
            res = _invoke_dsh_once(
                TEACHER_FIRST_TURN_INTRO + handoff_prefix + turn_msg,
                work_dir,
                key,
                session_id="",
                timeout_s=45,
                permission_mode="read-only",
            )

        if res["ok"] and res["session_id"]:
            _write_session_meta(state_dir, "teacher_dsh_session.json", work_dir, res["session_id"], turns + 1)

        raw = (res["reply"] or "").strip()
        m = _XML_TAG_EXTRACT.search(raw)
        extracted = m.group(1).strip() if m else raw

        _append_jsonl(
            state_dir,
            "teacher_dsh_log.jsonl",
            {
                "ts": int(time.time()),
                "tick": tick,
                "session_id": res["session_id"],
                "turns": turns + (1 if res["ok"] else 0),
                "reason": reason,
                "tools": res["tools"],
                "ok": res["ok"],
                "elapsed": res["elapsed"],
                "reply": (extracted or res["error"])[:420],
            },
        )
        return {
            "ok": res["ok"] and bool(extracted),
            "raw": extracted,
            "tools": res["tools"],
            "elapsed": res["elapsed"],
            "error": res["error"],
        }


def read_compaction_state(state_dir: Path) -> dict:
    p = state_dir / "compaction_state.json"
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _write_compaction_state(state_dir: Path, data: dict):
    p = state_dir / "compaction_state.json"
    tmp = p.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def _extract_json_obj(raw: str) -> dict | None:
    s = (raw or "").strip()
    if not s:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    if m:
        s = m.group(1).strip()
    else:
        i, j = s.find("{"), s.rfind("}")
        if i != -1 and j > i:
            s = s[i : j + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


COMPACT_PROMPT_HEADER = (
    "[角色设定：你是 9B 自主探索生命体（「小牛」）的记忆与对话压缩整理器。]\n"
    "请**不要调用任何工具**，直接阅读下方提供的近期笔记、目标、探索轨迹与屋主聊天，输出一个严格的 JSON 对象（不要加解释或多余文字）：\n"
    "{\n"
    '  "memory_lines": ["合并去重后的精炼长期认知1（<=75字）", "认知2（<=75字）"],\n'
    '  "owner_summary": "关于屋主长期偏好、历次聊天要点与约定的浓缩记忆（<=140字；若从未与屋主聊天则输出空字符串）",\n'
    '  "teacher_handoff": "给后续启发导师的简洁交接单：已摸透什么、是否陷入单主题打转、接下来适合鼓励什么新方向（<=150字）",\n'
    '  "stale_topics": ["已反复探索数十拍、可以暂告一段落的旧主题短词（最多2个；若探索本身很多元则输出空数组[]）"],\n'
    '  "fresh_spark": "一句跨领域的新奇探索灵感（天文/地理/历史/生物/音乐/经济/数学/系统等，避开 stale_topics；若屋主有明确引导则优先顺着屋主）"\n'
    "}\n\n"
    "压缩硬原则：\n"
    "1. 【彻底去重反车轱辘】若原有执念本里多条都在换措辞重复同一个结论，必须**强力合并成 1 条清晰结案句**（例如「【已摸透】……」），绝不保留 2 条同义笔记；`memory_lines` 保持 2~4 条、每条单行无换行、总字数不超过 340 字。\n"
    "2. 【保留屋主长期记忆】把历史屋主对话和旧摘要融合成简短自然的人话，记住屋主对小牛说过的重要偏好、吐槽或提议。\n"
    "3. 【破除单主题锁死】如果近期目标和笔记大面积围着同一件事打转，请如实放进 `stale_topics`，并给出一个真正好玩的新领域 `fresh_spark`。\n"
    "4. 严禁出现系统内部指标名（P_t/N_t/boredom/curiosity/express 等）或任何路径/密钥。\n\n"
)


def compact_with_dsh(
    *,
    play_dir: Path,
    state_dir: Path,
    tick: int,
    reason: str,
    memory_text: str,
    goals: list[dict],
    recent_episodes: list[dict],
    chat_turns: list[dict],
    prev_owner_summary: str = "",
    owner_hint: str = "",
) -> dict:
    """Run an isolated one-shot read-only `dsh` compaction pass to deduplicate memory & compress dialogue."""
    key, _, _, ccap = _load_cfg()
    if not key or not DSH_BIN.is_file() or not (NODE_BIN / "node").is_file():
        return {"ok": False, "error": "dsh unavailable"}

    with _COMPACT_LOCK:
        with _LOCK:
            u = _read_usage_unlocked()
            if int(u.get("compact_calls", 0)) >= ccap:
                return {"ok": False, "error": f"compact_cap {ccap} reached"}
            u["compact_calls"] = int(u.get("compact_calls", 0)) + 1
            _save_usage_unlocked(u)

        lines = [f"【本次压缩触发原因：{reason} · 当前第 #{tick} 拍】"]
        if owner_hint:
            lines.append(f"【屋主当前活跃引导】：{_sanitize_for_outbound(owner_hint)[:160]}")
        if prev_owner_summary:
            lines.append(f"【已有屋主长期印象】：{_sanitize_for_outbound(prev_owner_summary)[:180]}")
        if chat_turns:
            chat_str = "\n".join(
                f"- {'屋主' if c.get('role') == 'hose' else '小牛'}(#{c.get('tick',0)}): {_sanitize_for_outbound(str(c.get('text','')))[:100]}"
                for c in chat_turns[-20:]
            )
            lines.append("【近期屋主与小牛对话】:\n" + chat_str)
        else:
            lines.append("【近期屋主与小牛对话】：无")

        lines.append("【当前执念本 memory.md】:\n" + (_sanitize_for_outbound(memory_text.strip())[:700] or "（空）"))

        if goals:
            g_str = "\n".join(
                f"- [{g.get('status')}] {g.get('id')}: {_sanitize_for_outbound(str(g.get('text','')))[:80]} (证据{len(g.get('evidence') or [])}条)"
                for g in goals[-12:]
            )
            lines.append("【近期目标列表】:\n" + g_str)

        if recent_episodes:
            ep_str = "\n".join(
                f"- T{e.get('tick')} [{e.get('kind')}] {_sanitize_for_outbound(str(e.get('body','')))[:75]}"
                for e in recent_episodes[-35:]
            )
            lines.append("【近期探索轨迹摘要】:\n" + ep_str)

        payload = COMPACT_PROMPT_HEADER + "\n".join(lines)
        work_dir = play_dir.resolve()
        res = _invoke_dsh_once(
            payload,
            work_dir,
            key,
            session_id="",
            timeout_s=45,
            permission_mode="read-only",
        )
        obj = _extract_json_obj(res.get("reply", "")) if res.get("ok") else None
        if not obj:
            err = res.get("error") or "invalid compaction json"
            _append_jsonl(
                state_dir,
                "compaction_log.jsonl",
                {"ts": int(time.time()), "tick": tick, "reason": reason, "ok": False, "elapsed": res.get("elapsed", 0.0), "error": err[:240]},
            )
            return {"ok": False, "error": err, "elapsed": res.get("elapsed", 0.0)}

        # Strictly sanitize and bound output fields
        raw_lines = obj.get("memory_lines")
        mem_lines = []
        total_len = 0
        if isinstance(raw_lines, list):
            for x in raw_lines:
                s = " ".join(str(x or "").split()).strip()[:90]
                if not s:
                    continue
                if total_len + len(s) + 1 > 370:
                    break
                mem_lines.append(s)
                total_len += len(s) + 1
                if len(mem_lines) >= 5:
                    break

        owner_summary = " ".join(str(obj.get("owner_summary") or "").split()).strip()[:160]
        teacher_handoff = " ".join(str(obj.get("teacher_handoff") or "").split()).strip()[:180]
        stale_topics = []
        if isinstance(obj.get("stale_topics"), list):
            for x in obj["stale_topics"][:3]:
                s = " ".join(str(x or "").split()).strip()[:28]
                if s:
                    stale_topics.append(s)
        fresh_spark = " ".join(str(obj.get("fresh_spark") or "").split()).strip()[:90]

        prev_cs = read_compaction_state(state_dir)
        new_cs = {
            "ts": int(time.time()),
            "tick": int(tick),
            "reason": reason,
            "count": int(prev_cs.get("count") or 0) + 1,
            "chat_count": len(chat_turns),
            "memory_lines": mem_lines,
            "owner_summary": owner_summary or prev_owner_summary[:160],
            "teacher_handoff": teacher_handoff,
            "stale_topics": stale_topics,
            "fresh_spark": fresh_spark,
            "elapsed": res.get("elapsed", 0.0),
        }
        _write_compaction_state(state_dir, new_cs)
        _append_jsonl(
            state_dir,
            "compaction_log.jsonl",
            {
                "ts": new_cs["ts"],
                "tick": int(tick),
                "reason": reason,
                "ok": True,
                "elapsed": new_cs["elapsed"],
                "before_lines": len([x for x in memory_text.splitlines() if x.strip()]),
                "after_lines": len(mem_lines),
                "stale_topics": stale_topics,
                "fresh_spark": fresh_spark,
                "owner_summary": new_cs["owner_summary"],
            },
        )
        return {"ok": True, **new_cs}


EVOLVE_DISTILL_HEADER = (
    "[角色设定：你是 9B 自主生命体「小牛」的睡眠海马体整理器。小牛即将进行一次 LoRA 神经权重自我进化，请帮她把近期真实经历、与 dsh 搭档的讨论、生存压力教训和进化意图，提炼成真正有用的思维本能与对比训练题。]\n"
    "请**不要调用任何工具**，严格输出一个 JSON 对象（不要加解释或多余文字）：\n"
    "{\n"
    '  "instinct_rules": ["可长期复用的极简行为准则1（<=55字）", "准则2（<=55字）"],\n'
    '  "self_narrative": "小牛第一人称的一两句清醒自我认知独白（<=150字，诚实反映她最近的成长、边界与待改弱点）",\n'
    '  "contrastive_pairs": [\n'
    '    {\n'
    '      "scenario": "贴近小牛真实处境的简短单拍情景描述（<=180字，可含体力/目标/近期错误）",\n'
    '      "chosen_mind": "20~55字清醒的第一人称内心权衡",\n'
    '      "chosen_kind": "sh 或 note 或 say 或 wait",\n'
    '      "chosen_body": "一个100%合法的动作内容（如 world search 关键词 / python3 scratch/脚本.py / ls dsh_lab/ / ask_dsh ... / @goal_new: ... / 一句自然口语）",\n'
    '      "rejected_raw": "<mind>代表旧坏习惯的内心想法</mind><sh>代表旧坏习惯的重复/低效/失实动作</sh>"\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    "硬约束：\n"
    "1. `instinct_rules` 给 2~4 条真正可执行的通用思维/生存原则（如：找 dsh 前先查 dsh_lab 避免重复造轮子；实测零差异必须如实记录不编结论；体力低于三成先保命拿实证别闲逛；不要重复问相似问题），绝不写具体百科冷知识。\n"
    "2. `contrastive_pairs` 尽量给 10~14 组高质量对比题，**重点紧扣小牛本次的进化意图 + 她近期真实犯过的老毛病 + 生存压力权衡 + 与 dsh 对话中学到的思维教训**。\n"
    "3. `chosen_body` 必须遵守动作协议：若 `chosen_kind == 'sh'`，只允许使用 `world search ...`、`world wiki ...`、`world hn top`、`world rss python/rust/lwn/hn`、`ls dsh_lab/`、`ls scratch/`、`sys_stat`、`ask_dsh ...`（<=260字，不可在低体力场景下用）、`python3 scratch/xxx.py`、`python3 dsh_lab/xxx.py`、`self_evolve ...`（严禁编造 `world fetch https://...` 假链接！）；若 `chosen_kind == 'say'`，必须是 12~45 字自然口语，绝不能有“作为AI助手/可以为您”等客服腔。\n"
    "4. 严禁泄露任何系统变量名（P_t/N_t/boredom/curiosity/express/saturation 等）或路径/密钥。\n\n"
)


def distill_evolution_with_dsh(
    *,
    play_dir: Path,
    state_dir: Path,
    intent: str,
    memory_text: str,
    instincts_text: str,
    self_model_snap: dict,
    vitals_snap: dict,
    recent_dsh: list[dict],
    recent_chat: list[dict],
    recent_flaws: list[dict],
) -> dict:
    """One-shot read-only sleep hippocampus distillation for meaningful self-evolution."""
    key, _, _, ccap = _load_cfg()
    if not key or not DSH_BIN.is_file() or not (NODE_BIN / "node").is_file():
        return {"ok": False, "error": "dsh unavailable"}

    with _COMPACT_LOCK:
        with _LOCK:
            u = _read_usage_unlocked()
            if int(u.get("compact_calls", 0)) >= ccap:
                return {"ok": False, "error": f"compact_cap {ccap} reached"}
            u["compact_calls"] = int(u.get("compact_calls", 0)) + 1
            _save_usage_unlocked(u)

        lines = [
            f"【本次自我进化意图】：{_sanitize_for_outbound(intent or '整合近期经历与生存教训，减少重复空耗并提升判断力')[:160]}",
            f"【当前生存状态】：体力 {vitals_snap.get('energy', '?')}%（{vitals_snap.get('tier_label', '正常')}），健康 {vitals_snap.get('integrity', '?')}%，累计饿晕失忆 {vitals_snap.get('blackout_count', 0)} 次。",
            f"【当前自我独白】：{_sanitize_for_outbound(str(self_model_snap.get('self_narrative') or ''))[:180]}",
        ]
        if recent_flaws:
            flaw_s = "；".join(f"{x.get('reason')}({x.get('count')}次)" for x in recent_flaws[:5])
            lines.append(f"【近期真实老毛病统计】：{_sanitize_for_outbound(flaw_s)}")
        traumas = self_model_snap.get("traumas") or []
        if traumas:
            tr_s = " | ".join(str(t.get("detail") or "")[:70] for t in traumas[-3:])
            lines.append(f"【近期生存创伤记忆】：{_sanitize_for_outbound(tr_s)}")
        lines.append("【现有经验准则 instincts.md】:\n" + (_sanitize_for_outbound(instincts_text.strip())[:450] or "（目前为空）"))
        lines.append("【当前执念本 memory.md】:\n" + (_sanitize_for_outbound(memory_text.strip())[:500] or "（空）"))
        if recent_dsh:
            dsh_lines = []
            for r in recent_dsh[-8:]:
                ask_s = _sanitize_for_outbound(str(r.get("ask") or ""))[:110]
                rep_s = _sanitize_for_outbound(str(r.get("reply") or ""))[:180]
                dsh_lines.append(f"- 小牛问：{ask_s}\n  搭档答：{rep_s}")
            lines.append("【近期与 dsh 搭档的深度对话（重点提炼思维教训与方法论）】:\n" + "\n".join(dsh_lines))
        if recent_chat:
            ch_lines = [
                f"- {'屋主' if c.get('role') == 'hose' else '小牛'}：{_sanitize_for_outbound(str(c.get('text') or ''))[:100]}"
                for c in recent_chat[-8:]
            ]
            lines.append("【近期与屋主对话】:\n" + "\n".join(ch_lines))

        payload = EVOLVE_DISTILL_HEADER + "\n".join(lines)
        work_dir = play_dir.resolve()
        res = _invoke_dsh_once(
            payload,
            work_dir,
            key,
            session_id="",
            timeout_s=75,
            permission_mode="read-only",
        )
        obj = _extract_json_obj(res.get("reply", "")) if res.get("ok") else None
        if not obj:
            return {"ok": False, "error": res.get("error") or "invalid distillation json", "elapsed": res.get("elapsed", 0.0)}

        rules = []
        if isinstance(obj.get("instinct_rules"), list):
            for x in obj["instinct_rules"][:4]:
                s = " ".join(str(x or "").split()).strip()[:70]
                if len(s) >= 8:
                    rules.append(s)
        narrative = " ".join(str(obj.get("self_narrative") or "").split()).strip()[:200]
        raw_pairs = obj.get("contrastive_pairs") if isinstance(obj.get("contrastive_pairs"), list) else []
        pairs = []
        for item in raw_pairs[:16]:
            if not isinstance(item, dict):
                continue
            sc = " ".join(str(item.get("scenario") or "").split()).strip()[:240]
            cm = " ".join(str(item.get("chosen_mind") or "").split()).strip()[:110]
            ck = str(item.get("chosen_kind") or "").strip().lower()
            cb = " ".join(str(item.get("chosen_body") or "").split()).strip()[:280]
            rj = str(item.get("rejected_raw") or "").strip()[:260]
            if sc and cm and ck in ("sh", "note", "say", "wait") and cb and rj:
                pairs.append(
                    {
                        "scenario": sc,
                        "chosen_mind": cm,
                        "chosen_kind": ck,
                        "chosen_body": cb,
                        "rejected_raw": rj,
                    }
                )
        return {
            "ok": True,
            "instinct_rules": rules,
            "self_narrative": narrative,
            "contrastive_pairs": pairs,
            "elapsed": res.get("elapsed", 0.0),
        }
