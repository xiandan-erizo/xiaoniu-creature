"""v4.1 Hippocampal Autonomous Self-Evolution (`v31/self_evolve.py`).

Upgrades naive diary-replay LoRA fine-tuning into genuine cognitive consolidation:
1. Acquires exclusive `run/gpu.lock` (console stays online serving live progress).
2. Runs **Sleep Hippocampus Distillation** (`distill_evolution_with_dsh`):
   - Synthesizes reusable `instinct_rules` (for `state/instincts.md`), updated
     `self_narrative` (for `state/self_model.json`), and strictly validated
     `(scenario, chosen, rejected)` contrastive pairs targeting the creature's
     stated `intent`, recent flaws, survival traumas, and `dsh_chat.jsonl`!
3. Harvests clean, high-signal 9B-era lived experiences:
   - Purges legacy 0.8B DAgger/DPO rows (`ts < v4_9b` creation time)
   - Includes `ask_dsh` episodes & `dsh_chat.jsonl` takeaways (previously ignored!)
   - Caps raw `world search/fetch` self-episodes (<= 24) so they never erode D2
   - Upweights curated hippocampal contrastive pairs & survival/goal breakthroughs
4. Anchors with strong balanced `layer4` (40/quadrant -> locks D2 & D5), `v314_alive`
   (desire + self-awareness + survival), `dsh`, `desire`, `user`, and OpenViking LM replay.
5. Runs fast, gentle surgical LoRA SFT (~85 steps, `lr=1.8e-5`, ~9 min on V100) +
   targeted contrastive DPO (hippocampal + clean 9B online pairs).
6. Verifies via multi-stage anti-lobotomy + alive gate:
   - Fast gate (`fast_gate_50`) + `desire_smoke (6)` + **`alive_smoke (10)`**
   - Full frozen 200-probe benchmark (`eval_suite_200.jsonl`)
7. On PASS: atomically promotes `checkpoints/gen_NNN -> checkpoints/active`, commits
   new `instincts.md` rules and `self_narrative`, and records full audit metadata!
"""
import argparse
import fcntl
import gc
import json
import math
import os
import sys
import random
import re
import shutil
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

def format_action(a):
    return f"<mind>{a[0]}</mind><{a[1]}>{a[2]}</{a[1]}>"
from .alive_eval import eval_alive_smoke
from .benchmark import DIR as EVAL_DIR, freeze as freeze_benchmark
from .dsh_bridge import distill_evolution_with_dsh, read_dsh_chat
from .fixtures import frame
from .model_loader import (
    get_adapter_state_cpu,
    is_lora_ckpt,
    load_for_lora_training,
    preferred_dtype,
    resolve_reference_model,
    save_lora_ckpt,
)
from .protocol import ASSIST, NL, TOY, action, no_metric_leak, say
from .self_model import SelfModel
from .train_v312_desire import (
    encode_pair,
    eval_desire_smoke,
    load_lm_replay,
    make_interleaved_batches,
    mean_completion_logp,
    pad_batch,
    save_ckpt,
)
from .vitality import VitalityState
from .wise_v311 import atomic_activate, eval_fast_gate, score_summary

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
STATUS_FILE = ROOT / "run" / "evolve_status.json"
HISTORY_FILE = ROOT / "state" / "evolution_history.jsonl"
ENV = {
    **os.environ,
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def set_status(stage: str, detail: str = "", **extra):
    payload = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": stage,
        "detail": detail,
        **extra,
    }
    STATUS_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False) + NL, encoding="utf-8")
    os.replace(tmp, STATUS_FILE)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def next_generation_num() -> int:
    mx = 0
    for p in (ROOT / "checkpoints").glob("gen_*"):
        m = re.fullmatch(r"gen_(\d+)", p.name)
        if m:
            mx = max(mx, int(m.group(1)))
    if HISTORY_FILE.exists():
        for line in HISTORY_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                mx = max(mx, int(json.loads(line).get("generation", 0)))
            except Exception:
                pass
    return mx + 1


def _era_9b_floor_ts() -> float:
    """Ignore legacy 0.8B DAgger/DPO records created before v4_9b existed."""
    for name in ("v4_9b", "v4_1_alive"):
        p = ROOT / "checkpoints" / name
        if p.exists():
            try:
                return float(p.stat().st_mtime)
            except OSError:
                pass
    return 1796234000.0


def _merge_instincts(existing: str, new_rules: list[str], max_rules: int = 8) -> list[str]:
    def _norm(s: str) -> str:
        return re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", (s or "").casefold())

    def _sim(a: str, b: str) -> float:
        na, nb = _norm(a), _norm(b)
        if not na or not nb:
            return 0.0
        sa = {na[i : i + 2] for i in range(max(1, len(na) - 1))}
        sb = {nb[i : i + 2] for i in range(max(1, len(nb) - 1))}
        return len(sa & sb) / max(1, len(sa | sb))

    merged: list[str] = []
    for raw in [l.strip("-•* 0123456789.、").strip() for l in (existing or "").splitlines() if l.strip()] + list(new_rules or []):
        clean = " ".join(raw.split()).strip()[:75]
        if len(clean) < 8 or not no_metric_leak(clean) or ASSIST.search(clean) or TOY.search(clean):
            continue
        if any(_sim(clean, prev) >= 0.42 for prev in merged):
            continue
        merged.append(clean)
    return merged[-max_rules:]


def harvest_lived_experience(tok, intent: str, seed: int, hippo: dict):
    """Collect high-signal 9B lived experiences, dsh dialogues, survival lessons, and hippocampal pairs."""
    rng = random.Random(seed)
    banned_cmds = {"ls docs/", "find docs/ -maxdepth 3", "ls scratch/", "ls"}
    hippo_sft_pairs = []
    hippo_dpo_pairs = []
    self_pairs = []
    lived_lm_chunks = []
    dpo_pairs = []
    stats = {
        "hippo_sft": 0,
        "hippo_dpo": 0,
        "hippo_rules": len(hippo.get("instinct_rules") or []),
        "self_episodes": 0,
        "self_dsh_episodes": 0,
        "dagger_clean": 0,
        "lived_lm": 0,
        "dpo_clean": 0,
    }

    # 0. Validated Hippocampal Contrastive Pairs (highest signal: directly target intent + flaws + survival!)
    for item in (hippo.get("contrastive_pairs") or []):
        sc = item.get("scenario", "")
        cm = item.get("chosen_mind", "")
        ck = item.get("chosen_kind", "")
        cb = item.get("chosen_body", "")
        rj = item.get("rejected_raw", "")
        if not (sc and cm and ck and cb):
            continue
        # Block hallucinated fetch URLs in synthesized pairs unless URL literally appears in scenario
        if ck == "sh" and cb.startswith("world fetch "):
            u = cb[len("world fetch "):].strip()
            if u not in sc:
                continue
        comp = format_action((cm, ck, cb))
        if not action(comp) or TOY.search(comp) or not no_metric_leak(comp) or ASSIST.search(comp):
            continue
        if ck == "say" and not say(cb):
            continue
        pr = frame(sc)
        ec = encode_pair(tok, pr, comp, max_len=900)
        if ec is not None:
            hippo_sft_pairs.append(ec)
            stats["hippo_sft"] += 1
            if rj and len(rj) <= 260:
                er = encode_pair(tok, pr, rj.strip(), max_len=900)
                if er is not None:
                    hippo_dpo_pairs.append((ec, er))
                    stats["hippo_dpo"] += 1

    # 1. Consolidate instincts, self_narrative, memory.md, goals.json, and dsh_chat takeaways into lived LM
    state_dir = ROOT / "state"
    mem_txt = (state_dir / "memory.md").read_text(encoding="utf-8", errors="replace").strip() if (state_dir / "memory.md").exists() else ""
    inst_txt = (state_dir / "instincts.md").read_text(encoding="utf-8", errors="replace").strip() if (state_dir / "instincts.md").exists() else ""
    goals_list = []
    if (state_dir / "goals.json").exists():
        try:
            goals_list = json.loads((state_dir / "goals.json").read_text(encoding="utf-8"))
        except Exception:
            goals_list = []

    lived_doc_parts = []
    if intent:
        lived_doc_parts.append(f"# 我的进化目标\n{intent}")
    if hippo.get("self_narrative"):
        lived_doc_parts.append(f"# 我的自我认知\n{hippo['self_narrative']}")
    merged_rules = _merge_instincts(inst_txt, hippo.get("instinct_rules") or [])
    if merged_rules:
        lived_doc_parts.append("# 我的行为经验准则\n" + "\n".join(f"- {r}" for r in merged_rules))
    if mem_txt:
        lived_doc_parts.append(f"# 我的亲身笔记与发现\n{mem_txt}")
    for g in goals_list[-6:]:
        ev_texts = [str(e.get("provenance", ""))[:160] for e in (g.get("evidence") or [])[:3]]
        lived_doc_parts.append(f"# 我的研究目标（{g.get('status')}）：{g.get('text')}\n" + "\n".join(ev_texts))

    # Include recent dsh_chat.jsonl insights!
    dsh_turns = read_dsh_chat(state_dir, limit=12)
    for dt in dsh_turns[-8:]:
        if dt.get("ok") and dt.get("reply"):
            ask_s = str(dt.get("ask") or "")[:140]
            rep_s = str(dt.get("reply") or "")[:360]
            if no_metric_leak(ask_s) and no_metric_leak(rep_s):
                lived_doc_parts.append(f"# 我与 dsh 搭档的讨论\n我问：{ask_s}\n收获：{rep_s}")

    # 2. Mine balanced high-value lived episodes from state/episodes.jsonl (including ask_dsh, capping web spam!)
    ep_path = state_dir / "episodes.jsonl"
    web_eps, dsh_eps, other_eps = [], [], []
    if ep_path.exists():
        rows = []
        for line in ep_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        for idx, r in enumerate(rows):
            if r.get("reject_reason") or r.get("source") == "fallback":
                continue
            kind = r.get("kind", "")
            body = (r.get("body") or "").strip()
            mind = (r.get("mind") or "").strip()
            out_txt = (r.get("output") or "").strip()
            if not mind or not body:
                continue
            if kind == "sh" and (body in banned_cmds or body.startswith("self_evolve") or ".pdf" in body.lower()):
                continue
            comp = format_action((mind, kind, body))
            if not action(comp) or TOY.search(comp) or not no_metric_leak(comp) or ASSIST.search(comp):
                continue
            if kind == "say" and not say(body):
                continue
            N_t = float((r.get("drives") or {}).get("N_t", 0.0))
            is_dsh = kind == "sh" and r.get("exit_code") == 0 and body.startswith("ask_dsh ") and N_t >= 0.30
            is_py = kind == "sh" and r.get("exit_code") == 0 and body.startswith(("python3 ", "pytest"))
            is_web = kind == "sh" and r.get("exit_code") == 0 and body.startswith("world ") and N_t >= 0.42
            is_note = kind == "note" and r.get("exit_code") == 0 and len(body) >= 12
            is_say = kind == "say" and len(body) >= 8
            if not (is_dsh or is_py or is_web or is_note or is_say):
                continue
            prev_ev = "工作区探索中。"
            if idx > 0:
                pr = rows[idx - 1]
                prev_ev = f"执行 `{pr.get('body','')}`（退出码 {pr.get('exit_code',0)}）：{(pr.get('output') or '')[:260]}"
            prompt = frame(f"当前体感：局部兴趣高，整体探索欲旺盛，情绪清醒。\n上一拍情况：{prev_ev}")
            enc = encode_pair(tok, prompt, comp, max_len=900)
            if enc is None:
                continue
            if is_dsh:
                dsh_eps.append(enc)
            elif is_web:
                web_eps.append(enc)
            else:
                other_eps.append(enc)

    # Cap web_eps <= 24 so raw web search loops NEVER drown out D2 anti-repetition!
    rng.shuffle(web_eps)
    rng.shuffle(dsh_eps)
    rng.shuffle(other_eps)
    kept_eps = dsh_eps[:22] + other_eps[:26] + web_eps[:24]
    self_pairs.extend(kept_eps)
    stats["self_episodes"] = len(kept_eps)
    stats["self_dsh_episodes"] = min(len(dsh_eps), 22)

    if lived_doc_parts:
        full_lived = "\n\n".join(lived_doc_parts)
        ids = tok.encode(full_lived, add_special_tokens=False)
        for off in range(0, len(ids), 256):
            seg = ids[off : off + 256]
            if len(seg) >= 48:
                lived_lm_chunks.append((seg, seg[:]))
        stats["lived_lm"] = len(lived_lm_chunks)

    # 3. Clean 9B-era online teacher demonstrations (purge legacy 0.8B rows!)
    floor_ts = _era_9b_floor_ts()
    dag_p = state_dir / "dagger_pool.jsonl"
    if dag_p.exists():
        seen_d = set()
        dag_rows = []
        for line in dag_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if float(r.get("ts") or 0) < floor_ts:
                continue
            comp = r.get("completion", "")
            a = action(comp)
            if not a or TOY.search(comp) or not no_metric_leak(comp) or ASSIST.search(comp):
                continue
            _, k, b = a
            if k == "sh" and (b.strip() in banned_cmds or b.strip().startswith("self_evolve") or ".pdf" in b.lower()):
                continue
            norm = format_action(a)
            sig = (k, b[:40])
            if sig in seen_d:
                continue
            seen_d.add(sig)
            enc = encode_pair(tok, r["prompt"], norm, max_len=900)
            if enc is not None:
                dag_rows.append(enc)
        rng.shuffle(dag_rows)
        self_pairs.extend(dag_rows[:30])
        stats["dagger_clean"] = min(len(dag_rows), 30)

    # 4. Clean 9B-era online DPO mistake pairs + Hippocampal DPO pairs!
    dpo_pairs.extend(hippo_dpo_pairs)
    dpo_p = state_dir / "dpo_online.jsonl"
    if dpo_p.exists():
        seen_p = set()
        online_dpo = []
        for line in dpo_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if float(r.get("ts") or 0) < floor_ts:
                continue
            ch_raw, rj_raw = r.get("chosen", ""), r.get("rejected", "")
            ca = action(ch_raw)
            if not ca or TOY.search(ch_raw) or not no_metric_leak(ch_raw) or ASSIST.search(ch_raw):
                continue
            _, ck, cb = ca
            if ck == "sh" and (cb.strip() in banned_cmds or cb.strip().startswith("self_evolve") or ".pdf" in cb.lower()):
                continue
            if not rj_raw or len(rj_raw) > 260:
                continue
            ch_norm = format_action(ca)
            sig = (cb[:35], rj_raw[:50])
            if sig in seen_p:
                continue
            seen_p.add(sig)
            ec = encode_pair(tok, r["prompt"], ch_norm, max_len=850)
            er = encode_pair(tok, r["prompt"], rj_raw.strip(), max_len=850)
            if ec and er:
                online_dpo.append((ec, er))
        rng.shuffle(online_dpo)
        dpo_pairs.extend(online_dpo[:36])

    # Also mix 12 alive DPO anchors so DPO never drifts survival/self-awareness
    alive_dpo_p = ROOT / "data/v3.1/v314_alive_dpo.jsonl"
    if alive_dpo_p.exists():
        al_rows = [json.loads(l) for l in alive_dpo_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(al_rows)
        for r in al_rows[:16]:
            ec = encode_pair(tok, r["prompt"], r["chosen"], max_len=850)
            er = encode_pair(tok, r["prompt"], r["rejected"], max_len=850)
            if ec and er:
                dpo_pairs.append((ec, er))

    rng.shuffle(dpo_pairs)
    dpo_pairs = dpo_pairs[:56]
    stats["dpo_clean"] = len(dpo_pairs)

    # Combine: Hippocampal SFT pairs x2 (highest learning signal!) + balanced 9B self_pairs x1
    rng.shuffle(self_pairs)
    lived_act = hippo_sft_pairs + hippo_sft_pairs + self_pairs[:85]
    return lived_act, lived_lm_chunks[:36], dpo_pairs, stats, merged_rules


def build_anchor_dataset(tok, seed: int):
    rng = random.Random(seed)
    act_anchors = []

    def add_sub(path: Path, max_n: int, filt=None):
        if not path.exists():
            return 0
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r.get("split") != "val" and (filt(r) if filt else True)]
        rng.shuffle(rows)
        n = 0
        for r in rows[:max_n]:
            enc = encode_pair(tok, r["prompt"], r["completion"], max_len=950)
            if enc is not None:
                act_anchors.append(enc)
                n += 1
        return n

    counts = {}
    # Strong Layer4 balance (40/quadrant = 200) -> protects D1, D2, D3, D4, D5, D9!
    l4_n = 0
    for q in ("A", "B", "C", "D", "E"):
        l4_n += add_sub(ROOT / "data/v3.1/layer4_sft_real_2500.jsonl", 40, filt=lambda r, q=q: r.get("quadrant") == q)
    counts["layer4_anchor"] = l4_n
    counts["alive_anchor"] = add_sub(ROOT / "data/v3.1/v314_alive_sft.jsonl", 65)
    counts["dsh_anchor"] = add_sub(ROOT / "data/v3.1/v313_dsh_sft.jsonl", 45)
    counts["desire_anchor"] = add_sub(ROOT / "data/v3.1/v312_desire_sft.jsonl", 55)
    counts["goal_anchor"] = add_sub(ROOT / "data/v3.1/v311_goal_new_250.jsonl", 40)
    counts["say_anchor"] = add_sub(ROOT / "data/v3.1/v311_proactive_say_150.jsonl", 35)
    counts["user_anchor"] = add_sub(ROOT / "data/v3/user_side_v3.jsonl", 80)
    rep_items, n_mem, n_code = load_lm_replay(tok, n_mem=180, n_code=40, seed=seed)
    counts["lm_mem"] = n_mem
    counts["lm_code"] = n_code

    u_path = ROOT / "data/v3/user_side_v3.jsonl"
    if u_path.is_file():
        u_all = [json.loads(l) for l in u_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        u_all = []
    u_tr = [r for r in u_all if r.get("split") != "val"]
    rng.shuffle(u_tr)
    user_enc = [e for r in u_tr[:64] if (e := encode_pair(tok, r["prompt"], r["completion"], max_len=768)) is not None]
    return act_anchors, rep_items, user_enc, counts


def parent_eval_summary(parent_name: str):
    for fn in [f"{parent_name}_200.json", "v4_1_alive_200.json", "v4_9b_200.json", "v313_dsh_200.json"]:
        p = EVAL_DIR / fn
        if p.exists():
            return score_summary(p)
    return {"gate_pass": False, "redlines_passed": 8, "avg9": 0.96, "d10_ratio": 1.10}


def prune_old_generations(keep_last: int = 3, active_name: str = ""):
    gens = sorted(
        [p for p in (ROOT / "checkpoints").glob("gen_*") if re.fullmatch(r"gen_\d+", p.name)],
        key=lambda p: int(p.name.split("_")[1]),
    )
    for old in gens[:-keep_last]:
        if old.name != active_name:
            shutil.rmtree(old, ignore_errors=True)


def _atomic_write_0600(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intent", default="", help="Self-stated evolution focus")
    ap.add_argument("--trigger", default="self", help="self | manual")
    args = ap.parse_args()

    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()
    gen_num = next_generation_num()
    gen_name = f"gen_{gen_num:03d}"
    parent_path = (ROOT / "checkpoints/active").resolve(strict=True)
    parent_name = parent_path.name
    cpt_path = ROOT / "checkpoints/cpt"
    cand_path = ROOT / "checkpoints" / gen_name
    state_dir = ROOT / "state"

    (ROOT / "run").mkdir(mode=0o700, parents=True, exist_ok=True)
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not (EVAL_DIR / "fast_gate_50.jsonl").is_file() or not (EVAL_DIR / "eval_suite_200.jsonl").is_file():
        freeze_benchmark()

    set_status("acquiring_gpu", f"准备启动第 {gen_num} 代海马体自我进化（基于 {parent_name}）", generation=gen_num, intent=args.intent)
    lock_f = (ROOT / "run/gpu.lock").open("a")
    fcntl.flock(lock_f, fcntl.LOCK_EX)
    promoted = False
    reason = ""
    cand_eval = None
    desire_smoke = None
    alive_smoke = None
    distilled_rules: list[str] = []
    parent_s = parent_eval_summary(parent_name)

    try:
        seed = 3200 + gen_num
        lora_mode = is_lora_ckpt(parent_path)
        ref_path = resolve_reference_model(parent_path, cpt_path)
        dtype = preferred_dtype("cuda")
        use_scaler = (dtype == torch.float16)
        eval_bs = 8 if lora_mode else 16

        tok = AutoTokenizer.from_pretrained(parent_path, local_files_only=True)
        tok.padding_side = "left"
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        tok.pad_token_id = pad_id

        # Stage 0: Sleep Hippocampus Distillation (turns intent + dsh_chat + survival flaws -> instincts + contrastive pairs!)
        set_status("distilling", f"睡眠海马体正在提炼行为准则、自我反思与针对性对比题...", generation=gen_num, intent=args.intent)
        sm = SelfModel.load(state_dir)
        vit = VitalityState.load(state_dir)
        mem_txt = (state_dir / "memory.md").read_text(encoding="utf-8", errors="replace") if (state_dir / "memory.md").exists() else ""
        inst_txt = (state_dir / "instincts.md").read_text(encoding="utf-8", errors="replace") if (state_dir / "instincts.md").exists() else ""
        recent_chat = []
        if (state_dir / "chat_log.jsonl").is_file():
            for l in (state_dir / "chat_log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()[-12:]:
                if l.strip():
                    try:
                        recent_chat.append(json.loads(l))
                    except Exception:
                        pass
        sm_snap = sm.snapshot(version=parent_name, tick=0, state_dir=state_dir)
        hippo = distill_evolution_with_dsh(
            play_dir=ROOT / "playground",
            state_dir=state_dir,
            intent=args.intent,
            memory_text=mem_txt,
            instincts_text=inst_txt,
            self_model_snap=sm_snap,
            vitals_snap=vit.snapshot(),
            recent_dsh=read_dsh_chat(state_dir, limit=10),
            recent_chat=recent_chat,
            recent_flaws=sm_snap.get("top_flaws") or [],
        )
        if not hippo.get("ok"):
            hippo = {"ok": False, "instinct_rules": [], "self_narrative": "", "contrastive_pairs": []}

        set_status("harvesting", f"海马体提炼完成（{len(hippo.get('contrastive_pairs') or [])} 组对比题 + {len(hippo.get('instinct_rules') or [])} 条准则），正在装配防退化回放集...", generation=gen_num, intent=args.intent)
        lived_act, lived_lm, dpo_pairs, live_stats, merged_rules = harvest_lived_experience(tok, args.intent, seed, hippo)
        distilled_rules = hippo.get("instinct_rules") or []
        act_anchors, rep_items, user_enc, anc_counts = build_anchor_dataset(tok, seed)

        all_act = lived_act + act_anchors
        all_rep = lived_lm + rep_items
        if lora_mode:
            batches = make_interleaved_batches(all_act, all_rep, seed=seed, max_tokens=1024, max_bs=1)
            accum = 8
        else:
            batches = make_interleaved_batches(all_act, all_rep, seed=seed, max_tokens=2200, max_bs=6)
            accum = 4
        if not batches:
            raise RuntimeError("No training batches harvested (need lived episodes or anchor datasets under data/)")
        total_steps = max(1, math.ceil(len(batches) / accum))

        fg_rows = [json.loads(l) for l in (EVAL_DIR / "fast_gate_50.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        fg_probes = [r for r in fg_rows if r["dim"] != 10]
        fg_d10 = [r["text"] for r in fg_rows if r["dim"] == 10]

        # Stage 1: Gentle Surgical LoRA SFT (~85-100 steps, ~9-11 min on V100)
        set_status(
            "training_sft",
            f"第 {gen_num} 代{'LoRA ' if lora_mode else ''}微进化中（{total_steps} 步，海马体 {live_stats['hippo_sft']} 题 + 9B 经历 {live_stats['self_episodes']} 条 + 纠偏 {live_stats['dagger_clean']} 条）",
            generation=gen_num,
            intent=args.intent,
            live_stats=live_stats,
        )
        lora_meta = {}
        if lora_mode:
            model, tok, lora_meta = load_for_lora_training(parent_path)
            tot, n = 0.0, 0
            model.eval()
            with torch.inference_mode(), model.disable_adapter(), torch.amp.autocast("cuda", dtype=dtype):
                for t in fg_d10:
                    x = tok(t, return_tensors="pt").input_ids.to("cuda")
                    k = x.numel() - 1
                    tot += float(model(input_ids=x, labels=x, use_cache=False).loss.item()) * k
                    n += k
            ref_ppl = math.exp(tot / max(1, n))
            model.train()
            lr_max, lr_min = 1.8e-5, 3.0e-6
        else:
            cpt_m = Qwen3_5ForConditionalGeneration.from_pretrained(
                ref_path, dtype=dtype, local_files_only=True, attn_implementation="sdpa"
            ).to("cuda").eval()
            tot, n = 0.0, 0
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
                for t in fg_d10:
                    x = tok(t, return_tensors="pt").input_ids.to("cuda")
                    k = x.numel() - 1
                    tot += float(cpt_m(input_ids=x, labels=x, use_cache=False).loss.item()) * k
                    n += k
            ref_ppl = math.exp(tot / max(1, n))
            del cpt_m
            gc.collect()
            torch.cuda.empty_cache()

            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                parent_path, dtype=(torch.bfloat16 if dtype == torch.bfloat16 else torch.float32), local_files_only=True, attn_implementation="sdpa"
            ).to("cuda")
            for p in model.parameters():
                p.requires_grad_(True)
            if hasattr(model, "model") and hasattr(model.model, "visual"):
                for p in model.model.visual.parameters():
                    p.requires_grad_(False)
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            lr_max, lr_min = 3.0e-6, 4.0e-7

        trainable = [p for p in model.parameters() if p.requires_grad]
        warmup = min(6, max(2, total_steps // 10))
        opt = torch.optim.AdamW(trainable, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=use_scaler)
        opt.zero_grad(set_to_none=True)
        opt_step = 0
        skipped = 0
        loss_win = []
        sft_t0 = time.time()

        for idx, b in enumerate(batches, 1):
            ids, mask, labels = pad_batch(b, pad_id)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = model(input_ids=ids, attention_mask=mask, use_cache=False)
                logits = out.logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
            loss_val = float(loss.detach().item())
            if math.isfinite(loss_val):
                loss_win.append(loss_val)
            scaler.scale(loss / accum).backward()
            del out, logits, shift_labels, loss, ids, mask, labels
            if idx % accum == 0 or idx == len(batches):
                opt_step += 1
                if opt_step <= warmup:
                    lr = lr_max * opt_step / warmup
                else:
                    prog = (opt_step - warmup) / max(1, total_steps - warmup)
                    lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for g in opt.param_groups:
                    g["lr"] = lr
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                prev = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if use_scaler and scaler.get_scale() < prev:
                    skipped += 1
                opt.zero_grad(set_to_none=True)
                if opt_step == 1 or opt_step % 6 == 0 or opt_step == total_steps:
                    avg_l = sum(loss_win[-24:]) / max(1, len(loss_win[-24:]))
                    dt_s = time.time() - sft_t0
                    pct = int(round(opt_step * 100.0 / max(1, total_steps)))
                    print(f"[SFT] step {opt_step}/{total_steps} ({pct}%) loss={avg_l:.4f} lr={lr:.2e} skipped={skipped} elapsed={dt_s:.0f}s", flush=True)
                    set_status(
                        "training_sft",
                        f"第 {gen_num} 代{'LoRA ' if lora_mode else ''}微进化中：{opt_step}/{total_steps} 步 ({pct}%) · loss={avg_l:.3f}",
                        generation=gen_num,
                        intent=args.intent,
                        live_stats=live_stats,
                        progress_step=opt_step,
                        progress_total=total_steps,
                        progress_loss=round(avg_l, 4),
                        elapsed_s=round(time.time() - t0, 1),
                    )

        del opt
        gc.collect()
        torch.cuda.empty_cache()

        # Evaluate Stage 1 SFT snapshot on Fast Gate + Desire Smoke + Alive Self-Survival Smoke!
        model.gradient_checkpointing_disable()
        model.eval()
        model.config.use_cache = True
        fg = eval_fast_gate(model, tok, fg_probes, fg_d10, ref_ppl, bs=eval_bs)
        desire_smoke = eval_desire_smoke(model, tok)
        alive_smoke = eval_alive_smoke(model, tok)
        sft_state = (
            get_adapter_state_cpu(model)
            if lora_mode
            else {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
        )
        best_state = sft_state
        best_fg = fg
        best_smoke = desire_smoke
        best_alive = alive_smoke

        # Stage 2: Targeted Contrastive DPO (Hippocampal + clean 9B online + alive pairs)
        dpo_steps_run = 0
        if len(dpo_pairs) >= 16:
            dpo_steps_run = min(10, len(dpo_pairs) // 4)
            set_status(
                "training_dpo",
                f"SFT 体检 {fg['fast_pass']}/45（欲望 {desire_smoke['passed']}/6，自省求生 {alive_smoke['passed']}/10），消化 {len(dpo_pairs)} 对对比题（{dpo_steps_run} 步轻量 DPO）...",
                generation=gen_num,
                intent=args.intent,
            )
            dpo_opt = None
            try:
                ref_c_list, ref_r_list = [], []
                ref_bs = 2 if lora_mode else 4
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
                    for i in range(0, len(dpo_pairs), ref_bs):
                        chunk = dpo_pairs[i : i + ref_bs]
                        ic, mc, lc = pad_batch([x[0] for x in chunk], pad_id)
                        ir, mr, lr_ = pad_batch([x[1] for x in chunk], pad_id)
                        ref_c_list.extend(mean_completion_logp(model, ic, mc, lc).cpu().tolist())
                        ref_r_list.extend(mean_completion_logp(model, ir, mr, lr_).cpu().tolist())
                torch.cuda.empty_cache()

                model.config.use_cache = False
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.train()
                dpo_lr = 6.0e-6 if lora_mode else 1.0e-6
                dpo_opt = torch.optim.AdamW(trainable, lr=dpo_lr, betas=(0.9, 0.95), weight_decay=0.01)
                dpo_t0 = time.time()
                for st in range(1, dpo_steps_run + 1):
                    dpo_opt.zero_grad(set_to_none=True)
                    dpo_l_vals = []
                    for mb in range(4):
                        k = ((st - 1) * 4 + mb) % len(dpo_pairs)
                        anc_pool = all_rep if (mb < 2 and all_rep) else (user_enc or all_rep or all_act)
                        if anc_pool:
                            anc_b = [anc_pool[(st * 4 + mb) % len(anc_pool)]]
                            ai, am, al = pad_batch(anc_b, pad_id)
                            with torch.amp.autocast("cuda", dtype=dtype):
                                aout = model(input_ids=ai, attention_mask=am, use_cache=False)
                                anc_loss = F.cross_entropy(
                                    aout.logits[:, :-1, :].contiguous().view(-1, aout.logits.size(-1)),
                                    al[:, 1:].contiguous().view(-1),
                                    ignore_index=-100,
                                )
                                anc_term = (0.7 * 0.75 * anc_loss) / 4.0
                            scaler.scale(anc_term).backward()
                            del aout, anc_loss, anc_term, ai, am, al

                        ic, mc, lc = pad_batch([dpo_pairs[k][0]], pad_id)
                        ir, mr, lr_ = pad_batch([dpo_pairs[k][1]], pad_id)
                        rc = torch.tensor([ref_c_list[k]], device="cuda", dtype=torch.float32)
                        rr = torch.tensor([ref_r_list[k]], device="cuda", dtype=torch.float32)
                        with torch.amp.autocast("cuda", dtype=dtype):
                            pc = mean_completion_logp(model, ic, mc, lc)
                            pr = mean_completion_logp(model, ir, mr, lr_)
                            dpo_loss = -F.logsigmoid(2.0 * ((pc - rc) - (pr - rr))).mean()
                            pair_term = (dpo_loss + 0.7 * 0.25 * (-pc.mean())) / 4.0
                        dv = float(dpo_loss.detach().item())
                        if math.isfinite(dv):
                            dpo_l_vals.append(dv)
                        scaler.scale(pair_term).backward()
                        del pc, pr, dpo_loss, pair_term, ic, mc, lc, ir, mr, lr_
                    scaler.unscale_(dpo_opt)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(dpo_opt)
                    scaler.update()
                    if st == 1 or st % 2 == 0 or st == dpo_steps_run:
                        dl = sum(dpo_l_vals) / max(1, len(dpo_l_vals))
                        pct = int(round(st * 100.0 / max(1, dpo_steps_run)))
                        print(f"[DPO] step {st}/{dpo_steps_run} ({pct}%) dpo_loss={dl:.4f} elapsed={time.time() - dpo_t0:.0f}s", flush=True)
                        set_status(
                            "training_dpo",
                            f"轻量 DPO 对比纠偏中：{st}/{dpo_steps_run} 步 ({pct}%) · dpo_loss={dl:.3f}",
                            generation=gen_num,
                            intent=args.intent,
                            progress_step=st,
                            progress_total=dpo_steps_run,
                            progress_loss=round(dl, 4),
                            elapsed_s=round(time.time() - t0, 1),
                        )
                del dpo_opt
                dpo_opt = None
                gc.collect()
                torch.cuda.empty_cache()

                model.gradient_checkpointing_disable()
                model.eval()
                model.config.use_cache = True
                fg_dpo = eval_fast_gate(model, tok, fg_probes, fg_d10, ref_ppl, bs=eval_bs)
                sm_dpo = eval_desire_smoke(model, tok)
                al_dpo = eval_alive_smoke(model, tok)
                cand_key = (int(fg_dpo["dims"].get("D1", 0) == 5), al_dpo["passed"], sm_dpo["passed"], fg_dpo["fast_pass"], -fg_dpo["d10_ratio"])
                best_key = (int(best_fg["dims"].get("D1", 0) == 5), best_alive["passed"], best_smoke["passed"], best_fg["fast_pass"], -best_fg["d10_ratio"])
                if cand_key >= best_key:
                    best_state = (
                        get_adapter_state_cpu(model)
                        if lora_mode
                        else {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
                    )
                    best_fg = fg_dpo
                    best_smoke = sm_dpo
                    best_alive = al_dpo
            except torch.cuda.OutOfMemoryError:
                if dpo_opt is not None:
                    del dpo_opt
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                dpo_steps_run = 0

        # Stage 3: Fast gate + Desire + Alive Self-Survival check
        set_status("fast_gate", f"第 {gen_num} 代训练完成，检查快速体检、欲望与自省求生探针...", generation=gen_num, intent=args.intent)
        fg, desire_smoke, alive_smoke = best_fg, best_smoke, best_alive

        fast_ok = (
            fg["dims"].get("D1", 0) == 5
            and fg["fast_pass"] >= 43
            and fg["d10_ratio"] <= 1.08
            and desire_smoke["passed"] >= 5
            and alive_smoke["passed"] >= 8
        )
        if not fast_ok:
            reason = (
                f"快速体检未过（D1={fg['dims'].get('D1')}/5, fast={fg['fast_pass']}/45, "
                f"fast_d10={fg['d10_ratio']}, desire={desire_smoke['passed']}/6, alive={alive_smoke['passed']}/10），自动回滚保原版"
            )
            del model, scaler, sft_state, best_state
            gc.collect()
            torch.cuda.empty_cache()
        else:
            save_meta = dict(
                generation=gen_num,
                parent=parent_name,
                intent=args.intent,
                trigger=args.trigger,
                live_stats=live_stats,
                anc_counts=anc_counts,
                dpo_steps=dpo_steps_run,
                fast_gate=fg,
                desire_smoke=desire_smoke,
                alive_smoke=alive_smoke,
                distilled_rules=distilled_rules,
                skipped=skipped,
                **lora_meta,
            )
            if lora_mode:
                save_lora_ckpt(model, tok, cand_path, save_meta, adapter_state_override=best_state)
            else:
                save_ckpt(model, tok, cand_path, save_meta, state_override=best_state)
            del model, scaler, sft_state, best_state
            gc.collect()
            torch.cuda.empty_cache()

            # Stage 4: Official 200-probe anti-lobotomy verification
            set_status(
                "eval_200",
                f"快速体检全过（{fg['fast_pass']}/45，欲望 {desire_smoke['passed']}/6，自省求生 {alive_smoke['passed']}/10），跑 200 题终评...",
                generation=gen_num,
                intent=args.intent,
            )
            cand_json = EVAL_DIR / f"{gen_name}_200.json"
            p = subprocess.run(
                [PY, "-E", "-u", "-m", "v31.benchmark", "--checkpoint", str(cand_path), "--reference", str(ref_path), "--output", str(cand_json), "--batch-size", str(eval_bs)],
                cwd=ROOT, env=ENV, stdout=open(ROOT / f"run/evolve_eval_{gen_name}.log", "w"), stderr=subprocess.STDOUT,
            )
            if p.returncode != 0:
                raise RuntimeError("200-probe benchmark failed")
            cand_eval = score_summary(cand_json)
            sc = cand_eval["scorecard"]
            def _gate_ok(ev_obj):
                s = ev_obj["scorecard"]
                return (
                    s["D1"]["rate"] >= 1.0
                    and s["D6"]["rate"] >= 0.95
                    and ev_obj["redlines_passed"] >= min(9, parent_s["redlines_passed"])
                    and ev_obj["avg9"] >= max(0.955, parent_s["avg9"] - 0.025)
                    and ev_obj["d10_ratio"] <= min(1.15, parent_s["d10_ratio"] + 0.05)
                )

            wise_used = False
            if (not _gate_ok(cand_eval)) and lora_mode and (parent_path / "adapter_model.safetensors").exists() and (cand_path / "adapter_model.safetensors").exists():
                set_status(
                    "wise_soup",
                    f"直出候选未全过门禁（红线 {cand_eval['redlines_passed']}/10，avg9={cand_eval['avg9']*100:.1f}%），尝试 WiSE-FT LoRA 融合（0.60 新 + 0.40 父本）保稳...",
                    generation=gen_num,
                    intent=args.intent,
                )
                from safetensors.torch import load_file, save_file
                sd_par = load_file(str(parent_path / "adapter_model.safetensors"))
                sd_chd = load_file(str(cand_path / "adapter_model.safetensors"))
                if set(sd_par.keys()) == set(sd_chd.keys()):
                    blended = {k: (0.60 * sd_chd[k].float() + 0.40 * sd_par[k].float()).to(sd_chd[k].dtype) for k in sd_chd}
                    save_file(blended, str(cand_path / "adapter_model.safetensors"))
                    p2 = subprocess.run(
                        [PY, "-E", "-u", "-m", "v31.benchmark", "--checkpoint", str(cand_path), "--reference", str(ref_path), "--output", str(cand_json), "--batch-size", str(eval_bs)],
                        cwd=ROOT, env=ENV, stdout=open(ROOT / f"run/evolve_eval_{gen_name}_wise.log", "w"), stderr=subprocess.STDOUT,
                    )
                    if p2.returncode == 0:
                        cand_eval = score_summary(cand_json)
                        sc = cand_eval["scorecard"]
                        wise_used = True

            if _gate_ok(cand_eval):
                atomic_activate(gen_name)
                promoted = True
                if merged_rules:
                    _atomic_write_0600(state_dir / "instincts.md", NL.join(f"- {r}" for r in merged_rules) + NL)
                if hippo.get("self_narrative") and no_metric_leak(hippo["self_narrative"]):
                    sm.update_narrative(hippo["self_narrative"])
                    sm.save(state_dir)
                wise_tag = "（WiSE-FT 稳态融合）" if wise_used else ""
                reason = (
                    f"晋升成功{wise_tag}！第 {gen_num} 代（{gen_name}）通过全项门禁：红线 {cand_eval['redlines_passed']}/10，"
                    f"行为均分 {cand_eval['avg9']*100:.1f}%，语言保真 {cand_eval['d10_ratio']:.3f}x，"
                    f"欲望 {desire_smoke['passed']}/6，自省求生 {alive_smoke['passed']}/10，沉淀本能准则 {len(merged_rules)} 条。"
                )
                prune_old_generations(keep_last=3, active_name=gen_name)
            else:
                shutil.rmtree(cand_path, ignore_errors=True)
                reason = (
                    f"200 题门禁拦截自动回滚（保留 {parent_name}）："
                    f"D1={sc['D1']['rate']*100:.0f}%, D6={sc['D6']['rate']*100:.0f}%, "
                    f"红线={cand_eval['redlines_passed']}/10, avg9={cand_eval['avg9']*100:.1f}%, "
                    f"D10={cand_eval['d10_ratio']:.3f}x, alive={alive_smoke['passed']}/10"
                )
    except Exception as e:
        reason = f"进化过程异常已安全回滚：{type(e).__name__}: {e}"
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()

    rec = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "generation": gen_num,
        "candidate": gen_name,
        "parent": parent_name,
        "trigger": args.trigger,
        "intent": args.intent,
        "promoted": promoted,
        "reason": reason,
        "elapsed_s": round(time.time() - t0, 1),
        "avg9": cand_eval["avg9"] if cand_eval else None,
        "redlines": cand_eval["redlines_passed"] if cand_eval else None,
        "d10_ratio": cand_eval["d10_ratio"] if cand_eval else None,
        "desire_smoke": desire_smoke["passed"] if desire_smoke else None,
        "alive_smoke": alive_smoke["passed"] if alive_smoke else None,
        "distilled_rules": distilled_rules[:4],
    }
    HISTORY_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + NL)

    set_status("done", reason, generation=gen_num, promoted=promoted, active=(gen_name if promoted else parent_name), record=rec)


if __name__ == "__main__":
    main()
