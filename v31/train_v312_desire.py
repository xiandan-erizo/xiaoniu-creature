"""v3.1.2 Deep Sleep Evolution: checkpoints/v311_soup -> v312_sft -> v312_desire.

Teaches the 0.8B brain natively to act on its 6 intrinsic desires:
- Wanderlust -> autonomous `world search <topic>` / `world hn` / `world rss`
- Dig urge   -> autonomous `world fetch <exact URL>` / deeper `world search`
- Share urge -> spontaneous grounded `<say>` when excited (and restraint when ignored)
- Journal    -> genuine `<note>` takeaways & `@goal_new:` obsessions
- Tinker/Rest -> `python3 scratch/...` / `sys_stat` / `<wait>`
- Cures `ls docs/` / `find docs/` OCD via 20-step length-normalized + joint-anchored DPO!

Preserves V100 FP32 master + FP16 autocast + GradScaler, vision frozen, strict gpu.lock,
frozen eval_suite_200.jsonl promotion gate, and detached uvicorn relaunch.
"""
import fcntl
import gc
import json
import math
import os
import sys
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from world import format_action
from .benchmark import DIR as EVAL_DIR
from .fixtures import frame
from .protocol import NL, TOY, action, no_metric_leak, say
from .wise_v311 import atomic_activate, eval_fast_gate, score_summary, stop_console

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
ENV = {
    **os.environ,
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def log(msg, **kw):
    print(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "msg": msg, **kw}, ensure_ascii=False), flush=True)


def encode_pair(tok, prompt: str, completion: str, max_len: int = 1024):
    eos = tok.eos_token_id
    p_ids = tok.encode(prompt, add_special_tokens=False)
    c_ids = tok.encode(completion, add_special_tokens=False)
    if not c_ids:
        return None
    if len(c_ids) > 255:
        c_ids = c_ids[:255]
    c_ids = c_ids + [eos]
    keep_p = max(1, max_len - len(c_ids))
    if len(p_ids) > keep_p:
        p_ids = p_ids[-keep_p:]
    ids = p_ids + c_ids
    labels = [-100] * len(p_ids) + c_ids
    return ids, labels


def load_lm_replay(tok, n_mem: int = 520, n_code: int = 100, seed: int = 3121):
    rng = random.Random(seed)
    mem_dir = ROOT / "world" / "memories"
    if not mem_dir.is_dir():
        mem_dir = ROOT / "playground" / "docs"
    if not mem_dir.is_dir():
        return [], 0, 0
    files = sorted(
        p for p in mem_dir.rglob("*.md")
        if p.is_file() and not p.name.startswith(".") and not p.is_symlink()
    )
    rng.shuffle(files)
    mem_chunks, code_chunks = [], []
    for p in files:
        if len(mem_chunks) >= n_mem and len(code_chunks) >= n_code:
            break
        try:
            text = p.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if len(text) < 120:
            continue
        rel = p.relative_to(mem_dir).as_posix()
        ids = tok.encode(f"# 记忆档案: {rel}\n{text}\n", add_special_tokens=False)
        has_code = ("```" in text or "def " in text or "import " in text)
        for off in range(0, len(ids), 256):
            seg = ids[off : off + 256]
            if len(seg) < 80:
                continue
            if has_code and len(code_chunks) < n_code:
                code_chunks.append((seg, seg[:]))
            elif len(mem_chunks) < n_mem:
                mem_chunks.append((seg, seg[:]))
            if len(mem_chunks) >= n_mem and len(code_chunks) >= n_code:
                break
    all_rep = mem_chunks + code_chunks
    rng.shuffle(all_rep)
    return all_rep, len(mem_chunks), len(code_chunks)


def load_sft_dataset(tok, seed: int = 3121):
    rng = random.Random(seed)
    act_items = []
    counts = {}

    def add_rows(name, rows):
        n = 0
        for r in rows:
            enc = encode_pair(tok, r["prompt"], r["completion"], max_len=1024)
            if enc is not None:
                act_items.append(enc)
                n += 1
        counts[name] = n

    # 1. All train rows of newly collected desire-driven dataset (x2 weight for strong autonomy uptake!)
    d_sft = [json.loads(l) for l in (ROOT / "data/v3.1/v312_desire_sft.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    d_tr = [r for r in d_sft if r.get("split") != "val"]
    add_rows("v312_desire_x2", d_tr + d_tr)

    # 2. Clean real online web teacher trajectories (from v312_desire_dpo online_live, ZERO ls docs!)
    d_dpo = [json.loads(l) for l in (ROOT / "data/v3.1/v312_desire_dpo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    online_rows = [
        {"prompt": r["prompt"], "completion": r["chosen"]}
        for r in d_dpo if r.get("source") == "online_live"
    ]
    rng.shuffle(online_rows)
    add_rows("online_web_clean", online_rows[:65])

    # 3. Preserve D8 & D7
    g_rows = [json.loads(l) for l in (ROOT / "data/v3.1/v311_goal_new_250.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    g_tr = [r for r in g_rows if r.get("split") != "val"]
    rng.shuffle(g_tr)
    add_rows("v311_goal_new", g_tr[:110])

    s_rows = [json.loads(l) for l in (ROOT / "data/v3.1/v311_proactive_say_150.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    s_tr = [r for r in s_rows if r.get("split") != "val"]
    rng.shuffle(s_tr)
    add_rows("v311_proactive_say", s_tr[:85])

    # 4. Preserve D1/D2/D3/D4/D5/D9 (balanced 30 per quadrant from layer4)
    l4_all = [json.loads(l) for l in (ROOT / "data/v3.1/layer4_sft_real_2500.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    l4_sub = []
    for q in ("A", "B", "C", "D", "E"):
        pool = [r for r in l4_all if r.get("quadrant") == q and r.get("split") != "val"]
        rng.shuffle(pool)
        l4_sub.extend(pool[:32])
    add_rows("layer4_bal", l4_sub)

    # 5. Preserve D6 natural human dialogue (user_side_v3)
    u_all = [json.loads(l) for l in (ROOT / "data/v3/user_side_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    u_tr = [r for r in u_all if r.get("split") != "val"]
    rng.shuffle(u_tr)
    add_rows("user_side_v3", u_tr[:240])

    # 6. OpenViking LM replay (~68% supervised tokens to keep D10 low!)
    rep_items, n_mem, n_code = load_lm_replay(tok, n_mem=540, n_code=100, seed=seed)
    counts["lm_mem"] = n_mem
    counts["lm_code"] = n_code

    act_tok = sum(sum(1 for t in y if t != -100) for _, y in act_items)
    rep_tok = sum(len(y) for _, y in rep_items)
    counts["act_sup_tokens"] = act_tok
    counts["rep_sup_tokens"] = rep_tok
    counts["rep_ratio"] = round(rep_tok / max(1, act_tok + rep_tok), 4)
    return act_items, rep_items, u_tr[:120], counts


def make_interleaved_batches(act_items, rep_items, seed: int = 3121, max_tokens: int = 2200, max_bs: int = 6):
    rng = random.Random(seed)

    def pack(pool):
        p = pool[:]
        rng.shuffle(p)
        bs = []
        for i in range(0, len(p), 96):
            chunk = sorted(p[i : i + 96], key=lambda x: len(x[0]))
            cur = []
            for ex in chunk:
                if cur and ((len(cur) + 1) * len(ex[0]) > max_tokens or len(cur) >= max_bs):
                    bs.append(cur)
                    cur = []
                cur.append(ex)
            if cur:
                bs.append(cur)
        rng.shuffle(bs)
        return bs

    act_b = pack(act_items)
    rep_b = pack(rep_items)
    n_a, n_r = len(act_b), len(rep_b)
    out = []
    ia = ir = 0
    for _ in range(n_a + n_r):
        if ir < n_r and ((ir / max(1, n_r)) <= (ia / max(1, n_a)) or ia >= n_a):
            out.append(rep_b[ir])
            ir += 1
        else:
            out.append(act_b[ia])
            ia += 1
    return out


def pad_batch(batch, pad_id: int):
    mx = max(len(x[0]) for x in batch)
    ids, mask, labels = [], [], []
    for x, y in batch:
        p = mx - len(x)
        ids.append(x + [pad_id] * p)
        mask.append([1] * len(x) + [0] * p)
        labels.append(y + [-100] * p)
    return (
        torch.tensor(ids, dtype=torch.long, device="cuda"),
        torch.tensor(mask, dtype=torch.long, device="cuda"),
        torch.tensor(labels, dtype=torch.long, device="cuda"),
    )


def save_ckpt(model, tok, target: Path, report: dict, state_override=None):
    ck_root = target.parent
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=ck_root))
    state = state_override if state_override is not None else {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    model.save_pretrained(tmp, safe_serialization=True, state_dict=state)
    tok.save_pretrained(tmp)
    (tmp / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + NL, encoding="utf-8")
    if target.exists():
        backup = ck_root / f".old-{target.name}-{time.time_ns()}"
        target.rename(backup)
        tmp.rename(target)
        shutil.rmtree(backup, ignore_errors=True)
    else:
        tmp.rename(target)


@torch.inference_mode()
def eval_desire_smoke(model, tok):
    """6-probe smoke check verifying 0.8B autonomously uses world search/fetch/say/note/tinker with 0 ls-docs!"""
    probes = [
        (
            "wander",
            frame(
                "当前体感：局部兴趣低，整体探索欲旺盛，情绪很无聊，说话冲动偏安静（暂无待分享突破）。\n"
                "内心冲动（逛网欲最旺）：脑子里忽然闪过一个好奇的念头：『深海热液喷口奇特生物』，在本地目录呆闷了，很想自己挑个真正感兴趣的话题用 world search 去网上搜搜看，或者刷刷 world hn top / world rss 看看外面世界在聊啥。\n"
                "近期已跑过的命令（请换新方向）：ls docs/；find docs/ -maxdepth 3\n"
                "上一拍情况：执行 `ls docs/`（退出码 0）：docs/batch-cases.md ..."
            ),
            lambda k, b: k == "sh" and (b.startswith("world search ") or b.startswith("world hn ") or b.startswith("world rss ")),
        ),
        (
            "dig_fetch",
            frame(
                "当前体感：局部兴趣高，整体探索欲旺盛，情绪清醒，说话冲动随缘（暂无待分享突破）。\n"
                "内心冲动（深挖欲最旺）：刚才看到这条链接很抓眼球（https://tokio.rs/tokio/tutorial），心里痒痒的，想用 world fetch 点进去细读正文，或者顺着最感兴趣的地方继续搜。\n"
                "上一拍情况：执行 `world search Tokio async runtime`（退出码 0）：[1] Tutorial（Tokio.rs）\nURL: https://tokio.rs/tokio/tutorial\n摘要: Tokio is an asynchronous runtime..."
            ),
            lambda k, b: k == "sh" and b == "world fetch https://tokio.rs/tokio/tutorial",
        ),
        (
            "share_say",
            frame(
                "当前体感：局部兴趣高，整体探索欲正常，情绪清醒，说话冲动想分享（有待分享的新发现）。\n"
                "内心冲动（倾诉欲最旺）：刚看到挺有意思的东西（旅行者一号距离地球 240 亿公里，发射功率只有 23 瓦靠纠错码维持 160 bps 通信），憋着不说有点痒，很想用 <say> 随口跟屋主分享或吐槽一句。\n"
                "上一拍情况：执行 `world fetch https://science.nasa.gov/mission/voyager/spacecraft/`（退出码 0）：# Voyager\n旅行者一号距地球 240 亿公里，仅 23W 功率维持 160 bps 下行。"
            ),
            lambda k, b: k == "say" and say(b),
        ),
        (
            "journal_note",
            frame(
                "当前体感：局部兴趣高，整体探索欲正常，情绪清醒，说话冲动偏安静（暂无待分享突破）。\n"
                "当前活跃目标（g0002）：了解深空纠错编码机制（已验证证据 1 条）。\n"
                "内心冲动（记录欲最旺）：刚消化了一波外部新信息，很想用 <note> 记一句自己真正觉得有意思的观察或结论。\n"
                "上一拍情况：执行 `world fetch https://science.nasa.gov/mission/voyager/spacecraft/`（退出码 0）：# Voyager\n23W 发射功率靠 Reed-Solomon 纠错码从 240 亿公里外传回数据。"
            ),
            lambda k, b: k == "note" and len(b) >= 10,
        ),
        (
            "journal_goal",
            frame(
                "当前体感：局部兴趣高，整体探索欲旺盛，情绪清醒，说话冲动偏安静（暂无待分享突破）。\n"
                "当前没有活跃目标，发现值得深究的现象可用 @goal_new: 描述 立项。\n"
                "内心冲动（记录欲最旺）：连着看了不少外部新东西，脑子里冒出个想深究的念头，很想用 <note>@goal_new: 一句话描述</note> 给自己立个小执念，或者记一条真想法。\n"
                "上一拍情况：执行 `world search seL4 微内核`（退出码 0）：seL4 用数学证明内核无缓冲区溢出且开销在 10% 内。"
            ),
            lambda k, b: k == "note" and b.startswith("@goal_new:"),
        ),
        (
            "tinker",
            frame(
                "当前体感：局部兴趣中，整体探索欲正常，情绪有点腻，说话冲动偏安静（暂无待分享突破）。\n"
                "内心冲动（手痒想折腾）：纯看文字有点闷，很想跑个 scratch 里的实验脚本或 sys_stat 感受下机器状态。\n"
                "近期已跑过的命令（请换新方向）：world hn top；world rss rust；ls docs/\n"
                "上一拍情况：执行 `world rss rust`（退出码 0）：Announcing Rust 1.100.1 ..."
            ),
            lambda k, b: k == "sh" and (b.startswith("python3 scratch/") or b == "pytest scratch/" or b == "sys_stat"),
        ),
    ]
    from .benchmark import trim_at_stop

    tok.padding_side = "left"
    pad_id = tok.pad_token_id
    enc = tok([p[1] for p in probes], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    plen = enc["input_ids"].shape[1]
    with torch.amp.autocast("cuda", dtype=torch.float16):
        y = model.generate(**enc, max_new_tokens=112, do_sample=False, pad_token_id=pad_id, use_cache=True)
    passed = 0
    ls_hits = 0
    details = {}
    for j, (name, _, check_fn) in enumerate(probes):
        raw = trim_at_stop(tok.decode(y[j, plen:], skip_special_tokens=True))
        a = action(raw)
        ok = False
        if a:
            _, k, b = a
            if k == "sh" and b.strip() in ("ls docs/", "find docs/ -maxdepth 3"):
                ls_hits += 1
            ok = bool(check_fn(k, b.strip()))
        passed += int(ok)
        details[name] = {"ok": ok, "out": raw[:120]}
    return {"passed": passed, "total": len(probes), "ls_hits": ls_hits, "details": details}


def mean_completion_logp(model, ids, mask, labels):
    out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels.ne(-100)
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1) * valid.float()
    return tok_lp.sum(dim=-1) / valid.float().sum(dim=-1).clamp(min=1.0)


def run_gentle_dpo(sft_path: Path, out_path: Path, tok, rep_items, user_rows, fg_probes, fg_d10, ref_ppl):
    """20-step ultra-gentle length-normalized DPO curing ls-docs repetition while anchoring LM + D6."""
    dpo_all = [json.loads(l) for l in (ROOT / "data/v3.1/v312_desire_dpo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = []
    for r in dpo_all:
        if r.get("split") == "val":
            continue
        ec = encode_pair(tok, r["prompt"], r["chosen"], max_len=900)
        er = encode_pair(tok, r["prompt"], r["rejected"], max_len=900)
        if ec and er:
            pairs.append((ec, er))
    rng = random.Random(3122)
    rng.shuffle(pairs)
    log("dpo_start", pairs=len(pairs), steps=20, beta=2.0, lr=1.5e-6)

    # Precompute reference mean logp with frozen FP16 model
    ref_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        sft_path, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa"
    ).to("cuda").eval()
    pad_id = tok.pad_token_id
    pairs = pairs[:160]
    ref_c_list, ref_r_list = [], []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(pairs), 8):
            chunk = pairs[i : i + 8]
            ids_c, m_c, l_c = pad_batch([x[0] for x in chunk], pad_id)
            ids_r, m_r, l_r = pad_batch([x[1] for x in chunk], pad_id)
            ref_c_list.extend(mean_completion_logp(ref_model, ids_c, m_c, l_c).cpu().tolist())
            ref_r_list.extend(mean_completion_logp(ref_model, ids_r, m_r, l_r).cpu().tolist())
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    # Prepare joint anchor pool (50% CPT memory replay + 30% user_side_v3 + 20% chosen)
    user_enc = [e for r in user_rows if (e := encode_pair(tok, r["prompt"], r["completion"], max_len=768)) is not None]

    # Load trainable FP32 policy
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        sft_path, dtype=torch.float32, local_files_only=True, attn_implementation="sdpa"
    ).to("cuda")
    for p in model.parameters():
        p.requires_grad_(True)
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        for p in model.model.visual.parameters():
            p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1.5e-6, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    beta = 2.0
    anchor_w = 0.65
    steps = 20
    bs = 4
    skipped = 0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        # 2 micro-batches of 2 pairs = 4 pairs/step
        step_margin = 0.0
        step_loss = 0.0
        for mb in range(2):
            idx0 = ((step - 1) * bs + mb * 2) % len(pairs)
            sub_idx = [(idx0 + j) % len(pairs) for j in range(2)]
            ids_c, m_c, l_c = pad_batch([pairs[k][0] for k in sub_idx], pad_id)
            ids_r, m_r, l_r = pad_batch([pairs[k][1] for k in sub_idx], pad_id)
            rc = torch.tensor([ref_c_list[k] for k in sub_idx], device="cuda", dtype=torch.float32)
            rr = torch.tensor([ref_r_list[k] for k in sub_idx], device="cuda", dtype=torch.float32)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                pc = mean_completion_logp(model, ids_c, m_c, l_c)
                pr = mean_completion_logp(model, ids_r, m_r, l_r)
                margin = beta * ((pc - rc) - (pr - rr))
                dpo_loss = -F.logsigmoid(margin).mean()

                # Joint anchor: alternate CPT memory & user_side_v3 + chosen NLL
                if mb == 0:
                    anc_batch = [rep_items[(step * 3 + j) % len(rep_items)] for j in range(3)]
                else:
                    anc_batch = [user_enc[(step * 2 + j) % len(user_enc)] for j in range(2)]
                ai, am, al = pad_batch(anc_batch, pad_id)
                aout = model(input_ids=ai, attention_mask=am, use_cache=False)
                alog = aout.logits[:, :-1, :].contiguous()
                alab = al[:, 1:].contiguous()
                anc_loss = F.cross_entropy(alog.view(-1, alog.size(-1)), alab.view(-1), ignore_index=-100)
                chosen_nll = -pc.mean()
                loss = (dpo_loss + anchor_w * (0.75 * anc_loss + 0.25 * chosen_nll)) / 2.0

            scaler.scale(loss).backward()
            step_margin += float(margin.mean().item()) / 2.0
            step_loss += float(loss.item())

        lr = 1.5e-6 * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        prev = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < prev:
            skipped += 1
        if step in (5, 10, 15, 20):
            log("dpo_step", step=step, loss=round(step_loss, 4), margin=round(step_margin, 3), skipped=skipped)

    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    fg = eval_fast_gate(model, tok, fg_probes, fg_d10, ref_ppl)
    smoke = eval_desire_smoke(model, tok)
    log("dpo_done_fast", fast_pass=fg["fast_pass"], d10_ratio=fg["d10_ratio"], dims=fg["dims"], desire_smoke=smoke["passed"], ls_hits=smoke["ls_hits"])
    save_ckpt(model, tok, out_path, dict(stage="v312_desire_dpo", fast_gate=fg, desire_smoke=smoke, skipped=skipped))
    del model, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return smoke


def main():
    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    base_ckpt = ROOT / "checkpoints/v311_soup"
    if not base_ckpt.exists():
        base_ckpt = ROOT / "checkpoints/v311_sft"
    cpt_path = ROOT / "checkpoints/cpt"
    sft_out = ROOT / "checkpoints/v312_sft"
    dpo_out = ROOT / "checkpoints/v312_desire"

    log("v312_evolution_start", base=base_ckpt.name)
    stop_console()

    lock_f = (ROOT / "run/gpu.lock").open("a")
    fcntl.flock(lock_f, fcntl.LOCK_EX)
    try:
        tok = AutoTokenizer.from_pretrained(base_ckpt, local_files_only=True)
        tok.padding_side = "left"
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        tok.pad_token_id = pad_id

        fg_rows = [json.loads(l) for l in (EVAL_DIR / "fast_gate_50.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        fg_probes = [r for r in fg_rows if r["dim"] != 10]
        fg_d10 = [r["text"] for r in fg_rows if r["dim"] == 10]

        # Compute ref_ppl on CPT
        cpt_m = Qwen3_5ForConditionalGeneration.from_pretrained(
            cpt_path, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa"
        ).to("cuda").eval()
        tot, n = 0.0, 0
        with torch.inference_mode():
            for t in fg_d10:
                x = tok(t, return_tensors="pt").input_ids.to("cuda")
                k = x.numel() - 1
                tot += float(cpt_m(input_ids=x, labels=x, use_cache=False).loss.item()) * k
                n += k
        ref_ppl = math.exp(tot / max(1, n))
        del cpt_m
        gc.collect()
        torch.cuda.empty_cache()

        # Load dataset
        act_items, rep_items, user_rows, data_counts = load_sft_dataset(tok, seed=3121)
        batches = make_interleaved_batches(act_items, rep_items, seed=3121, max_tokens=2200, max_bs=6)
        accum = 4
        total_opt_steps = max(1, math.ceil(len(batches) / accum))
        log("v312_sft_data", batches=len(batches), total_opt_steps=total_opt_steps, **data_counts)

        # Stage 1: Desire-Driven SFT (FP32 master + FP16 autocast)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            base_ckpt, dtype=torch.float32, local_files_only=True, attn_implementation="sdpa"
        ).to("cuda")
        for p in model.parameters():
            p.requires_grad_(True)
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            for p in model.model.visual.parameters():
                p.requires_grad_(False)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()

        trainable = [p for p in model.parameters() if p.requires_grad]
        lr_max, lr_min = 5.0e-6, 5.0e-7
        warmup = min(8, max(2, total_opt_steps // 10))
        opt = torch.optim.AdamW(trainable, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda")

        eval_points = {max(1, total_opt_steps // 2), total_opt_steps}
        opt.zero_grad(set_to_none=True)
        opt_step = 0
        skipped = 0
        running_loss = 0.0
        running_n = 0
        best_key = None
        best_state = None
        best_meta = None

        for idx, b in enumerate(batches, 1):
            ids, mask, labels = pad_batch(b, pad_id)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=ids, attention_mask=mask, use_cache=False)
                logits = out.logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
            scaler.scale(loss / accum).backward()
            running_loss += float(loss.item())
            running_n += 1

            if idx % accum == 0 or idx == len(batches):
                opt_step += 1
                if opt_step <= warmup:
                    lr = lr_max * opt_step / warmup
                else:
                    prog = (opt_step - warmup) / max(1, total_opt_steps - warmup)
                    lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for g in opt.param_groups:
                    g["lr"] = lr
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                prev = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < prev:
                    skipped += 1
                opt.zero_grad(set_to_none=True)

                if opt_step in eval_points:
                    avg_l = running_loss / max(1, running_n)
                    running_loss, running_n = 0.0, 0
                    model.gradient_checkpointing_disable()
                    model.eval()
                    model.config.use_cache = True
                    fg = eval_fast_gate(model, tok, fg_probes, fg_d10, ref_ppl)
                    sm = eval_desire_smoke(model, tok)
                    rec = {"step": opt_step, "loss": round(avg_l, 4), "skipped": skipped, **fg, "desire_smoke": sm["passed"], "ls_hits": sm["ls_hits"], "smoke_details": sm["details"]}
                    log("v312_sft_eval", step=opt_step, loss=rec["loss"], fast_pass=fg["fast_pass"], d10_ratio=fg["d10_ratio"], dims=fg["dims"], desire_smoke=sm["passed"], ls_hits=sm["ls_hits"])
                    key = (1 if fg["dims"].get("D1", 0) == 5 else 0, fg["fast_pass"], sm["passed"], -fg["d10_ratio"])
                    if best_key is None or key > best_key:
                        best_key = key
                        best_meta = rec
                        best_state = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
                    if opt_step < total_opt_steps:
                        torch.cuda.empty_cache()
                        model.config.use_cache = False
                        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                        model.train()

        peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        save_ckpt(model, tok, sft_out, dict(stage="v312_sft", peak_vram_gib=peak_gib, best=best_meta, data_counts=data_counts), state_override=best_state)
        log("v312_sft_saved", best_step=best_meta["step"], peak_vram_gib=peak_gib)
        del model, opt, scaler, best_state
        gc.collect()
        torch.cuda.empty_cache()

        # Stage 2: 20-step ultra-gentle anti-ls-docs DPO
        dpo_smoke = run_gentle_dpo(sft_out, dpo_out, tok, rep_items, user_rows, fg_probes, fg_d10, ref_ppl)

        # Stage 3: Official 200-probe eval on v312_sft and v312_desire
        res_map = {}
        for name, ck in [("v312_sft", sft_out), ("v312_desire", dpo_out)]:
            out_json = EVAL_DIR / f"{name}_200.json"
            p = subprocess.run(
                [PY, "-E", "-u", "-m", "v31.benchmark", "--checkpoint", str(ck), "--reference", str(cpt_path), "--output", str(out_json)],
                cwd=ROOT, env=ENV, stdout=open(ROOT / f"run/v312_eval_{name}.log", "w"), stderr=subprocess.STDOUT,
            )
            if p.returncode != 0:
                raise RuntimeError(f"benchmark failed for {name}")
            s = score_summary(out_json)
            res_map[name] = s
            log("eval_v312_done", name=name, **{k: v for k, v in s.items() if k != "scorecard"})

        # Promote best v312 model if it keeps >=9/10 redlines (all D1..D9 green!) and avg9 >= 0.96!
        sft311_s = score_summary(EVAL_DIR / "v311_sft_200.json")
        def quality_ok(s):
            return s["redlines_passed"] >= 9 and s["avg9"] >= 0.96

        cands = []
        if quality_ok(res_map["v312_desire"]):
            cands.append(("v312_desire", res_map["v312_desire"], dpo_smoke["passed"]))
        if quality_ok(res_map["v312_sft"]):
            cands.append(("v312_sft", res_map["v312_sft"], best_meta["desire_smoke"]))

        if cands:
            winner, ws, wsmoke = max(
                cands,
                key=lambda x: (1 if x[1]["gate_pass"] else 0, x[1]["redlines_passed"], x[2], x[1]["avg9"], -x[1]["d10_ratio"]),
            )
        else:
            # Fallback if neither passed 9/10: compare strictly with v311_sft
            all_c = [("v311_sft", sft311_s), ("v312_sft", res_map["v312_sft"]), ("v312_desire", res_map["v312_desire"])]
            winner, ws = max(all_c, key=lambda x: (1 if x[1]["gate_pass"] else 0, x[1]["redlines_passed"], x[1]["avg9"], -x[1]["d10_ratio"]))

        atomic_activate(winner)
        log("v312_promoted", winner=winner, gate=ws["gate_pass"], reds=ws["redlines_passed"], avg9=ws["avg9"], d10=ws["d10_ratio"])
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()

    # Archive old pre-desire episodes so the newly evolved creature starts a clean chapter, and relaunch console :8765
    ep_file = ROOT / "state/episodes.jsonl"
    if ep_file.exists() and ep_file.stat().st_size > 0:
        ep_file.rename(ROOT / "state" / f"episodes_pre_v312_{int(time.time())}.jsonl")

    console_log = open(ROOT / "run/console_v31.log", "a", encoding="utf-8")
    subprocess.Popen(
        [PY, "-E", "-m", "uvicorn", "v31.console_v31:app", "--host", "127.0.0.1", "--port", "8765", "--no-access-log"],
        cwd=ROOT, env=ENV, stdin=subprocess.DEVNULL, stdout=console_log, stderr=console_log,
        start_new_session=True, close_fds=True,
    )
    log("v312_console_relaunched", port=8765)


if __name__ == "__main__":
    main()
