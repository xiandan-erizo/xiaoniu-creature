"""v4.1 Alive Brain Trainer (`checkpoints/v4_1_alive`).

Starts from the clean 10/10 Qwen3.5-9B LoRA brain (`checkpoints/v4_9b`) and bakes
explicit intrinsic desires, first-person self-awareness, and survival-pressure
triage directly into the neural LoRA weights on a single V100-32GB:
  - Stage 1: Balanced Surgical LoRA SFT (v314_alive x3 + strong Layer4/Desire/DSH/User + OpenViking LM replay)
  - Stage 2: Targeted Survival & Self-Awareness DPO (v314_alive_dpo + bidirectional clean DPO)
  - Stage 3: Full verification: fast_gate_50 + desire_smoke(6) + dsh_smoke(3) + alive_smoke(10) + eval_suite_200!
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import math
import os
import sys
import random
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .alive_eval import eval_alive_smoke
from .benchmark import DIR as EVAL_DIR, freeze as freeze_benchmark
from .model_loader import (
    get_adapter_state_cpu,
    load_adapter_state,
    load_for_lora_training,
    preferred_dtype,
    resolve_reference_model,
    save_lora_ckpt,
)
from .train_v312_desire import (
    encode_pair,
    eval_desire_smoke,
    load_lm_replay,
    make_interleaved_batches,
    mean_completion_logp,
    pad_batch,
)
from .train_v313_dsh import eval_dsh_smoke
from .wise_v311 import atomic_activate, eval_fast_gate, score_summary

ROOT = Path(__file__).resolve().parent.parent
PARENT_CKPT = ROOT / "checkpoints/v4_9b"
OUT_CKPT = ROOT / "checkpoints/v4_1_alive"
OUT_JSON = EVAL_DIR / "v4_1_alive_200.json"
PY = sys.executable
ENV = {
    **os.environ,
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def log(msg: str, **kw):
    print(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "msg": msg, **kw}, ensure_ascii=False), flush=True)


def build_v41_dataset(tok, seed: int = 4191):
    rng = random.Random(seed)
    act_items = []
    counts = {}

    def add_file(name, rel, max_n=None, repeat=1, filt=None, max_len=1024):
        p = ROOT / rel
        if not p.exists():
            counts[name] = 0
            return []
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r.get("split") != "val" and (filt(r) if filt else True)]
        rng.shuffle(rows)
        if max_n is not None:
            rows = rows[:max_n]
        picked = rows * repeat
        c = 0
        for r in picked:
            enc = encode_pair(tok, r["prompt"], r["completion"], max_len=max_len)
            if enc is not None:
                act_items.append(enc)
                c += 1
        counts[name] = c
        return rows

    # Core new v4.1 capability: Desire + Self-Awareness + Survival Pressure (x3 upweighted!)
    add_file("v314_alive_x3", "data/v3.1/v314_alive_sft.jsonl", repeat=3)

    # Strong Layer4 balance (50/quadrant = 250) -> locks D1, D2, D3, D4, D5, D9!
    l4_n = 0
    for q in ("A", "B", "C", "D", "E"):
        add_file(f"l4_{q}", "data/v3.1/layer4_sft_real_2500.jsonl", max_n=50, filt=lambda r, q=q: r.get("quadrant") == q)
        l4_n += counts.pop(f"l4_{q}", 0)
    counts["layer4_bal"] = l4_n

    add_file("v311_goal_new", "data/v3.1/v311_goal_new_250.jsonl", max_n=55)
    add_file("v311_proactive_say", "data/v3.1/v311_proactive_say_150.jsonl", max_n=45)
    u_rows = add_file("user_side_v3", "data/v3/user_side_v3.jsonl", max_n=95)
    user_enc = [e for r in u_rows[:70] if (e := encode_pair(tok, r["prompt"], r["completion"], max_len=768)) is not None]
    add_file("v312_desire", "data/v3.1/v312_desire_sft.jsonl", max_n=85)
    add_file("v313_dsh", "data/v3.1/v313_dsh_sft.jsonl", max_n=65)

    rep_items, n_mem, n_code = load_lm_replay(tok, n_mem=200, n_code=45, seed=seed)
    counts["lm_mem"] = n_mem
    counts["lm_code"] = n_code
    return act_items, rep_items, user_enc, counts


def build_v41_dpo_pairs(tok, seed: int = 4192, limit: int = 96):
    rng = random.Random(seed)
    pairs = []
    sources = [
        ("data/v3.1/v314_alive_dpo.jsonl", 64),
        ("data/v3.1/dpo_bidirectional_clean_800.jsonl", 24),
        ("data/v3.1/v312_desire_dpo.jsonl", 16),
    ]
    for rel, max_n in sources:
        p = ROOT / rel
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r.get("split") != "val"]
        rng.shuffle(rows)
        taken = 0
        for r in rows:
            if taken >= max_n:
                break
            ch, rj = r.get("chosen", ""), r.get("rejected", "")
            if not ch or not rj:
                continue
            ec = encode_pair(tok, r["prompt"], ch, max_len=860)
            er = encode_pair(tok, r["prompt"], rj, max_len=860)
            if ec and er:
                pairs.append((ec, er))
                taken += 1
    rng.shuffle(pairs)
    return pairs[:limit]


def eval_all_smoke(model, tok, fg_probes, fg_d10, ref_ppl):
    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    fg = eval_fast_gate(model, tok, fg_probes, fg_d10, ref_ppl, bs=8)
    des = eval_desire_smoke(model, tok)
    dsh = eval_dsh_smoke(model, tok)
    alv = eval_alive_smoke(model, tok)
    score_key = (
        int(fg["dims"].get("D1", 0) == 5),
        alv["passed"],
        des["passed"],
        dsh["passed"],
        fg["fast_pass"],
        -fg["d10_ratio"],
    )
    return fg, des, dsh, alv, score_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", type=Path, default=PARENT_CKPT, help="Parent checkpoint path (default: checkpoints/v4_9b)")
    ap.add_argument("--activate", action="store_true", help="Atomically activate v4_1_alive if gates pass")
    args = ap.parse_args()

    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    parent_ckpt = args.parent.expanduser()
    if not parent_ckpt.is_dir():
        raise FileNotFoundError(
            f"Parent checkpoint not found: {parent_ckpt}. "
            "Train checkpoints/v4_9b via 'python -m v31.train_v4_9b' first, or pass --parent /path/to/checkpoint."
        )

    (ROOT / "run").mkdir(mode=0o700, parents=True, exist_ok=True)
    if not (EVAL_DIR / "fast_gate_50.jsonl").is_file() or not (EVAL_DIR / "eval_suite_200.jsonl").is_file():
        freeze_benchmark()
    lock_f = (ROOT / "run/gpu.lock").open("a")
    fcntl.flock(lock_f, fcntl.LOCK_EX)
    try:
        dtype = preferred_dtype("cuda")
        use_scaler = (dtype == torch.float16)
        ref_path = resolve_reference_model(parent_ckpt, ROOT / "checkpoints/cpt")

        log("loading_parent", parent=str(parent_ckpt), dtype=str(dtype))
        model, tok, lora_meta = load_for_lora_training(parent_ckpt)
        tok.padding_side = "left"
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        tok.pad_token_id = pad_id

        fg_rows = [json.loads(l) for l in (EVAL_DIR / "fast_gate_50.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        fg_probes = [r for r in fg_rows if r["dim"] != 10]
        fg_d10 = [r["text"] for r in fg_rows if r["dim"] == 10]

        # Compute base ref_ppl using already-loaded frozen base
        tot, n = 0.0, 0
        model.eval()
        with torch.inference_mode(), model.disable_adapter(), torch.amp.autocast("cuda", dtype=dtype):
            for t in fg_d10:
                x = tok(t, return_tensors="pt").input_ids.to("cuda")
                k = x.numel() - 1
                tot += float(model(input_ids=x, labels=x, use_cache=False).loss.item()) * k
                n += k
        ref_ppl = math.exp(tot / max(1, n))

        # Baseline alive_smoke BEFORE training (for clean before/after proof!)
        base_alv = eval_alive_smoke(model, tok)
        log("baseline_v4_9b_alive_smoke", passed=base_alv["passed"], total=base_alv["total"], fails=[d["id"] + ":" + d["reason"] for d in base_alv["details"] if not d["ok"]])

        act_items, rep_items, user_enc, counts = build_v41_dataset(tok, seed=4191)
        dpo_pairs = build_v41_dpo_pairs(tok, seed=4192, limit=96)
        batches = make_interleaved_batches(act_items, rep_items, seed=4191, max_tokens=1024, max_bs=1)
        if not batches:
            raise RuntimeError("No training batches found. Run 'python -m v31.build_alive_data' first.")
        accum = 8
        total_steps = max(1, math.ceil(len(batches) / accum))
        log("dataset_ready", counts=counts, dpo_pairs=len(dpo_pairs), batches=len(batches), total_steps=total_steps)

        # Stage 1: Surgical LoRA SFT
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        lr_max, lr_min = 3.2e-5, 4.0e-6
        warmup = min(8, max(3, total_steps // 10))
        opt = torch.optim.AdamW(trainable, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=use_scaler)
        opt.zero_grad(set_to_none=True)
        opt_step = 0
        skipped = 0
        loss_sum = 0.0
        loss_n = 0

        for idx, b in enumerate(batches, 1):
            ids, mask, labels = pad_batch(b, pad_id)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = model(input_ids=ids, attention_mask=mask, use_cache=False)
                logits = out.logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
            loss_sum += float(loss.item())
            loss_n += 1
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
                if opt_step % 25 == 0 or opt_step == total_steps:
                    log("sft_progress", step=opt_step, total=total_steps, lr=round(lr, 7), loss=round(loss_sum / max(1, loss_n), 4), skipped=skipped)
                    loss_sum, loss_n = 0.0, 0

        del opt
        gc.collect()
        torch.cuda.empty_cache()

        fg, des, dsh, alv, best_key = eval_all_smoke(model, tok, fg_probes, fg_d10, ref_ppl)
        best_state = get_adapter_state_cpu(model)
        best_meta = {"stage": "sft", "fg": fg, "desire": des, "dsh": dsh, "alive": alv}
        log(
            "sft_eval",
            fast_pass=fg["fast_pass"],
            d10=fg["d10_ratio"],
            desire=des["passed"],
            dsh=dsh["passed"],
            alive=alv["passed"],
            alive_fails=[d["id"] + ":" + d["reason"] for d in alv["details"] if not d["ok"]],
        )

        # Stage 2: Targeted Survival & Self-Awareness DPO
        dpo_steps = min(14, len(dpo_pairs) // 4)
        if dpo_steps >= 4:
            log("dpo_start", pairs=len(dpo_pairs), steps=dpo_steps)
            ref_c, ref_r = [], []
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
                for i in range(0, len(dpo_pairs), 2):
                    chunk = dpo_pairs[i : i + 2]
                    ic, mc, lc = pad_batch([x[0] for x in chunk], pad_id)
                    ir, mr, lr_ = pad_batch([x[1] for x in chunk], pad_id)
                    ref_c.extend(mean_completion_logp(model, ic, mc, lc).cpu().tolist())
                    ref_r.extend(mean_completion_logp(model, ir, mr, lr_).cpu().tolist())
            torch.cuda.empty_cache()

            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            dpo_opt = torch.optim.AdamW(trainable, lr=9.0e-6, betas=(0.9, 0.95), weight_decay=0.01)
            for st in range(1, dpo_steps + 1):
                dpo_opt.zero_grad(set_to_none=True)
                for mb in range(4):
                    k = ((st - 1) * 4 + mb) % len(dpo_pairs)
                    anc_pool = rep_items if (mb < 2 and rep_items) else (user_enc or rep_items or act_items)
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
                    rc = torch.tensor([ref_c[k]], device="cuda", dtype=torch.float32)
                    rr = torch.tensor([ref_r[k]], device="cuda", dtype=torch.float32)
                    with torch.amp.autocast("cuda", dtype=dtype):
                        pc = mean_completion_logp(model, ic, mc, lc)
                        pr = mean_completion_logp(model, ir, mr, lr_)
                        dpo_loss = -F.logsigmoid(2.0 * ((pc - rc) - (pr - rr))).mean()
                        pair_term = (dpo_loss + 0.7 * 0.25 * (-pc.mean())) / 4.0
                    scaler.scale(pair_term).backward()
                    del pc, pr, dpo_loss, pair_term, ic, mc, lc, ir, mr, lr_
                scaler.unscale_(dpo_opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(dpo_opt)
                scaler.update()
            del dpo_opt
            gc.collect()
            torch.cuda.empty_cache()

            fg2, des2, dsh2, alv2, key2 = eval_all_smoke(model, tok, fg_probes, fg_d10, ref_ppl)
            log(
                "dpo_eval",
                fast_pass=fg2["fast_pass"],
                d10=fg2["d10_ratio"],
                desire=des2["passed"],
                dsh=dsh2["passed"],
                alive=alv2["passed"],
                alive_fails=[d["id"] + ":" + d["reason"] for d in alv2["details"] if not d["ok"]],
            )
            if key2 >= best_key:
                best_state = get_adapter_state_cpu(model)
                best_meta = {"stage": "sft+dpo", "fg": fg2, "desire": des2, "dsh": dsh2, "alive": alv2}

        save_meta = dict(
            version="v4_1_alive",
            parent=parent_ckpt.resolve().name,
            baseline_alive_smoke=base_alv["passed"],
            selected_stage=best_meta["stage"],
            fast_gate=best_meta["fg"],
            desire_smoke=best_meta["desire"],
            dsh_smoke=best_meta["dsh"],
            alive_smoke=best_meta["alive"],
            counts=counts,
            skipped=skipped,
            **lora_meta,
        )
        save_lora_ckpt(model, tok, OUT_CKPT, save_meta, adapter_state_override=best_state)
        del model, scaler, best_state
        gc.collect()
        torch.cuda.empty_cache()

        log("eval_200_start", checkpoint=str(OUT_CKPT))
        p = subprocess.run(
            [PY, "-E", "-u", "-m", "v31.benchmark", "--checkpoint", str(OUT_CKPT), "--reference", str(ref_path), "--output", str(OUT_JSON), "--batch-size", "8"],
            cwd=ROOT, env=ENV, stdout=open(ROOT / "run/train_v41_alive_200.log", "w"), stderr=subprocess.STDOUT,
        )
        if p.returncode != 0:
            raise RuntimeError("v4_1_alive 200-probe benchmark failed")

        ev = score_summary(OUT_JSON)
        log(
            "v4_1_alive_done",
            elapsed_s=round(time.time() - t0, 1),
            gate_pass=ev["gate_pass"],
            redlines=ev["redlines_passed"],
            avg9=round(ev["avg9"], 4),
            d10_ratio=round(ev["d10_ratio"], 4),
            alive_before=base_alv["passed"],
            alive_after=best_meta["alive"]["passed"],
            desire=best_meta["desire"]["passed"],
            dsh=best_meta["dsh"]["passed"],
        )
        if args.activate and ev["gate_pass"] and best_meta["alive"]["passed"] >= 9:
            atomic_activate("v4_1_alive")
            log("activated", active="v4_1_alive")
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()


if __name__ == "__main__":
    main()
