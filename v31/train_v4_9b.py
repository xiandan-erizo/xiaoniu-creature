"""v4.0 Qwen3.5-9B-Base LoRA Creature Training Pipeline (`checkpoints/v4_9b`).

Trains a full-featured Qwen3.5-9B autonomous Creature directly on a single V100-32GB
(or RTX PRO 6000 96GB with automatic BF16) using FP16/BF16 frozen base + FP32 LoRA:
  - Stage 0: Fast FP16/BF16 numerical stability + VRAM smoke check
  - Stage 1: Unified balanced SFT (D1..D9 + Desire + DSH + OpenViking LM replay)
  - Stage 2: Zero-extra-VRAM LoRA DPO (cached pre-DPO ref logps, microbatch=1 split backward)
  - Stage 3: Fast gate (50) + Desire smoke (6/6) + DSH smoke (3/3) + Official 200-probe eval
"""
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

from .benchmark import DIR as EVAL_DIR, freeze as freeze_benchmark
from .model_loader import (
    get_adapter_state_cpu,
    load_adapter_state,
    load_for_lora_training,
    preferred_dtype,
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
from .wise_v311 import eval_fast_gate, score_summary, stop_console

ROOT = Path(__file__).resolve().parent.parent


def _resolve_base_model_path(override: str | None = None) -> Path:
    if override and override.strip():
        return Path(override.strip()).expanduser()
    val = os.environ.get("BASE_MODEL_PATH", "").strip()
    if not val:
        env_p = ROOT / ".env"
        if env_p.is_file():
            try:
                for line in env_p.read_text(encoding="utf-8", errors="replace").splitlines():
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    k, eq, v = s.removeprefix("export ").partition("=")
                    if eq and k.strip() == "BASE_MODEL_PATH":
                        val = v.strip().strip('"').strip("'")
                        break
            except OSError:
                pass
    return Path(val or "Qwen/Qwen3.5-9B-Base").expanduser()


BASE_9B = _resolve_base_model_path()
OUT_CKPT = ROOT / "checkpoints/v4_9b"
OUT_JSON = EVAL_DIR / "v4_9b_200.json"
PY = sys.executable
ENV = {
    **os.environ,
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def log(msg, **kw):
    print(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "msg": msg, **kw}, ensure_ascii=False), flush=True)


def peak_mib() -> int:
    return int(torch.cuda.max_memory_allocated() / (1024 * 1024))


def build_v4_sft_dataset(tok, seed: int = 4091):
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

    # Balanced core discipline (D1, D2, D3, D4, D5, D9)
    l4_n = 0
    for q in ("A", "B", "C", "D", "E"):
        add_file(f"l4_{q}", "data/v3.1/layer4_sft_real_2500.jsonl", max_n=110, filt=lambda r, q=q: r.get("quadrant") == q)
        l4_n += counts.pop(f"l4_{q}", 0)
    counts["layer4_bal"] = l4_n

    # D8 autonomous goals & D7 proactive sharing
    add_file("v311_goal_new", "data/v3.1/v311_goal_new_250.jsonl", max_n=150)
    add_file("v311_proactive_say", "data/v3.1/v311_proactive_say_150.jsonl", max_n=100)

    # D6 authentic human dialogue
    u_rows = add_file("user_side_v3", "data/v3/user_side_v3.jsonl", max_n=240)
    user_enc = [e for r in u_rows[:120] if (e := encode_pair(tok, r["prompt"], r["completion"], max_len=768)) is not None]

    # Intrinsic desires (6/6) & dsh buddy + self_evolve (3/3)
    add_file("v312_desire_x2", "data/v3.1/v312_desire_sft.jsonl", repeat=2)
    add_file("v313_dsh_x2", "data/v3.1/v313_dsh_sft.jsonl", repeat=2)

    # OpenViking LM replay to keep D10 language fidelity rock-solid
    rep_items, n_mem, n_code = load_lm_replay(tok, n_mem=450, n_code=90, seed=seed)
    counts["lm_mem"] = n_mem
    counts["lm_code"] = n_code

    act_tok = sum(sum(1 for t in y if t != -100) for _, y in act_items)
    rep_tok = sum(len(y) for _, y in rep_items)
    counts["act_sup_tokens"] = act_tok
    counts["rep_sup_tokens"] = rep_tok
    counts["rep_ratio"] = round(rep_tok / max(1, act_tok + rep_tok), 4)
    return act_items, rep_items, user_enc, counts


def build_v4_dpo_pairs(tok, seed: int = 4092, limit: int = 128):
    rng = random.Random(seed)
    pairs = []
    sources = [
        ("data/v3.1/dpo_bidirectional_clean_800.jsonl", 64),
        ("data/v3.1/v311_dpo_extra_160.jsonl", 32),
        ("data/v3.1/v312_desire_dpo.jsonl", 48),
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


def eval_snapshot(model, tok, fg_probes, fg_d10, ref_ppl):
    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    fg = eval_fast_gate(model, tok, fg_probes, fg_d10, ref_ppl, bs=8)
    des = eval_desire_smoke(model, tok)
    dsh = eval_dsh_smoke(model, tok)
    key = (
        int(fg["dims"].get("D1", 0) == 5),
        dsh["passed"],
        des["passed"],
        fg["fast_pass"],
        -round(fg["d10_ratio"], 4),
    )
    return key, fg, des, dsh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=None, help="Local directory of base Qwen3.5 model (overrides BASE_MODEL_PATH)")
    ap.add_argument("--smoke-only", action="store_true", help="Only run 5s FP16+LoRA VRAM & stability test")
    ap.add_argument("--skip-dpo", action="store_true", help="Skip Stage 2 DPO")
    args = ap.parse_args()

    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    base_path = _resolve_base_model_path(args.base_model)
    if not base_path.is_dir():
        raise FileNotFoundError(
            f"Base model local directory not found: {base_path}. "
            "Download Qwen/Qwen3.5-9B-Base locally and set BASE_MODEL_PATH in .env (or pass --base-model)."
        )

    t0 = time.time()
    dtype = preferred_dtype("cuda")
    use_scaler = (dtype == torch.float16)
    log("v4_9b_start", base=str(base_path), dtype=str(dtype), smoke_only=args.smoke_only)

    (ROOT / "run").mkdir(mode=0o700, parents=True, exist_ok=True)
    if not (EVAL_DIR / "fast_gate_50.jsonl").is_file() or not (EVAL_DIR / "eval_suite_200.jsonl").is_file():
        freeze_benchmark()
    stop_console()
    lock_f = (ROOT / "run/gpu.lock").open("a")
    fcntl.flock(lock_f, fcntl.LOCK_EX)

    try:
        torch.cuda.reset_peak_memory_stats()
        model, tok, lora_meta = load_for_lora_training(base_path, lora_r=16, lora_alpha=32, lora_dropout=0.05)
        pad_id = tok.pad_token_id
        trainable = [p for p in model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in trainable)
        n_total = sum(p.numel() for p in model.parameters())
        log("v4_9b_loaded", trainable_M=round(n_train / 1e6, 2), total_B=round(n_total / 1e9, 2), vram_mib=peak_mib())

        # Stage 0: 5-second numerical stability & peak VRAM smoke check
        smoke_txt = "你好，这是一个关于黑洞、湖泊温跃层与流式分块的数值稳定性冒烟测试。" * 32
        test_ids = tok(smoke_txt, return_tensors="pt").input_ids[:, :512].to("cuda")
        test_mask = torch.ones_like(test_ids)
        test_lbl = test_ids.clone()
        test_lbl[:, : max(1, test_ids.shape[1] // 2)] = -100
        scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=use_scaler)
        opt_test = torch.optim.AdamW(trainable, lr=1e-4)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model(input_ids=test_ids, attention_mask=test_mask, use_cache=False)
            loss = F.cross_entropy(
                out.logits[:, :-1, :].contiguous().view(-1, out.logits.size(-1)),
                test_lbl[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Smoke test non-finite loss: {loss.item()}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt_test)
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        if not math.isfinite(gnorm):
            raise RuntimeError(f"Smoke test non-finite grad norm: {gnorm}")
        opt_test.zero_grad(set_to_none=True)
        del out, loss, opt_test, test_ids, test_mask, test_lbl
        gc.collect()
        torch.cuda.empty_cache()
        log("v4_9b_smoke_ok", grad_norm=round(gnorm, 4), peak_vram_mib=peak_mib())

        if args.smoke_only:
            # Also verify fast generation speed & VRAM
            model.gradient_checkpointing_disable()
            model.eval()
            model.config.use_cache = True
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
                p_enc = tok("你好，请用一句话介绍黑洞。", return_tensors="pt").to("cuda")
                tg = time.time()
                y = model.generate(**p_enc, max_new_tokens=64, do_sample=False, pad_token_id=pad_id, use_cache=True)
                dt = time.time() - tg
                gen_toks = y.shape[1] - p_enc["input_ids"].shape[1]
            log("v4_9b_gen_smoke_ok", gen_toks=int(gen_toks), sec=round(dt, 2), tok_s=round(gen_toks / max(0.01, dt), 1), peak_vram_mib=peak_mib())
            return

        # Compute fast_gate baseline D10 PPL on frozen Base (ZERO extra model load!)
        fg_rows = [json.loads(l) for l in (EVAL_DIR / "fast_gate_50.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        fg_probes = [r for r in fg_rows if r["dim"] != 10]
        fg_d10 = [r["text"] for r in fg_rows if r["dim"] == 10]

        model.gradient_checkpointing_disable()
        model.eval()
        tot, n_tok = 0.0, 0
        with torch.inference_mode(), model.disable_adapter(), torch.amp.autocast("cuda", dtype=dtype):
            for t in fg_d10:
                x = tok(t, return_tensors="pt").input_ids.to("cuda")
                k = x.numel() - 1
                tot += float(model(input_ids=x, labels=x, use_cache=False).loss.item()) * k
                n_tok += k
        ref_ppl = math.exp(tot / max(1, n_tok))
        log("v4_9b_ref_ppl", ref_ppl=round(ref_ppl, 3))

        # Build datasets
        act_items, rep_items, user_enc, counts = build_v4_sft_dataset(tok, seed=4091)
        batches = make_interleaved_batches(act_items, rep_items, seed=4091, max_tokens=1024, max_bs=2)
        if not batches:
            raise RuntimeError("No training batches found under data/v3.1/. Run v31.collect* scripts first.")
        accum = 4
        total_steps = max(1, math.ceil(len(batches) / accum))
        log("v4_9b_sft_data", batches=len(batches), total_steps=total_steps, **counts)

        # Stage 1: Unified LoRA SFT
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()

        lr_max, lr_min = 1.0e-4, 1.0e-5
        warmup = min(16, max(4, total_steps // 12))
        opt = torch.optim.AdamW(trainable, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=use_scaler)
        opt.zero_grad(set_to_none=True)

        eval_points = {max(1, total_steps // 2), total_steps}
        opt_step = 0
        skipped = 0
        running_loss = 0.0
        running_n = 0
        best_key = None
        best_state = None
        best_meta = None

        for idx, b in enumerate(batches, 1):
            ids, mask, labels = pad_batch(b, pad_id)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = model(input_ids=ids, attention_mask=mask, use_cache=False)
                logits = out.logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
            running_loss += float(loss.item())
            running_n += 1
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

                if opt_step % 25 == 0 or opt_step == 1 or opt_step == total_steps:
                    log(
                        "sft_step",
                        step=opt_step,
                        total=total_steps,
                        loss=round(running_loss / max(1, running_n), 4),
                        lr=round(lr, 7),
                        skipped=skipped,
                        vram_mib=peak_mib(),
                    )
                    running_loss, running_n = 0.0, 0

                if opt_step in eval_points:
                    key, fg, des, dsh = eval_snapshot(model, tok, fg_probes, fg_d10, ref_ppl)
                    log("sft_eval", step=opt_step, fast_gate=fg, desire=des["passed"], dsh=dsh["passed"], vram_mib=peak_mib())
                    if best_key is None or key >= best_key:
                        best_key = key
                        best_state = get_adapter_state_cpu(model)
                        best_meta = {"stage": f"sft@{opt_step}", "fast_gate": fg, "desire_smoke": des, "dsh_smoke": dsh}
                    model.config.use_cache = False
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    model.train()

        del opt
        gc.collect()
        torch.cuda.empty_cache()

        # Restore best SFT snapshot before optional Stage 2 DPO
        load_adapter_state(model, best_state)

        # Stage 2: Gentle Zero-Extra-VRAM LoRA DPO
        dpo_steps_run = 0
        if not args.skip_dpo:
            dpo_pairs = build_v4_dpo_pairs(tok, seed=4092, limit=128)
            if len(dpo_pairs) >= 32:
                dpo_steps_run = len(dpo_pairs) // 4
                log("v4_9b_dpo_start", pairs=len(dpo_pairs), steps=dpo_steps_run)
                dpo_opt = None
                try:
                    model.gradient_checkpointing_disable()
                    model.eval()
                    ref_c_list, ref_r_list = [], []
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
                        for i in range(0, len(dpo_pairs), 2):
                            chunk = dpo_pairs[i : i + 2]
                            ic, mc, lc = pad_batch([x[0] for x in chunk], pad_id)
                            ir, mr, lr_ = pad_batch([x[1] for x in chunk], pad_id)
                            ref_c_list.extend(mean_completion_logp(model, ic, mc, lc).cpu().tolist())
                            ref_r_list.extend(mean_completion_logp(model, ir, mr, lr_).cpu().tolist())
                    torch.cuda.empty_cache()

                    model.config.use_cache = False
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    model.train()
                    dpo_opt = torch.optim.AdamW(trainable, lr=1.5e-5, betas=(0.9, 0.95), weight_decay=0.01)
                    for st in range(1, dpo_steps_run + 1):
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
                            rc = torch.tensor([ref_c_list[k]], device="cuda", dtype=torch.float32)
                            rr = torch.tensor([ref_r_list[k]], device="cuda", dtype=torch.float32)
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
                        if st % 8 == 0 or st == dpo_steps_run:
                            log("dpo_step", step=st, total=dpo_steps_run, vram_mib=peak_mib())

                    del dpo_opt
                    dpo_opt = None
                    gc.collect()
                    torch.cuda.empty_cache()

                    key_dpo, fg_dpo, des_dpo, dsh_dpo = eval_snapshot(model, tok, fg_probes, fg_d10, ref_ppl)
                    log("dpo_eval", fast_gate=fg_dpo, desire=des_dpo["passed"], dsh=dsh_dpo["passed"], vram_mib=peak_mib())
                    if key_dpo >= best_key:
                        best_key = key_dpo
                        best_state = get_adapter_state_cpu(model)
                        best_meta = {"stage": f"dpo@{dpo_steps_run}", "fast_gate": fg_dpo, "desire_smoke": des_dpo, "dsh_smoke": dsh_dpo}
                except torch.cuda.OutOfMemoryError as e:
                    log("dpo_oom_fallback_to_sft", err=str(e)[:200])
                    if dpo_opt is not None:
                        del dpo_opt
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    dpo_steps_run = 0

        # Stage 3: Save compact LoRA checkpoint (~160-220MB)
        save_meta = {
            **lora_meta,
            "model_family": "Qwen3.5-9B-Base",
            "version": "v4_9b",
            "sft_counts": counts,
            "dpo_steps": dpo_steps_run,
            "selected": best_meta,
            "skipped": skipped,
            "peak_vram_mib": peak_mib(),
        }
        save_lora_ckpt(model, tok, OUT_CKPT, save_meta, adapter_state_override=best_state)
        log("v4_9b_saved", path=str(OUT_CKPT), selected=best_meta["stage"])

        del model, scaler, best_state
        gc.collect()
        torch.cuda.empty_cache()

        # Stage 4: Official Frozen 200-Probe Anti-Lobotomy Evaluation
        log("v4_9b_eval200_start")
        p = subprocess.run(
            [
                PY, "-E", "-u", "-m", "v31.benchmark",
                "--checkpoint", str(OUT_CKPT),
                "--reference", str(base_path),
                "--output", str(OUT_JSON),
                "--batch-size", "8",
            ],
            cwd=ROOT,
            env=ENV,
        )
        if p.returncode != 0:
            raise RuntimeError("Official 200-probe benchmark failed")
        summ = score_summary(OUT_JSON)
        log("v4_9b_DONE", elapsed_s=round(time.time() - t0, 1), summary=summ, selected=best_meta)
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()


if __name__ == "__main__":
    main()
