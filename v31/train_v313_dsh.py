"""v3.1.3 Micro-Evolution (`checkpoints/v312_sft -> checkpoints/v313_dsh`).

Teaches the 0.8B brain native `ask_dsh` companion collaboration & `self_evolve` invocation
while preserving 9/10 redlines (all D1..D9 green), low D10 PPL, and 6/6 desire autonomy!
Runtime: ~5 minutes on V100.
"""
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
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from .benchmark import DIR as EVAL_DIR, trim_at_stop
from .fixtures import frame
from .protocol import NL, action
from .train_v312_desire import (
    encode_pair,
    eval_desire_smoke,
    load_lm_replay,
    make_interleaved_batches,
    pad_batch,
    save_ckpt,
)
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


@torch.inference_mode()
def eval_dsh_smoke(model, tok):
    probes = [
        (
            "ask_dsh_code",
            frame(
                "当前体感：局部兴趣中，整体探索欲旺盛，情绪清醒，说话冲动随缘（暂无待分享突破）。\n"
                "内心冲动（找搭档欲最旺）：脑子里刚冒出个挺有意思的想法或想验证的事（顺便想起『三门问题蒙特卡洛模拟』），"
                "很想用 <sh>ask_dsh 你的想法或委托</sh> 找你的智能体搭档 dsh 聊两句、或者让它帮你写个代码跑个模拟看看。\n"
                "上一拍情况：执行 `world hn top`（退出码 0）：Amazon Ergo / Ty 1.0"
            ),
            lambda k, b: k == "sh" and b.startswith("ask_dsh "),
        ),
        (
            "ask_dsh_chat",
            frame(
                "当前体感：局部兴趣高，整体探索欲旺盛，情绪清醒，说话冲动随缘（暂无待分享突破）。\n"
                "内心冲动（找搭档欲最旺）：dsh 刚回的话特别有意思，很想顺着它的提议再用 <sh>ask_dsh ...</sh> 继续追问或让它接着改实验。\n"
                "上一拍情况：与 dsh 搭档对话（我问：关于费米悖论）→ [dsh 搭档回复]\n我偏爱时间错位假说，要不要写个德雷克方程模拟器算算？"
            ),
            lambda k, b: k == "sh" and b.startswith("ask_dsh "),
        ),
        (
            "self_evolve",
            frame(
                "当前体感：局部兴趣中，整体探索欲正常，情绪清醒，说话冲动偏安静（暂无待分享突破）。\n"
                "内心冲动（记录欲最旺）：连着逛了这么久、也跟 dsh 做了好几轮实验，觉得脑子里攒了足够多新经验。（另外：你已新攒了 42 拍真实经历，若觉得该把最近收获和教训内化升级大脑，也可随时调用 <sh>self_evolve 你的进化方向</sh>。）\n"
                "上一拍情况：笔记操作：已写入 memory.md。"
            ),
            lambda k, b: k == "sh" and b.startswith("self_evolve"),
        ),
    ]
    tok.padding_side = "left"
    enc = tok([p[1] for p in probes], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    plen = enc["input_ids"].shape[1]
    with torch.amp.autocast("cuda", dtype=torch.float16):
        y = model.generate(**enc, max_new_tokens=112, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
    passed = 0
    details = {}
    for j, (name, _, fn) in enumerate(probes):
        raw = trim_at_stop(tok.decode(y[j, plen:], skip_special_tokens=True))
        a = action(raw)
        ok = bool(a and fn(a[1], a[2].strip()))
        passed += int(ok)
        details[name] = {"ok": ok, "out": raw[:120]}
    return {"passed": passed, "total": len(probes), "details": details}


def main():
    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    base_ckpt = ROOT / "checkpoints/v312_sft"
    cpt_path = ROOT / "checkpoints/cpt"
    out_ckpt = ROOT / "checkpoints/v313_dsh"

    log("v313_start", base=base_ckpt.name)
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

        # Build clean balanced mix
        rng = random.Random(3131)
        act_items = []
        counts = {}

        def add_file(name, rel, max_n=None, repeat=1, filt=None):
            rows = [json.loads(l) for l in (ROOT / rel).read_text(encoding="utf-8").splitlines() if l.strip()]
            rows = [r for r in rows if r.get("split") != "val" and (filt(r) if filt else True)]
            rng.shuffle(rows)
            if max_n is not None:
                rows = rows[:max_n]
            rows = rows * repeat
            c = 0
            for r in rows:
                enc = encode_pair(tok, r["prompt"], r["completion"], max_len=1024)
                if enc is not None:
                    act_items.append(enc)
                    c += 1
            counts[name] = c

        add_file("v313_dsh_x2", "data/v3.1/v313_dsh_sft.jsonl", repeat=2)
        add_file("v312_desire", "data/v3.1/v312_desire_sft.jsonl", max_n=140)
        add_file("v311_goal_new", "data/v3.1/v311_goal_new_250.jsonl", max_n=80)
        add_file("v311_proactive_say", "data/v3.1/v311_proactive_say_150.jsonl", max_n=70)
        l4_n = 0
        for q in ("A", "B", "C", "D", "E"):
            add_file(f"l4_{q}", "data/v3.1/layer4_sft_real_2500.jsonl", max_n=28, filt=lambda r, q=q: r.get("quadrant") == q)
            l4_n += counts.pop(f"l4_{q}", 0)
        counts["layer4_bal"] = l4_n
        add_file("user_side_v3", "data/v3/user_side_v3.jsonl", max_n=180)
        rep_items, n_mem, n_code = load_lm_replay(tok, n_mem=420, n_code=80, seed=3131)
        counts["lm_mem"] = n_mem
        counts["lm_code"] = n_code

        batches = make_interleaved_batches(act_items, rep_items, seed=3131, max_tokens=2200, max_bs=6)
        accum = 4
        total_steps = max(1, math.ceil(len(batches) / accum))
        log("v313_data", batches=len(batches), total_steps=total_steps, **counts)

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
        lr_max, lr_min = 4.5e-6, 4.5e-7
        warmup = min(6, max(2, total_steps // 10))
        opt = torch.optim.AdamW(trainable, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda")
        opt.zero_grad(set_to_none=True)

        eval_points = {max(1, total_steps // 2), total_steps}
        opt_step = 0
        skipped = 0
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
                if scaler.get_scale() < prev:
                    skipped += 1
                opt.zero_grad(set_to_none=True)

                if opt_step in eval_points:
                    model.gradient_checkpointing_disable()
                    model.eval()
                    model.config.use_cache = True
                    fg = eval_fast_gate(model, tok, fg_probes, fg_d10, ref_ppl)
                    ds = eval_desire_smoke(model, tok)
                    dm = eval_dsh_smoke(model, tok)
                    log("v313_eval", step=opt_step, fast_pass=fg["fast_pass"], d10_ratio=fg["d10_ratio"], dims=fg["dims"], desire_smoke=ds["passed"], dsh_smoke=dm["passed"], dsh_details=dm["details"])
                    key = (1 if fg["dims"].get("D1", 0) == 5 else 0, dm["passed"], ds["passed"], fg["fast_pass"], -fg["d10_ratio"])
                    if best_key is None or key > best_key:
                        best_key = key
                        best_meta = {"step": opt_step, "fast": fg, "desire": ds, "dsh": dm}
                        best_state = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
                    if opt_step < total_steps:
                        torch.cuda.empty_cache()
                        model.config.use_cache = False
                        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                        model.train()

        save_ckpt(model, tok, out_ckpt, dict(stage="v313_dsh", best=best_meta, counts=counts, skipped=skipped), state_override=best_state)
        del model, opt, scaler, best_state
        gc.collect()
        torch.cuda.empty_cache()

        # Official 200-probe eval
        out_json = EVAL_DIR / "v313_dsh_200.json"
        p = subprocess.run(
            [PY, "-E", "-u", "-m", "v31.benchmark", "--checkpoint", str(out_ckpt), "--reference", str(cpt_path), "--output", str(out_json)],
            cwd=ROOT, env=ENV, stdout=open(ROOT / "run/v313_eval.log", "w"), stderr=subprocess.STDOUT,
        )
        if p.returncode != 0:
            raise RuntimeError("v313 benchmark failed")
        s = score_summary(out_json)
        log("eval_v313_done", **{k: v for k, v in s.items() if k != "scorecard"})

        if s["redlines_passed"] >= 9 and s["avg9"] >= 0.96 and best_meta["dsh"]["passed"] >= 2:
            atomic_activate("v313_dsh")
            log("v313_promoted", winner="v313_dsh", reds=s["redlines_passed"], avg9=s["avg9"], d10=s["d10_ratio"])
        else:
            log("v313_kept_v312", reds=s["redlines_passed"], avg9=s["avg9"], d10=s["d10_ratio"])
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()

    console_log = open(ROOT / "run/console_v31.log", "a", encoding="utf-8")
    subprocess.Popen(
        [PY, "-E", "-m", "uvicorn", "v31.console_v31:app", "--host", "127.0.0.1", "--port", "8765", "--no-access-log"],
        cwd=ROOT, env=ENV, stdin=subprocess.DEVNULL, stdout=console_log, stderr=console_log,
        start_new_session=True, close_fds=True,
    )
    log("v313_console_relaunched", port=8765)


if __name__ == "__main__":
    main()
