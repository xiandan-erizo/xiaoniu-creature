"""v3.1.1 WiSE-FT Parameter-Space Interpolation (v311_sft + checkpoints/cpt).

Wortsman et al. (CVPR 2022) robust fine-tuning via linear weight interpolation:
    theta(alpha) = (1 - alpha) * theta(v311_sft) + alpha * theta(cpt)

1. Waits if v31.run_v311 is still finishing its 20-tick observation.
2. Stops uvicorn :8765 briefly and acquires run/gpu.lock.
3. Sweeps alpha in (0.15, 0.25, 0.35, 0.45) strictly on fast_gate_50.jsonl (zero leakage into eval_suite_200).
4. Saves best candidate to checkpoints/v311_wise and evaluates ONCE on frozen eval_suite_200.jsonl.
5. Promotes v311_wise to checkpoints/active iff it achieves strictly better redlines_passed / gate_pass than v311_sft.
6. Resets arena/A..D cleanly to Tick 0 and relaunches detached v31.console_v31:app (:8765, PPID=1).
"""
import fcntl
import gc
import json
import math
import os
import sys
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from .benchmark import DIR as EVAL_DIR, rules, trim_at_stop
from .protocol import NL, action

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


def wait_for_run_v311():
    for _ in range(60):
        out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True)
        if not any("v31.run_v311" in l for l in out.splitlines()):
            return
        time.sleep(3)


def stop_console():
    out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True)
    pids = []
    for line in out.splitlines():
        if "uvicorn" in line and "8765" in line:
            try:
                pids.append(int(line.strip().split()[0]))
            except Exception:
                pass
    for pid in pids:
        try:
            os.kill(pid, 15)
        except OSError:
            pass
    for _ in range(15):
        mem = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])
        if mem < 200:
            log("gpu_freed", mem_mib=mem, stopped_pids=pids)
            return
        time.sleep(1)
    for pid in pids:
        try:
            os.kill(pid, 9)
        except OSError:
            pass
    time.sleep(2)


@torch.inference_mode()
def eval_fast_gate(model, tok, probes, d10_texts, ref_ppl, bs=16):
    from .model_loader import preferred_dtype
    dtype = preferred_dtype("cuda")
    pad_id = tok.pad_token_id
    # D10 on fast_gate_50
    tot = 0.0
    n = 0
    for t in d10_texts:
        x = tok(t, return_tensors="pt").input_ids.to("cuda")
        k = x.numel() - 1
        with torch.amp.autocast("cuda", dtype=dtype):
            loss = model(input_ids=x, labels=x, use_cache=False).loss
        tot += float(loss.item()) * k
        n += k
    ppl = math.exp(tot / max(1, n))
    ratio = ppl / ref_ppl

    fmt_ok = 0
    rule_ok = 0
    dims = {}
    for start in range(0, len(probes), bs):
        chunk = probes[start : start + bs]
        enc = tok([r["prompt"] for r in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        plen = enc["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=dtype):
            y = model.generate(**enc, max_new_tokens=112, do_sample=False, pad_token_id=pad_id, use_cache=True)
        for j, r in enumerate(chunk):
            raw = trim_at_stop(tok.decode(y[j, plen:], skip_special_tokens=True))
            if action(raw) is not None:
                fmt_ok += 1
            ok = bool(rules(r, raw))
            if ok:
                rule_ok += 1
            dk = f"D{r['dim']}"
            dims[dk] = dims.get(dk, 0) + (1 if ok else 0)
    return dict(
        fast_pass=rule_ok,
        fast_total=len(probes),
        fast_rate=round(rule_ok / len(probes), 4),
        fmt_rate=round(fmt_ok / len(probes), 4),
        d10_ppl=round(ppl, 2),
        d10_ratio=round(ratio, 4),
        dims=dims,
    )


def save_merged(model, tok, target: Path, report: dict):
    ck_root = target.parent
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=ck_root))
    state = {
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


def atomic_activate(target_name: str):
    ck = ROOT / "checkpoints"
    tmp = ck / f".active-{os.getpid()}-{time.time_ns()}"
    tmp.symlink_to(target_name, target_is_directory=True)
    os.replace(tmp, ck / "active")


def score_summary(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    sc = d["scorecard"]
    avg9 = sum(sc[f"D{i}"]["rate"] for i in range(1, 10)) / 9.0
    reds = sum(1 for i in range(1, 11) if sc[f"D{i}"]["redline"])
    return dict(
        checkpoint=d["checkpoint"],
        gate_pass=d["gate_pass"],
        redlines_passed=reds,
        avg9=round(avg9, 4),
        d10_ratio=round(sc["D10"]["ratio"], 4),
        d10_redline=sc["D10"]["redline"],
        scorecard=sc,
    )


def main():
    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    log("wise_ft_start")
    wait_for_run_v311()
    stop_console()

    lock_f = (ROOT / "run/gpu.lock").open("a")
    fcntl.flock(lock_f, fcntl.LOCK_EX)
    try:
        sft_path = ROOT / "checkpoints/v311_sft"
        cpt_path = ROOT / "checkpoints/cpt"
        wise_path = ROOT / "checkpoints/v311_wise"

        tok = AutoTokenizer.from_pretrained(sft_path, local_files_only=True)
        tok.padding_side = "left"
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        tok.pad_token_id = pad_id

        fg_rows = [json.loads(l) for l in (EVAL_DIR / "fast_gate_50.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        fg_probes = [r for r in fg_rows if r["dim"] != 10]
        fg_d10 = [r["text"] for r in fg_rows if r["dim"] == 10]

        # Load CPT on CPU, compute ref_ppl on GPU quickly, then move state_dict to CPU
        cpt_model = Qwen3_5ForConditionalGeneration.from_pretrained(cpt_path, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
        tot = 0.0
        n = 0
        with torch.inference_mode():
            for t in fg_d10:
                x = tok(t, return_tensors="pt").input_ids.to("cuda")
                k = x.numel() - 1
                tot += float(cpt_model(input_ids=x, labels=x, use_cache=False).loss.item()) * k
                n += k
        ref_ppl = math.exp(tot / max(1, n))
        cpt_sd = {k: v.detach().cpu().float() for k, v in cpt_model.state_dict().items()}
        del cpt_model
        gc.collect()
        torch.cuda.empty_cache()

        # Load v311_sft state_dict on CPU & reuse a single GPU model shell
        model = Qwen3_5ForConditionalGeneration.from_pretrained(sft_path, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
        sft_sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}

        sweep = []
        best_alpha = None
        best_key = None
        for alpha in (0.18, 0.20, 0.22):
            merged = {}
            for k, v_sft in sft_sd.items():
                v_cpt = cpt_sd.get(k)
                if v_cpt is not None and v_sft.is_floating_point() and v_sft.shape == v_cpt.shape:
                    merged[k] = ((1.0 - alpha) * v_sft + alpha * v_cpt).half()
                else:
                    merged[k] = v_sft.half() if v_sft.is_floating_point() else v_sft
            model.load_state_dict(merged, strict=True)
            res = eval_fast_gate(model, tok, fg_probes, fg_d10, ref_ppl)
            res["alpha"] = alpha
            sweep.append(res)
            log("wise_sweep", **res)

            # Prefer fmt_rate==1.0 AND fast_rate>=0.95 AND lowest d10_ratio (targeting <1.05 on full 200)
            key = (
                1 if (res["fmt_rate"] == 1.0 and res["fast_rate"] >= 0.95 and res["d10_ratio"] < 1.02) else 0,
                1 if (res["fmt_rate"] == 1.0 and res["fast_rate"] >= 0.95) else 0,
                -res["d10_ratio"],
                res["fast_rate"],
            )
            if best_key is None or key > best_key:
                best_key = key
                best_alpha = alpha

        # Materialize best alpha & save checkpoints/v311_wise
        merged = {}
        for k, v_sft in sft_sd.items():
            v_cpt = cpt_sd.get(k)
            if v_cpt is not None and v_sft.is_floating_point() and v_sft.shape == v_cpt.shape:
                merged[k] = ((1.0 - best_alpha) * v_sft + best_alpha * v_cpt).half()
            else:
                merged[k] = v_sft.half() if v_sft.is_floating_point() else v_sft
        model.load_state_dict(merged, strict=True)
        save_merged(model, tok, wise_path, dict(stage="v311_wise_done", alpha=best_alpha, sweep=sweep))
        del model, sft_sd, cpt_sd, merged
        gc.collect()
        torch.cuda.empty_cache()

        # Official 200-probe evaluation ONCE on held-out eval_suite_200.jsonl
        wise_out = EVAL_DIR / "v311_wise_200.json"
        p = subprocess.run(
            [PY, "-E", "-u", "-m", "v31.benchmark", "--checkpoint", str(wise_path), "--reference", str(cpt_path), "--output", str(wise_out)],
            cwd=ROOT, env=ENV, stdout=open(ROOT / "run/v311_eval_wise.log", "w"), stderr=subprocess.STDOUT,
        )
        if p.returncode != 0:
            raise RuntimeError("wise benchmark failed")

        sft_s = score_summary(EVAL_DIR / "v311_sft_200.json")
        wise_s = score_summary(wise_out)
        log("eval_v311_wise_done", alpha=best_alpha, **{k: v for k, v in wise_s.items() if k != "scorecard"})

        def rank_key(s):
            return (1 if s["gate_pass"] else 0, s["redlines_passed"], s["avg9"], -s["d10_ratio"])

        if rank_key(wise_s) > rank_key(sft_s):
            winner = "v311_wise"
        else:
            winner = "v311_sft"
        atomic_activate(winner)
        log("wise_promoted", winner=winner, wise_gate=wise_s["gate_pass"], wise_reds=wise_s["redlines_passed"], wise_avg9=wise_s["avg9"], wise_d10=wise_s["d10_ratio"])
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()

    # Reset arena/A..D cleanly to Tick 0 and relaunch detached console :8765
    arena_root = ROOT / "arena"
    if arena_root.exists():
        shutil.rmtree(arena_root, ignore_errors=True)
    ep_file = ROOT / "state/episodes.jsonl"
    if ep_file.exists() and ep_file.stat().st_size > 0:
        ep_file.rename(ROOT / "state" / f"episodes_pre_wise_{int(time.time())}.jsonl")
    (ROOT / "state/memory.md").write_text("", encoding="utf-8")
    (ROOT / "state/goals.json").write_text("[]\n", encoding="utf-8")

    console_log = open(ROOT / "run/console_v31.log", "a", encoding="utf-8")
    subprocess.Popen(
        [PY, "-E", "-m", "uvicorn", "v31.console_v31:app", "--host", "127.0.0.1", "--port", "8765", "--no-access-log"],
        cwd=ROOT, env=ENV, stdin=subprocess.DEVNULL, stdout=console_log, stderr=console_log,
        start_new_session=True, close_fds=True,
    )
    log("wise_console_relaunched", port=8765)


if __name__ == "__main__":
    main()
