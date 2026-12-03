"""Unified model loader & LoRA checkpoint manager for Creature (0.8B full + 4B/9B LoRA, V100 FP16 & PRO6000 BF16)."""
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

# Targets 100% of Qwen3.5 text backbone linears (Gated Attention + Gated DeltaNet + MLP),
# while strictly excluding model.visual.* and lm_head.
QWEN35_TEXT_LORA_REGEX = (
    r"model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj))"
)


def preferred_dtype(device: str = "cuda") -> torch.dtype:
    if device != "cuda" or not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def is_lora_ckpt(path: Path) -> bool:
    p = Path(path).resolve()
    return (p / "adapter_config.json").is_file()


def read_ckpt_meta(path: Path) -> dict:
    p = Path(path).resolve()
    meta_p = p / "creature_meta.json"
    if meta_p.is_file():
        try:
            d = json.loads(meta_p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    ac_p = p / "adapter_config.json"
    if ac_p.is_file():
        try:
            ac = json.loads(ac_p.read_text(encoding="utf-8"))
            base = ac.get("base_model_name_or_path") or ""
            if base:
                return {"base_model": base, "reference_model": base}
        except Exception:
            pass
    return {}


def resolve_base_model(path: Path) -> Path:
    meta = read_ckpt_meta(path)
    base = meta.get("base_model")
    if base:
        return Path(base).resolve()
    return Path(path).resolve()


def resolve_reference_model(ckpt_path: Path, default_ref: Path) -> Path:
    meta = read_ckpt_meta(ckpt_path)
    ref = meta.get("reference_model") or meta.get("base_model")
    if ref and Path(ref).exists():
        return Path(ref).resolve()
    return Path(default_ref).resolve()


def _load_tokenizer(path: Path):
    p = Path(path).resolve()
    tok_src = p if (p / "tokenizer_config.json").is_file() else resolve_base_model(p)
    tok = AutoTokenizer.from_pretrained(tok_src, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def load_for_inference(ckpt_path: Path, device: str = "cuda"):
    """Load either a legacy full checkpoint or a LoRA checkpoint (merged in-place for zero inference overhead)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    p = Path(ckpt_path).resolve()
    dtype = preferred_dtype(device)
    tok = _load_tokenizer(p)

    if is_lora_ckpt(p):
        base_path = resolve_base_model(p)
        base = Qwen3_5ForConditionalGeneration.from_pretrained(
            base_path,
            dtype=dtype,
            local_files_only=True,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        peft_m = PeftModel.from_pretrained(base, p, local_files_only=True)
        model = peft_m.merge_and_unload()
        model = model.to(device).eval()
    else:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            p,
            dtype=dtype,
            local_files_only=True,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).to(device).eval()
    return model, tok


def load_for_lora_training(
    ckpt_or_base: Path,
    *,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
):
    """Load frozen FP16/BF16 base + trainable FP32 LoRA adapter (~20GB total VRAM for 9B on V100!)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    p = Path(ckpt_or_base).resolve()
    dtype = preferred_dtype("cuda")
    tok = _load_tokenizer(p)
    base_path = resolve_base_model(p) if is_lora_ckpt(p) else p

    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_path,
        dtype=dtype,
        local_files_only=True,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to("cuda")
    for param in base.parameters():
        param.requires_grad_(False)
    base.config.use_cache = False

    if is_lora_ckpt(p):
        model = PeftModel.from_pretrained(base, p, is_trainable=True, local_files_only=True)
    else:
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=QWEN35_TEXT_LORA_REGEX,
        )
        model = get_peft_model(base, lcfg)

    # Keep ONLY trainable LoRA weights in FP32 when running on FP16 GPUs (V100 GradScaler stability)
    if dtype == torch.float16:
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.float()

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()

    meta = {
        "base_model": str(base_path),
        "reference_model": str(base_path),
        "dtype": str(dtype),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
    }
    return model, tok, meta


def get_adapter_state_cpu(peft_model) -> dict:
    return {
        k: v.detach().cpu().clone()
        for k, v in peft_model.state_dict().items()
        if "lora_" in k
    }


def load_adapter_state(peft_model, state_cpu: dict):
    with torch.no_grad():
        cur = peft_model.state_dict()
        for k, v in state_cpu.items():
            if k in cur:
                cur[k].copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))


def save_lora_ckpt(peft_model, tok, out_dir: Path, meta: dict, adapter_state_override: dict | None = None):
    """Atomically save a compact LoRA checkpoint (~150-250MB) + tokenizer + creature_meta.json."""
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}-", dir=out_dir.parent))
    try:
        os.chmod(tmp, 0o700)
        if adapter_state_override is not None:
            load_adapter_state(peft_model, adapter_state_override)
        peft_model.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        meta_out = dict(meta)
        meta_out["is_lora"] = True
        (tmp / "creature_meta.json").write_text(
            json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if out_dir.exists():
            shutil.rmtree(out_dir)
        os.replace(tmp, out_dir)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
