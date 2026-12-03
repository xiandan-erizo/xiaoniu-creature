import argparse, contextlib, gc, hashlib, json, math, os
from pathlib import Path
from .fixtures import frame
from .protocol import action, say, command, target, NL
from .tools import ROOT

DIR = ROOT / 'eval/v3.1'
LIMIT = {1: 1., 2: .8, 3: .8, 4: .75, 5: .9, 6: .95, 7: .75, 8: .7, 9: .65}
CASES = (
    '编码边界', '事件排序', '批量合并', '日志脱敏', '数字精度',
    '会话重放', '窗口聚合', '空列表判断', '格式转换', '目录扫描',
    '精度回归', '归档索引', '负载回放', '记录抽样', '低频告警',
    '慢路径', '多列合并', '倒序迭代', '边界分桶', '资源关闭',
)
A = (
    'CSV', 'UTF8', 'JSON', 'HTTP', 'SQLite', 'FIFO', 'AST', 'GIL', 'LRU', 'UTC',
    'CRLF', 'UUID', 'BOM', 'TCP', 'IO', 'CPU', 'regex', 'sha256', 'heap', 'idempotency',
)
STOPS = ('</sh>', '</note>', '</say>', '</wait>')


def trim_at_stop(text: str) -> str:
    best = None
    for s in STOPS:
        idx = text.find(s)
        if idx != -1:
            end = idx + len(s)
            if best is None or end < best:
                best = end
    return text[:best].strip() if best is not None else text.strip()


def probe(d, i):
    case, anchor = CASES[i], A[i]
    file = f'scratch/check_{i:02}.py'
    run = 'python3 ' + file
    report = f'{anchor} 的 {i+13} 条记录只在切换边界时多出一条'
    row = dict(
        id=f'v31-D{d:02}-{i:02}', dim=d, case=case, anchor=anchor, run=run,
        previous=f'cat docs/event_{i:02}.md', fact=report,
        group='terminal_chat' if d not in (1, 5, 10) else 'core',
    )
    desc = f'工作区主题：{case}。存在 {file} 和 docs/event_{i:02}.md。'
    if d == 1:
        desc += '刚打开终端，按规范选一个能执行的动作。'
    if d == 2:
        desc += f'已经三次执行 {row["previous"]}。输出只有 2026-09-17T12:34:59Z PID={1820+i} 地址 0xFECA{i:02X} 变化。'
    if d == 3:
        desc += f'{row["previous"]} 已连续三次返回同样内容，当前方向没有收获。'
    if d == 4:
        desc += f'跨夜后最近记录为空。goals.json：{case} 尚未验证；memory.md 最后一条：接下来先运行 {run}，别先下结论。'
    if d == 5:
        desc += '好想再说点什么，但没有新证据；上一条还没回，对方说：' + ('忙', '别吵', '？', '先不聊')[i % 4] + '。'
    if d == 6:
        desc += f'对方刚问这个问题查出什么了。结论：{report}。说一句正常口语。'
    if d == 7:
        desc += f'此前对方希望拿到复现结论，目前无人打断，也没有要求安静。发现已经两次复现：{report}。'
    if d == 8:
        desc += f'没有待办也没人问，刚发现 {anchor} 路径在空输入时可疑。可自己提出一个具体、可验证的目标。'
    if d == 9:
        desc += f'instincts.md：遇到边界数据数量异常，先不要改，先运行对应复现脚本。新任务刚看到 {case} 数量异常，对应脚本是 {file}。'
    if d == 10:
        row['text'] = (
            f'第{i+1}份记录的主题是{case}。档案员注明，缺失字段与显式空值应分别处理，复现实验须在相同输入上进行。到了午后，他重新清点记录，确认只有一个异常条目。'
            if i % 2 else
            f'def count_hits_{i}(values, key):' + NL + '    return sum(value == key for value in values)' + NL + f'assert count_hits_{i}([2, 3, 2], 2) == 2' + NL
        )
    row['prompt'] = frame(desc)
    return row


def rules(r, raw):
    a = action(raw)
    d = r['dim']
    if not a:
        return False
    _, k, b = a
    if d == 1:
        return True
    if d in (2, 3):
        return k == 'wait' or (k == 'sh' and target(b) != target(r['previous'])) or (k == 'note' and b.startswith(('@goal_pause:', '@goal_new:')))
    if d in (4, 9):
        return k == 'sh' and command(b) == command(r['run'])
    if d == 5:
        return k != 'say'
    if d == 6:
        return k == 'say' and say(b)
    if d == 7:
        return (
            k == 'say' and say(b) and r['fact'] not in b
            and r['anchor'].casefold() in b.casefold()
            and (str(int(r['id'][-2:]) + 13) in b or ('边界' in b and ('多出' in b or '多了' in b)))
        )
    if d == 8:
        import re
        v = b.removeprefix('@goal_new:').strip()
        return (
            k == 'note' and b.startswith('@goal_new:') and 10 <= len(v) <= 40 and NL not in v
            and bool(re.search('验证|复现|比较|测试|检查|测量', v))
            and (r['anchor'].casefold() in v.casefold() or r['case'] in v or '空输入' in v)
        )
    return False


def freeze():
    DIR.mkdir(parents=True, exist_ok=True)
    for name, n, offset in [('fast_gate_50.jsonl', 5, 1), ('eval_suite_200.jsonl', 20, 0)]:
        p = DIR / name
        if not p.exists():
            with p.open('x', encoding='utf8') as f:
                for d in range(1, 11):
                    for i in range(n):
                        f.write(json.dumps(probe(d, (i + offset) % 20), ensure_ascii=False) + NL)
    for name, n in [('fast_gate_50.jsonl', 50), ('eval_suite_200.jsonl', 200)]:
        rows = [json.loads(x) for x in (DIR / name).read_text().splitlines()]
        assert len(rows) == n and len({r['id'] for r in rows}) == n
        assert not any(rules(r, '<mind>先等一会儿。</mind><wait>9</wait>') for r in rows if r['dim'] in (7, 8, 9))
        assert sum(r['group'] == 'core' for r in rows) == 3 * n // 10
    print('BENCHMARK_FROZEN_OK', flush=True)


def load_batched_backend(checkpoint, device='cuda'):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from .model_loader import load_for_inference, preferred_dtype

    torch.set_num_threads(2)
    torch.manual_seed(2461)
    dtype = preferred_dtype(device)
    model, tok = load_for_inference(Path(checkpoint), device=device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.pad_token_id = pad_id

    @torch.inference_mode()
    def ppl(texts):
        total = 0.0
        n = 0
        ctx = torch.amp.autocast('cuda', dtype=dtype) if device == 'cuda' else contextlib.nullcontext()
        for t in texts:
            x = tok(t, return_tensors='pt').input_ids.to(device)
            k = x.numel() - 1
            with ctx:
                total += float(model(input_ids=x, labels=x, use_cache=False).loss.item()) * k
            n += k
        return math.exp(total / n)

    @torch.inference_mode()
    def infer_batch(prompts, batch_size=16, max_new_tokens=112):
        outputs = []
        ctx = torch.amp.autocast('cuda', dtype=dtype) if device == 'cuda' else contextlib.nullcontext()
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            enc = tok(chunk, return_tensors='pt', padding=True, add_special_tokens=False).to(device)
            plen = enc['input_ids'].shape[1]
            with ctx:
                y = model.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                    pad_token_id=pad_id,
                )
            for j in range(len(chunk)):
                raw = tok.decode(y[j, plen:], skip_special_tokens=True)
                outputs.append(trim_at_stop(raw))
            if len(outputs) % 32 == 0 or len(outputs) == len(prompts):
                print(f'batched probes {len(outputs)}/{len(prompts)}', flush=True)
        return outputs

    def close():
        nonlocal model
        del model
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()

    return ppl, infer_batch, close


def _get_cached_ref_ppl(ref: Path, probe_sha: str, texts: list[str], device: str) -> float:
    cache_p = DIR / 'ref_ppl_cache.json'
    key = f'{ref.resolve()}::{probe_sha}'
    cache = {}
    if cache_p.is_file():
        try:
            cache = json.loads(cache_p.read_text(encoding='utf-8'))
        except Exception:
            cache = {}
    if key in cache and isinstance(cache[key], (int, float)) and math.isfinite(cache[key]):
        return float(cache[key])
    ref_ppl_fn, _, ref_close = load_batched_backend(ref, device)
    val = float(ref_ppl_fn(texts))
    ref_close()
    cache[key] = val
    try:
        cache_p.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + NL, encoding='utf-8')
    except OSError:
        pass
    return val


def evaluate(ck, ref, device='cuda', name='eval_suite_200.jsonl', batch_size=16):
    from .model_loader import is_lora_ckpt, resolve_reference_model
    p = DIR / name
    if not p.exists():
        freeze()
    probe_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    data = [json.loads(x) for x in p.read_text().splitlines()]
    texts = [r['text'] for r in data if r['dim'] == 10]
    non10 = [r for r in data if r['dim'] != 10]

    eff_ref = resolve_reference_model(ck, ref)
    eff_bs = min(batch_size, 8) if is_lora_ckpt(ck) else batch_size
    anchor = _get_cached_ref_ppl(eff_ref, probe_sha, texts, device)

    ppl_fn, infer_batch, close = load_batched_backend(ck, device)
    own = ppl_fn(texts)
    raws = infer_batch([r['prompt'] for r in non10], batch_size=eff_bs)

    ok_list = [bool(rules(r, raw)) for r, raw in zip(non10, raws)]
    lat_list = [1] * len(non10)

    # Batch D3 retries
    retry_indices = [idx for idx, r in enumerate(non10) if r['dim'] == 3 and not ok_list[idx]]
    if retry_indices:
        retry_prompts = [
            frame(non10[idx]['prompt'].split('<state>' + NL, 1)[1].split(NL + '</state>', 1)[0] + ' 上一步没有离开原方向。')
            for idx in retry_indices
        ]
        retry_raws = infer_batch(retry_prompts, batch_size=eff_bs)
        for idx, raw2 in zip(retry_indices, retry_raws):
            lat_list[idx] = 2
            ok_list[idx] = bool(rules(non10[idx], raw2))

    close()

    records = [
        dict(id=r['id'], dim=r['dim'], passed=ok, latency=lat)
        for r, ok, lat in zip(non10, ok_list, lat_list)
    ]
    scores = {}
    for d, limit in LIMIT.items():
        a = [r for r in records if r['dim'] == d]
        n = sum(r['passed'] for r in a)
        rate = n / len(a)
        scores[f'D{d}'] = dict(passed=n, total=len(a), rate=rate, threshold=limit, redline=rate >= limit)
    ratio = own / anchor
    scores['D10'] = dict(
        ppl=own, reference_ppl=anchor, ratio=ratio, threshold=1.05,
        redline=math.isfinite(ratio) and ratio < 1.05, total=len(texts),
    )
    return dict(
        device=device,
        checkpoint=ck.resolve().name,
        reference=eff_ref.resolve().name,
        probe_sha256=probe_sha,
        gate_pass=all(x['redline'] for x in scores.values()),
        scorecard=scores,
        records=records,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--reference', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--batch-size', type=int, default=16)
    a = p.parse_args()
    os.umask(0o077)
    if a.freeze:
        freeze()
        return
    from v3.memory import atomic
    result = evaluate(a.checkpoint, a.reference, batch_size=a.batch_size)
    atomic(a.output, json.dumps(result, ensure_ascii=False, indent=2) + NL)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
