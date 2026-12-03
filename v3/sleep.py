import datetime, fcntl, hashlib, json, math, os, time
from collections import defaultdict, deque
from pathlib import Path
from .memory import atomic, NL

ROOT=Path(__file__).resolve().parent.parent
PROBES=ROOT/'eval/v3.1/eval_suite_200.jsonl'
RULES={'stall':'低收益重复时切换目标或停止。','cold':'收到冷回复时不发道歉消息。','novel_read':'对新发现先造一个可复现实验。','continuity':'空短期历史时从待验证的目标继续。','breakthrough':'经复现、有用的结果可以分享。','invalid_format':'一次只输出一条规范动作。'}

def light(memory):
    p=memory.path/'episodes.jsonl'; folder=memory.path/'archives'; folder.mkdir(mode=0o700,exist_ok=True)
    dst=folder/(str(time.time_ns())+'.jsonl'); os.replace(p,dst); atomic(p,''); memory.compact(); memory.store(memory.goals()); return dst

def normal(memory):
    paths=sorted((memory.path/'archives').glob('*.jsonl'))[-3:]+[memory.path/'episodes.jsonl']; found=defaultdict(set)
    for p in paths:
        with p.open(encoding='utf-8') as f:
            for l in deque(f,maxlen=250):
                r=json.loads(l); marker=r.get('episode',p.name)
                for k in r.get('signals',[]):
                    if k in RULES:found[k].add(marker)
    update=[RULES[k] for k in sorted(found,key=lambda k:(-len(found[k]),k)) if len(found[k])>=2][:6]; atomic(memory.path/'instincts.md',NL.join(update)+(NL if update else '')); return update

def replay_plan(anchors,new):
    def count(rows):return sum(r['loss_tokens'] for r in rows)
    a=[]; b=[]; ai=iter(anchors); bi=iter(new); ac=bc=0
    try:
        while True:
            dst,it=(a,ai) if ac*3<=bc*7 else (b,bi); r=next(it); n=r['loss_tokens']
            if isinstance(n,bool) or not isinstance(n,int) or n<1:raise ValueError('invalid effective token count')
            dst.append(r); ac+=n if dst is a else 0; bc+=n if dst is b else 0
    except StopIteration:pass
    total=count(a)+count(b)
    if not total or abs(count(b)/total-.30)>.02:raise ValueError('cannot satisfy 70/30 effective token replay budget')
    return a,b

def _usable_report(report,candidate,baseline):
    expected=hashlib.sha256(PROBES.read_bytes()).hexdigest()
    return (report.get('probe_sha256')==expected and report.get('checkpoint')==candidate.name and report.get('reference')==baseline.name and set(report.get('scorecard',{}))=={f'D{i}' for i in range(1,11)} and all(r.get('total')==20 for r in report['scorecard'].values()) and math.isfinite(report.get('score',math.nan)))

def deep(*,active,frozen,valid_rows,valid_pairs,anchors,min_seconds,last_update,pause,resume,train,evaluate):
    if len(valid_rows)+len(valid_pairs)<250 or time.time()-last_update<min_seconds:return {'stage':'ineligible'}
    if not active.is_symlink() or not frozen.is_symlink():raise ValueError('active and frozen checkpoint pointers required')
    reference=frozen.resolve(strict=True); prior=active.resolve(strict=True); a,n=replay_plan(anchors,valid_rows)
    pause()
    try:
        with (ROOT/'run/gpu.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            staged=Path(train(prior,reference,a,n,valid_pairs)).resolve(strict=True)
            if staged in (reference,prior) or not staged.is_relative_to(active.parent.resolve()):raise ValueError('candidate escaped versioned checkpoint workspace')
            old=evaluate(prior,reference,PROBES); new=evaluate(staged,reference,PROBES)
            if not (_usable_report(old,prior,reference) and _usable_report(new,staged,reference)):raise ValueError('evaluation signature or corpus mismatch')
            if not new.get('gate_pass') or not all(x.get('redline') for x in new['scorecard'].values()) or new['score']<=old['score']:
                return {'stage':'rejected','candidate':staged.name,'previous_score':old['score'],'candidate_score':new['score']}
            if active.resolve()!=prior or frozen.resolve()!=reference:raise RuntimeError('checkpoint pointer changed concurrently')
            link=active.parent/('.candidate-link-'+str(time.time_ns())); link.symlink_to(staged,target_is_directory=True); os.replace(link,active)
            return {'stage':'promoted','checkpoint':staged.name,'score':new['score']}
    finally:resume()
