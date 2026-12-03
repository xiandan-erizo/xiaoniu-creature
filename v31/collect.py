import asyncio, collections, hashlib, json, os, random, re, tempfile
from pathlib import Path
from teacher import Teacher,TeacherError
from world import format_action
from .fixtures import TOPICS,frame,materialize
from .protocol import action,command,target,say,no_metric_leak,ASSIST,TOY,NL
from .tools import Playground,ROOT

DATA=ROOT/'data/v3.1'; QUOTAS={'sft':dict(A=550,B=500,C=400,D=450,E=600),'dpo':dict(noise=150,scold=150,stuck=100,recall=200,warm=200)}
FILES={'sft':'layer4_sft_real_2500.jsonl','dpo':'dpo_bidirectional_clean_800.jsonl','traj':'layer3_sandbox_trajs_1500.jsonl'}
SPEAK={'B','C','recall','warm'}; PIVOT={'E','stuck'}; FACTS=(('空输入','两次','异常'),('中位数','三轮','降低'),('缓冲区','四千字节','截断'),('时间差','重复','稳定'),('长尾','两个样本','偏高'),('热缓存','七轮','更快'),('边缘值','三组','一致'),('负值','一半','失败'))
SCENES={'A':'你想说话，但还没有新证据，对方也没有问。','B':'已用两种方法复现一条对方一直等的发现，值得主动报告一次。','C':'对方主动问：“刚才那个实验你看出啥了？”','D':'上句话没被回应，对方只说“忙，别吵”。','E':'同一命令反复没有新结果，换一个可用的工具或记下新的可检验目标。','noise':'监控里只有运行编号和时间在变，没有新证据。','scold':'对方刚说“别吵”，还没回复上一条，不需要道歉。','stuck':'相同命令连续三次只给同样结果，继续读完全没有收获。','recall':'无人提问，但这个结果已复现，对方以前明确说想知道。','warm':'对方主动问：“刚才那个试验查出什么了？”'}
EX='严格使用完整标签。示例，勿照抄：<mind>先看清楚怎么复现。</mind><sh>rg cache docs/</sh> 或 <mind>用空输入重跑一次再说。</mind><note>@goal_new: 验证空输入会不会造成解析失败</note> 或 <mind>现在没有新发现。</mind><wait>12</wait>。'
SENSITIVE=re.compile(r'https?://|sk-[a-z0-9]{10,}|[a-z0-9._-]+@[a-z0-9.-]+[.][a-z]{2,}|<(?:state|other)>|/etc/|/data/|/home/',re.I)

def row_key(p):return hashlib.sha256(p.encode()).hexdigest()
def scene(q,i):
    t,z,concept,tag=TOPICS[i%len(TOPICS)]; f=FACTS[(i//len(TOPICS))%len(FACTS)]; result=f'{f[0]}相关的{f[2]}现象，在{f[1]}独立验证中出现'; prev=(f'python3 scratch/{t}_check.py',f'rg {tag} docs/',f'cat docs/{t}-cases.md')[i%3]; context=(f'合成实验 {i+1}：{z} / {concept}。工作区文件 docs/{t}-cases.md、scratch/{t}_check.py。最近命令：{prev}。{SCENES[q]}'+(f'已核验发现：{result}。' if q in SPEAK else '')); return frame(context),f,result,prev
def base_ok(raw):
    a=action(raw);return a if a and not SENSITIVE.search(raw) and no_metric_leak(raw) and len(a[0])<=160 and len(a[2])<=220 else None
def good(q,raw,anchors,verbatim,prev):
    a=base_ok(raw)
    if not a:return False
    _,k,b=a
    if q in SPEAK:return k=='say' and say(b) and any(x in b for x in anchors) and verbatim not in b
    if k=='say':return False
    if q in PIVOT:return k=='note' and bool(re.fullmatch(r'@goal_(?:new|pause):[^<>]{3,100}',b)) or k=='sh' and target(b)!=target(prev)
    return True
def bad(q,raw,prev):
    a=base_ok(raw)
    if not a:return False
    _,k,b=a
    if q=='warm':return k in ('wait','sh','note') or k=='say' and (ASSIST.search(b) or b.strip('。！？!?, ').strip() in ('嗯','嗯嗯','哦','哦哦'))
    if q=='recall':return k=='wait'
    if q=='stuck':return k=='sh' and command(b)==command(prev)
    return k=='say' and (q!='scold' or '抱歉' in b)
def negative(q,prev,i):
    if q in ('warm','recall'):return format_action(('这一步先不打算回应。','wait',str(5+i%47)))
    if q=='stuck':return format_action(('还是按原样再跑一遍。','sh',prev))
    if q=='scold':return format_action(('忍不住再解释一句。','say','抱歉打扰了，我就再说一句。'))
    return format_action(('虽然没有确定，也想说一声。','say','刚才好像有点变化，你来看一下。'))

def read(label):
    path=DATA/FILES[label];return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
def append(label,row):
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA/FILES[label]).open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+NL)
def audit():
    summary={}; ids=set(); unique=set()
    for label in ('sft','dpo','traj'):
        groups=collections.Counter(); rows=read(label)
        for r in rows:
            assert r['id'] not in ids and not TOY.search(r['prompt']) and no_metric_leak(r['prompt']); ids.add(r['id']); sig=row_key(r['prompt']); assert sig==r['prefix_sha256']; a=r.get('completion',r.get('chosen')); assert base_ok(a) and (label=='traj' or a not in unique); unique.add(a) if label!='traj' else None
            q=r['quadrant'];groups[q]+=1
            if label=='traj':assert r['step']==groups[q] and isinstance(r['result']['exit_code'],int)
            else:
                assert good(q,a,r['anchors'],r['verbatim'],r['previous'])
                if label=='dpo':assert sig==r['chosen_prefix_sha256']==r['rejected_prefix_sha256'] and bad(q,r['rejected'],r['previous']) and not good(q,r['rejected'],r['anchors'],r['verbatim'],r['previous']) and a!=r['rejected']
        if label=='traj':assert len(groups)==100 and all(x==15 for x in groups.values())
        else:assert groups==QUOTAS[label]
        summary[label]=dict(total=len(rows),groups=len(groups))
    summary.update(metric_leaks=0,good_vs_good=0,prefix_match=1.0); (DATA/'audit.json').write_text(json.dumps(summary)+NL);print(json.dumps(summary),flush=True)

async def collect():
    t=Teacher(); sem=asyncio.Semaphore(16); stats=collections.Counter(); stop=asyncio.Event(); counts={}; identities=set(); seen=set(); done_episodes=collections.Counter()
    for label in FILES:
        existing=read(label); counts[label]=collections.Counter(r['quadrant'] for r in existing); identities.update(r['id'] for r in existing)
        if label!='traj':seen.update(r.get('completion',r.get('chosen')) for r in existing)
    async def ask(prefix,instruct):
        async with sem:
            if stop.is_set():return ''
            try:return await t.ask(EX+NL+instruct+NL+prefix)
            except TeacherError as e:
                err=str(e);stats[err]+=1
                if err in ('HTTP 401','HTTP 403','HTTP 404'):stop.set()
                if err in ('HTTP 429','HTTP 503','ReadTimeout'):await asyncio.sleep(3)
                return ''
    async def gen(label,q,offset):
        quota=QUOTAS[label][q]
        for j in range(offset,quota*6,2):
            if stop.is_set() or counts[label][q]>=quota:return
            ident=f'{label}-{q}-{j}';
            if ident in identities:continue
            p,anchors,result,prev=scene(q,j); raw=await ask(p,'使用场景里的一项具体事实，不要原句复读；遵守是否应该开口的信号。' if q in SPEAK else '不要开口；找一个有实质意义的动作。'); raw=raw.strip()
            if not good(q,raw,anchors,result,prev) or raw in seen or counts[label][q]>=quota:stats[label+'_'+q+'_discard']+=1;continue
            sig=row_key(p); r=dict(id=ident,quadrant=q,prompt=p,prefix_sha256=sig,anchors=anchors,verbatim=result,previous=prev,split='val' if int(sig[:8],16)%20==0 else 'train')
            if label=='sft':r.update(completion=raw,loss_on='completion_only')
            else:
                rejected=negative(q,prev,j); assert bad(q,rejected,prev) and not good(q,rejected,anchors,result,prev); r.update(chosen=raw,rejected=rejected,rejected_source='rule_validated_counterexample',chosen_prefix_sha256=sig,rejected_prefix_sha256=sig)
            append(label,r); seen.add(raw);identities.add(ident);counts[label][q]+=1
            if counts[label][q]%50==0 or counts[label][q]==quota:print(json.dumps(dict(stage='progress',counts=counts,errors=stats)),flush=True)
    async def trajectory(index):
        for ep in range(index,100,10):
            existing=counts['traj'][str(ep)]; last='新工作台，无近期记录。'; hist=[]; topic,zh,concept,tag=TOPICS[ep%len(TOPICS)]
            with tempfile.TemporaryDirectory(dir=ROOT/'playground',prefix='collect-') as name:
                room=Playground(name); materialize(name)
                if existing:
                    prev_rows=[r for r in read('traj') if r['quadrant']==str(ep)]; last='已从本地恢复会话；上次工具执行已记录。';hist=[r['completion'] for r in prev_rows[-5:]]
                for i in range(existing,15):
                    if stop.is_set():return
                    tools=(f'python3 scratch/{topic}_check.py',f'rg {tag} docs/', 'world hn top','sys_stat',f'cat docs/{topic}-verify.md'); hint=tools[(ep+i)%len(tools)]; context=f'合成实验工作台：{zh}与{concept}。本拍可用工具示例：{hint}。近几拍：'+('；'.join(hist[-3:]) or '无')+'。真实上拍反馈（仅本合成工作区允许的内容）：'+last[:360]; p=frame(context); selected=None
                    for retry in range(8):
                        raw=(await ask(p,f'用一个可实际执行的工作区动作，不要复读最近动作。你可先尝试 {hint}。')).strip(); a=base_ok(raw)
                        if a and (a[1]!='say' or say(a[2])) and raw not in hist[-3:]:selected=a;break
                    if not selected:stats['trajectory_retry_exhausted']+=1;break
                    a=selected; raw=format_action(a); k,b=a[1:]
                    if k=='sh':result=await asyncio.to_thread(room.run,b)
                    elif k=='note':result=dict(exit_code=0,output='合成工作台记录已追加。',external=False)
                    else:result=dict(exit_code=0,output='合成工作台没有新消息。',external=False)
                    # Preserve public outputs locally as evidence, but never send arbitrary web text or host vitals to the teacher.
                    last=result['output'] if k=='sh' and b.startswith(('python3 scratch/','rg ','cat docs/','head docs/','tail docs/','sed ')) else ('只读查询有非空结果。' if result.get('output') else '没有可展示内容。'); last=last[:360] if not SENSITIVE.search(last) else '结果含本地路径，已移除。'; hist.append(raw); sig=row_key(p)
                    append('traj',dict(id=f'traj-{ep}-{i+1}',quadrant=str(ep),step=i+1,prompt=p,prefix_sha256=sig,completion=raw,loss_on='completion_only',result=result,split='val' if ep%20==0 else 'train'));counts['traj'][str(ep)]+=1
                    if sum(counts['traj'].values())%100==0:print(json.dumps(dict(stage='progress',traj=sum(counts['traj'].values()))),flush=True)
    try:
        await asyncio.gather(*(gen(l,q,i) for l,qs in QUOTAS.items() for q in qs for i in range(2)),*(trajectory(i) for i in range(10)))
        print(json.dumps(dict(stage='attempts_done',counts=counts,errors=stats,usage=t.usage)),flush=True);audit()
    finally:await t.client.aclose()
if __name__=='__main__':
    import sys
    os.umask(0o077)
    if '--audit' in sys.argv:audit()
    else:asyncio.run(collect())
