import json, os, re, tempfile
from pathlib import Path

NL=chr(10)
DIRECTIVE=re.compile(r'@goal_(new|pause|resume|drop|done):[ ]*([^<>]{1,180})')
ID=re.compile(r'g[0-9]{4,8}')

def atomic(path,value):
    fd,p=tempfile.mkstemp(prefix='.'+path.name+'-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f: f.write(value)
        os.replace(p,path)
    finally: Path(p).unlink(missing_ok=True)

class Memory:
    def __init__(self,path):
        self.path=Path(path); self.path.mkdir(parents=True,exist_ok=True,mode=0o700)
        if self.path.is_symlink() or self.path.stat().st_mode&0o077: raise ValueError('state directory must be private')
        for n,v in [('episodes.jsonl',''),('memory.md',''),('goals.json','[]'),('instincts.md','')]:
            try:
                fd=os.open(self.path/n,os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_WRONLY,0o600)
                with os.fdopen(fd,'w',encoding='utf-8') as f: f.write(v)
            except FileExistsError: pass
    def read(self,name):
        fd=os.open(self.path/name,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,encoding='utf-8') as f:return f.read()
    def goals(self):return json.loads(self.read('goals.json'))
    def store(self,rows):atomic(self.path/'goals.json',json.dumps(rows,ensure_ascii=False,indent=2)+NL)
    def active(self):return next((g for g in self.goals() if g['status']=='active'),None)
    def log(self,row):
        fd=os.open(self.path/'episodes.jsonl',os.O_APPEND|os.O_WRONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,'a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+NL)
    def compact(self,new=''):
        old='' if new.startswith('replace:') else self.read('memory.md'); new=new.removeprefix('replace:')
        out=[]; budget=400
        for s in reversed([v.strip() for v in (old+NL+new).splitlines() if v.strip()][-10:]):
            if budget<2:break
            s=s[:budget-1]; out.append(s); budget-=len(s)+1
        atomic(self.path/'memory.md',NL.join(reversed(out))+(NL if out else ''))
    def note(self,text,origin='self'):
        s=text.strip(); m=DIRECTIVE.fullmatch(s)
        if not m:
            if s.startswith('@goal_'):return '[system] 无效目标指令；每拍仅一行'
            self.compact(s); return '执念本已更新'
        action,val=m.groups(); rows=self.goals()
        if action=='new':
            if origin not in ('self','shared') or len(rows)>=200 or any(g['text']==val and g['status'] in ('active','paused') for g in rows):return '[system] 新目标与现有目标重复或超限'
            for g in rows:
                if g['status']=='active':g['status']='paused'
            ident=f'g{len(rows)+1:04}'; rows.append(dict(id=ident,text=val,origin=origin,interest=.6,progress=0.,status='active',attempts=0,evidence=[])); self.store(rows); return '[system] 已创建 '+ident
        g=next((g for g in rows if ID.fullmatch(val) and g['id']==val),None)
        if not g or g['status'] in ('done','dropped'):return '[system] 目标不存在或已关闭'
        if action=='done' and not any(e['P_t']>=.4 for e in g['evidence']):return f'[system] {val} 尚无实证产出，不能口头宣布完成'
        if action=='resume':
            for x in rows:
                if x['status']=='active':x['status']='paused'
        g['status']={'pause':'paused','resume':'active','drop':'dropped','done':'done'}[action]; self.store(rows); return '[system] 目标已更新 '+val
    def evidence(self,goal_id,tick,progress,provenance):
        rows=self.goals(); g=next((x for x in rows if x['id']==goal_id and x['status']=='active'),None)
        if not g:return
        g['attempts']+=1
        if progress in (.4,.8) and provenance and not any(x['tick']==tick for x in g['evidence']):
            g['progress']=min(1.,g['progress']+progress); g['evidence']=(g['evidence']+[dict(tick=tick,P_t=progress,provenance=provenance[:120])])[-32:]
        self.store(rows)
