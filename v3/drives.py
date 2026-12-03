import re
from collections import deque
from dataclasses import dataclass, field

NOISE = re.compile(r'(?i)(?<![a-z0-9])(?:[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ][0-9]{2}:[0-9]{2}:[0-9]{2}(?:[.,][0-9]+)?(?:Z|[+-][0-9]{2}:?[0-9]{2})?)?|[0-9]{2}:[0-9]{2}:[0-9]{2}|(?:pid|ppid)[ :=#]*[0-9]+|0x[a-f0-9]+|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|(?:[0-9]{1,3}[.]){3}[0-9]{1,3}(?::[0-9]+)?)(?![a-z0-9])')

def clip(x, lo=0., hi=1.):
    return max(lo, min(hi, x))

def denoise(s):
    return re.sub(r'[^a-z0-9一-鿿]+',' ',NOISE.sub(' ',s.casefold())).strip()

def grams(s):
    return {s[i:i+4] for i in range(len(s)-3)} if len(s)>=4 else ({s} if s else set())

@dataclass(frozen=True)
class Outcome:
    result: str = ''
    exit_code: int | None = None
    runtime_s: float = 0.0
    timed_out: bool = False
    truncated: bool = False
    kind: str = 'wait'
    command: str = ''
    artifact_digest: str = ''
    artifact_text: str = ''
    artifact_verified: bool = False

@dataclass
class Drives:
    curiosity_local: float = .6
    curiosity_global: float = .6
    boredom: float = .2
    unshared_value: float = 0.
    express: float = .2
    saturation: float = 0.
    focus: str = ''
    recent: deque = field(default_factory=lambda:deque(maxlen=5))
    previous_exit: dict = field(default_factory=dict)
    artifacts: set = field(default_factory=set)

    def update(self, dt_minutes, result, goal_id='', anchors=(), *, did_say=False, got_replied=False, got_scolded=False, ignored=False):
        tau=clip(dt_minutes/10.,.1,3.); kind=result.kind; idle=kind=='wait'; s=denoise(result.result); grams_now=grams(s) if not idle else set(); old=set().union(*self.recent)
        N=len(grams_now-old)/len(grams_now) if grams_now else 0.; self.recent.append(grams_now)
        words=tuple(x.casefold() for x in anchors if x.strip()); linked=lambda text:any(a in text.casefold() for a in words)
        key=(goal_id,result.command); prior=self.previous_exit.get(key); P=0.
        if goal_id and result.exit_code==0 and s and prior not in (0,None) and linked(result.command+' '+s): P=.8
        artifact=(goal_id,result.artifact_digest)
        if goal_id and P==0. and result.artifact_verified and result.artifact_digest and artifact not in self.artifacts and linked(result.artifact_text): P=.4
        if result.artifact_verified and result.artifact_digest: self.artifacts.add(artifact)
        if goal_id and result.command and result.exit_code is not None:
            if len(self.previous_exit)>=2048 and key not in self.previous_exit: self.previous_exit.pop(next(iter(self.previous_exit)))
            self.previous_exit[key]=result.exit_code
        C=0. if idle else clip(.05+result.runtime_s/25.+.65*result.timed_out+.25*result.truncated+.12*(result.exit_code not in (0,None)))
        G=clip(.3*N+.7*P-.2*C); changed=goal_id!=self.focus; self.focus=goal_id
        delta=-.35 if changed or G>=.40 else -.15 if idle else .25 if kind in ('sh','note') and G<.15 else 0.
        self.saturation=clip(self.saturation+delta)
        self.curiosity_local=clip(self.curiosity_local+(.12*G-.095*self.saturation)*tau+.21*changed)
        if idle: self.curiosity_global+=(.85-self.curiosity_global)*min(.8,max(0.,dt_minutes)*.045)
        else: self.curiosity_global=clip(self.curiosity_global+tau*(.02-.055*G))
        self.boredom=clip(self.boredom+tau*(.17*self.saturation-.35*G)-.1*changed)
        self.unshared_value=clip(self.unshared_value*(1-.055*tau)+(.72*P if P>=.4 else 0.))
        if got_replied and not got_scolded: self.unshared_value=max(.8,self.unshared_value)
        if did_say: self.unshared_value*=.1
        self.express=clip(self.express+tau*(.21*(.2-self.express)+.18*self.unshared_value)-.55*did_say-.30*(got_scolded or ignored))
        return dict(N_t=N,P_t=P,C_t=C,G_t=G,S_t=self.saturation,U_t=self.unshared_value,tau=tau,curiosity_local=self.curiosity_local,curiosity_global=self.curiosity_global,boredom=self.boredom,express=self.express)
