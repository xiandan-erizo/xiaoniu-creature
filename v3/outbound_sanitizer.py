import math

# Selection, not best-effort redaction: arbitrary text never enters the outbound frame.
ENUMS={'kind':('sh','note','say','wait'),'reason':('invalid_format','repeat','stall','cold','normal','invalid_action'),'tool':('room_read','lab','note','say','wait'),'posture':('idle','generic_chat','scolded','ignored')}
METRICS=('N_t','P_t','G_t','S_t','U_t','boredom','express','curiosity_local','curiosity_global')

def sanitize(frame):
    if any(frame.get(k) for k in ('human_text','human_message','private_dependent','memory_hit','goal_from_private','private_chat','retrieved_text')):
        return None
    out={}
    for k in METRICS:
        x=frame.get(k)
        if type(x) in (int,float) and math.isfinite(x):out[k]=round(max(0.,min(1.,x)),2)
    for k,values in ENUMS.items():
        if frame.get(k) in values:out[k]=frame[k]
    return out or None

def sample_class(*,failed,unit_draw):
    if failed:return 'failure'
    return 'normal' if 0<=unit_draw<.05 else None

def balanced(rows,limit):
    failures=[r for r in rows if r.get('selection')=='failure']; normal=[r for r in rows if r.get('selection')=='normal']
    groups=min(len(failures)//4,len(normal),limit//5)
    return failures[-4*groups:]+normal[-groups:] if groups else []
