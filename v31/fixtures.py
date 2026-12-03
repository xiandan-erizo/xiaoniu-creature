from pathlib import Path
from .protocol import HEADER, NL
TOPICS=(('parse','解析','空行','json'),('queue','队列','背压','queue'),('cache','缓存','命中率','lru'),('batch','批处理','尾延迟','chunk'),('retry','重试','退避','retry'),('disk','存储','原子替换','rename'),('time','时钟','单调时间','monotonic'),('stats','统计','分位数','quantile'),('sort','排序','稳定性','stable'),('schema','校验','可选字段','schema'),('buffer','缓冲','刷新','flush'),('unicode','字符','规范化','normalize'),('stream','流式读取','截断','stream'))
GUIDES=(('cases','先构造最小输入，至少测常见路径、空值和边缘值。'),('measure','分别记录冷启动和预热结果；固定输入大小，记录样本数和中位数。'),('review','出现异常先收集可重现的命令、预期和实际返回；只修改一个变量。'),('verify','先检查正确性，再比较性能；比较前保留一份预期结果，确认样本一致。'))

def materialize(home):
    home=Path(home); (home/'docs').mkdir(parents=True,exist_ok=True); (home/'scratch').mkdir(exist_ok=True)
    for topic,zh,concept,tag in TOPICS:
        for section,text in GUIDES:
            p=home/'docs'/f'{topic}-{section}.md'
            if not p.exists():p.write_text(f'# {zh}：{concept}{NL}关键词：{tag} {concept}{NL}{text}{NL}',encoding='utf8')
        script=home/'scratch'/f'{topic}_check.py'
        if not script.exists():script.write_text(NL.join(['from statistics import median',f'samples = [3, 5, 7, {2+len(tag)}]',f'print({tag!r}, len(samples), median(samples))'])+NL,encoding='utf8')

def frame(context):return HEADER+NL+'<state>'+NL+context+NL+'</state>'+NL+'下一拍：'+NL
