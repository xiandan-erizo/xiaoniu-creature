import ipaddress, re, shlex
from urllib.parse import urlparse
from world import parse

NL = chr(10)
FEEDS = {'python', 'rust', 'lwn', 'infoq', 'hn'}
WIKI = {'Linux', 'Python', 'TCP', 'SQLite', 'Unicode', 'GNU', 'HTTP', 'Git', 'JSON'}
FILE = re.compile(r'(docs|scratch|dsh_lab)/[A-Za-z0-9][A-Za-z0-9_.-]{0,64}')
SCRIPT = re.compile(r'(scratch|dsh_lab)/[A-Za-z0-9][A-Za-z0-9_-]{0,45}[.]py')
METRIC = re.compile(r'(?i)(?<![a-z0-9_])[pnusgc]_?t(?![a-z0-9_])|点八零|点八五|express|boredom|curiosity|saturation|unshared_value')
TOY = re.compile(r'秤盘|折尺|木轮|灰玻璃|小风车|羊角锤|第七码偏左|lab (fib|orbit)|mystery_notes[.]md')
ASSIST = re.compile(r'需要我帮|可以为您|随时告诉|抱歉打扰|温馨提示|作为.{0,6}助手|请问还有|还有什么.{0,8}帮')
HEADER = (
    '每拍只输出 <mind>一句短旁白</mind> 加一个动作：'
    '<sh>工作区工具</sh>、<note>一条笔记</note>、<say>自然口语</say>、<wait>5 至 60 秒</wait>。'
    '工具：ask_dsh 给dsh智能体搭档发消息或委派写代码/调研任务、world search 关键词、world fetch https://链接、'
    'world hn top/new、world rss rust/python/hn/lwn/infoq、world wiki 词条、world weather、'
    'python3 scratch/脚本.py、pytest scratch/、rg 词 docs/、find docs/ -maxdepth 3、'
    'sed -n 1,80p docs/文档.md、ls docs/、ls scratch/、cat/head/tail/wc 文件、sys_stat、'
    'self_evolve [进化方向]。笔记可用 @goal_new: 描述 或 @goal_pause: g0001。'
)


def no_metric_leak(s):
    return not METRIC.search(s)


def say(s):
    return 6 <= len(re.findall('[一-鿿]', s)) <= 50 and no_metric_leak(s) and not ASSIST.search(s) and NL not in s


def _validate_public_url(url: str) -> str:
    if not url or len(url) > 260 or any(c.isspace() for c in url):
        raise ValueError('invalid url')
    if any(c in url for c in (NL, '\r', chr(0), ';', '|', '`', '$', '>', '<', '"', "'", '\\')):
        raise ValueError('unsafe url chars')
    u = urlparse(url)
    if u.scheme not in ('http', 'https') or not u.hostname:
        raise ValueError('http/https host required')
    if u.username or u.password:
        raise ValueError('credentials in url disallowed')
    host = u.hostname.lower().rstrip('.')
    if host in ('localhost', 'ip6-localhost') or host.endswith(('.local', '.internal', '.lan', '.home.arpa')):
        raise ValueError('private host disallowed')
    try:
        ip = ipaddress.ip_address(host)
        if not ip.is_global:
            raise ValueError('non-global ip disallowed')
    except ValueError as e:
        if 'non-global' in str(e):
            raise
        if '.' not in host:
            raise ValueError('public domain required')
    return url


def command(s):
    s = s.strip()
    # Allow `ask_dsh <natural-language message or task for DeepSeek Harness companion>`
    if s.startswith('ask_dsh '):
        if len(s) > 340 or any(c in s for c in (NL, '\r', chr(0), ';', '|', '`', '$')):
            raise ValueError('invalid ask_dsh syntax')
        msg = s[len('ask_dsh '):].strip()
        if 2 <= len(msg) <= 320:
            return ('ask_dsh', msg)
        raise ValueError('invalid ask_dsh message')

    # Allow `world fetch https://...` (URLs may contain `&` query separators)
    if s.startswith('world fetch '):
        if len(s) > 280:
            raise ValueError('fetch command too long')
        rest = s[len('world fetch '):].strip()
        if len(rest) >= 2 and rest[0] == rest[-1] and rest[0] in ('"', "'"):
            rest = rest[1:-1]
        return ('world', 'fetch', _validate_public_url(rest))

    if len(s) > 220 or any(c in s for c in (NL, chr(0), ';', '|', '`', '$', '>', '<', '&')):
        raise ValueError('command syntax is not supported')
    p = shlex.split(s)
    n = len(p)
    if p in (
        ['ls'],
        ['ls', 'docs/'],
        ['ls', 'scratch/'],
        ['ls', 'dsh_lab/'],
        ['sys_stat'],
        ['self_evolve'],
        ['pytest', 'scratch/'],
        ['find', 'docs/', '-maxdepth', '3'],
        ['world', 'weather'],
    ):
        return tuple(p)
    if n >= 2 and p[0] == 'self_evolve':
        intent = ' '.join(p[1:]).strip()
        if 1 <= len(intent) <= 80:
            return ('self_evolve', intent)
        raise ValueError('invalid self_evolve intent')
    if n >= 3 and p[:2] == ['world', 'search']:
        q = ' '.join(p[2:]).strip()
        if 1 <= len(q) <= 100:
            return ('world', 'search', q)
        raise ValueError('invalid search query')
    if n == 2 and (
        p[0] in ('cat', 'head', 'tail', 'wc') and FILE.fullmatch(p[1])
        or p[0] == 'python3' and SCRIPT.fullmatch(p[1])
    ):
        return tuple(p)
    if n == 3 and (
        p[0] == 'rg' and not p[1].startswith('-') and 1 <= len(p[1]) <= 42 and p[2] == 'docs/'
        or p[:2] == ['world', 'hn'] and p[2] in ('top', 'new')
        or p[:2] == ['world', 'rss'] and p[2] in FEEDS
        or p[:2] == ['world', 'wiki'] and (
            p[2] in WIKI or (not p[2].startswith('-') and '/' not in p[2] and 1 <= len(p[2]) <= 40)
        )
    ):
        return tuple(p)
    if n == 4 and p[:3] == ['sed', '-n', '1,80p'] and FILE.fullmatch(p[3]):
        return tuple(p)
    raise ValueError('command not supported')


def valid_sh(s):
    try:
        command(s)
        return True
    except ValueError:
        return False


def target(s):
    p = command(s)
    if p[0] == 'world' and len(p) >= 3:
        return ('world', f'{p[1]}:{p[2][:40]}')
    return (p[0], p[1] if p[0] == 'rg' else p[-1])


def action(s):
    a = parse(s)
    if not a or TOY.search(s) or (a[1] == 'sh' and not valid_sh(a[2])):
        return None
    return a


class NoteGate:
    def __init__(self):
        self.ungrounded = 0

    def observe(self, p, external):
        if p > 0 or external:
            self.ungrounded = 0

    def check(self, s, entries):
        def norm(t):
            return re.sub('[^0-9a-z一-鿿]', '', t.casefold())

        def bigrams(x):
            return {x[i:i + 2] for i in range(max(1, len(x) - 1))} if x else set()

        nx = norm(s)
        a = bigrams(nx)
        for old in entries.splitlines():
            ny = norm(old)
            b = bigrams(ny)
            if not (a and b):
                continue
            inter = len(a & b)
            jacc = inter / len(a | b)
            cont = inter / min(len(a), len(b))
            # Also catch verbatim 10+ char Chinese/alnum mantra repetition inside longer notes
            shared_mantra = False
            if len(nx) >= 10 and len(ny) >= 10:
                for i in range(0, len(nx) - 9, 2):
                    if nx[i:i + 10] in ny:
                        shared_mantra = True
                        break
            if jacc > 0.28 or cont > 0.45 or shared_mantra:
                return '[system] 笔记与已有内容高度重复，禁止车轱辘话反刍，请去外部探索新事物。', None
        return ('[system] 三次写入未获实证，先去探索。', 0.92) if self.ungrounded >= 3 else ('', None)

    def commit(self):
        self.ungrounded += 1
