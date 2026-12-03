import json, os, re, shutil, stat, subprocess, tempfile, threading, time
from pathlib import Path
from urllib.parse import quote
import httpx
from .protocol import command, FILE, NL

ROOT = Path(__file__).resolve().parent.parent
USAGE_PATH = ROOT / 'run' / 'deepseek_web_usage.json'
RSS = {
    'python': 'https://blog.python.org/feeds/posts/default',
    'rust': 'https://blog.rust-lang.org/feed.xml',
    'lwn': 'https://lwn.net/headlines/rss',
    'infoq': 'https://www.infoq.cn/feed',
    'hn': 'https://hnrss.org/frontpage',
}

_DS_LOCK = threading.Lock()
_DS_LAST_CALL = 0.0
_WEB_CACHE = {}  # (kind, key) -> (ts, ok, text)
_CACHE_TTL = 1800.0  # 30 min cache across all creatures
_UNSAFE_OUTBOUND = re.compile(
    r'(?i)(sk-[a-z0-9_-]{12,}|bearer\s+[a-z0-9._-]{12,}|web-password|deepseek_api_key|teacher_api_key|'
    r'/data/ai/|/Users/|/home/|\.env\b|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|\b1[3-9]\d{9}\b)'
)


def _load_deepseek_cfg():
    cfg = {}
    env_p = ROOT / '.env'
    if env_p.is_file():
        try:
            for line in env_p.read_text(encoding='utf-8', errors='replace').splitlines():
                s = line.strip()
                if not s or s.startswith('#') or '=' not in s:
                    continue
                k, v = s.split('=', 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
        except OSError:
            pass
    key = cfg.get('DEEPSEEK_API_KEY') or os.environ.get('DEEPSEEK_API_KEY', '')
    try:
        cap = int(cfg.get('DEEPSEEK_WEB_DAILY_CAP') or os.environ.get('DEEPSEEK_WEB_DAILY_CAP', '800'))
    except ValueError:
        cap = 800
    return key.strip(), max(10, cap)


def _read_usage_unlocked():
    today = time.strftime('%Y-%m-%d')
    if USAGE_PATH.is_file():
        try:
            d = json.loads(USAGE_PATH.read_text(encoding='utf-8'))
            if d.get('date') == today:
                return d
        except (OSError, json.JSONDecodeError):
            pass
    return {'date': today, 'search': 0, 'fetch': 0}


def _save_usage_unlocked(d):
    USAGE_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = USAGE_PATH.with_suffix('.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False)
    os.replace(tmp, USAGE_PATH)


def get_web_usage():
    key, cap = _load_deepseek_cfg()
    with _DS_LOCK:
        u = _read_usage_unlocked()
        return {
            'enabled': bool(key),
            'date': u.get('date', ''),
            'search': int(u.get('search', 0)),
            'fetch': int(u.get('fetch', 0)),
            'cap': cap,
        }


def _check_and_bump_quota(kind: str):
    global _DS_LAST_CALL
    key, cap = _load_deepseek_cfg()
    if not key:
        return None, '未配置 DeepSeek 联网密钥；请改用 world hn top 或本地 docs。'
    with _DS_LOCK:
        u = _read_usage_unlocked()
        total = int(u.get('search', 0)) + int(u.get('fetch', 0))
        if total >= cap:
            return None, f'今日联网搜索/抓取额度已达上限（{total}/{cap}），请先用本地 docs 或 RSS。'
        now = time.monotonic()
        wait = 3.0 - (now - _DS_LAST_CALL)
        if wait > 0:
            time.sleep(min(wait, 3.0))
        _DS_LAST_CALL = time.monotonic()
        u[kind] = int(u.get(kind, 0)) + 1
        _save_usage_unlocked(u)
    return key, ''


def _cache_get(kind: str, arg: str):
    ck = (kind, arg.strip().lower())
    with _DS_LOCK:
        hit = _WEB_CACHE.get(ck)
        if hit and (time.monotonic() - hit[0]) < _CACHE_TTL:
            return hit[1], hit[2]
        if len(_WEB_CACHE) > 256:
            cutoff = time.monotonic() - _CACHE_TTL
            for k in [k for k, v in _WEB_CACHE.items() if v[0] < cutoff]:
                _WEB_CACHE.pop(k, None)
    return None


def _cache_put(kind: str, arg: str, ok: bool, text: str):
    ck = (kind, arg.strip().lower())
    with _DS_LOCK:
        _WEB_CACHE[ck] = (time.monotonic(), ok, text)


def _deepseek_search(query: str, count: int = 4):
    q = ' '.join(query.split())[:120]
    if not q:
        return False, '搜索词不能为空。'
    if _UNSAFE_OUTBOUND.search(q):
        return False, '出站安全门禁拦截：查询包含敏感凭据或本地路径。'
    cached = _cache_get('search', q)
    if cached is not None:
        return cached
    key, err = _check_and_bump_quota('search')
    if not key:
        return False, err
    try:
        headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
        with httpx.Client(timeout=12.0, trust_env=False) as c:
            r = c.post(
                'https://api.deepseek.com/v1/tools/search',
                headers=headers,
                json={'query': q, 'count': count, 'need_content': False},
            )
            r.raise_for_status()
            data = r.json()
        results = data.get('results') or []
        # Prefer readable web pages over PDF/ePDF download links
        non_pdf = [x for x in results if not re.search(r'(?i)(?:\.pdf(?:[?#].*)?$|/doi/e?pdf/|/e?pdf/)', str(x.get('url') or ''))]
        ordered = non_pdf if len(non_pdf) >= 2 else results
        if not ordered:
            out = f'搜索「{q}」无匹配结果，可换关键词重试。'
            _cache_put('search', q, False, out)
            return False, out
        blocks = []
        for idx, item in enumerate(ordered[:count], 1):
            title = ' '.join(str(item.get('title') or '').split())[:100]
            site = ' '.join(str(item.get('site_name') or '').split())[:40]
            url = str(item.get('url') or '').strip()[:220]
            summ = ' '.join(str(item.get('summary') or item.get('snippet') or '').split())[:230]
            head = f'[{idx}] {title}' + (f'（{site}）' if site else '')
            blocks.append(f'{head}\nURL: {url}\n摘要: {summ}')
        out = NL.join(blocks)[:1950]
        _cache_put('search', q, True, out)
        return True, out
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        return False, f'DeepSeek 联网搜索暂时不可用（{type(e).__name__}）；可改用 world hn top 或本地 docs。'


def _deepseek_fetch(url: str):
    if _UNSAFE_OUTBOUND.search(url):
        return False, '出站安全门禁拦截：链接包含敏感信息。'
    if re.search(r'(?i)(?:\.pdf(?:[?#].*)?$|/doi/e?pdf/|/e?pdf/)', url):
        return False, '该链接指向 PDF 下载文件而非普通网页，请改读其他网页链接或用 world search 搜该主题摘要。'
    cached = _cache_get('fetch', url)
    if cached is not None:
        return cached
    key, err = _check_and_bump_quota('fetch')
    if not key:
        return False, err
    try:
        headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
        with httpx.Client(timeout=14.0, trust_env=False) as c:
            r = c.post(
                'https://api.deepseek.com/v1/tools/fetch',
                headers=headers,
                json={'url': url},
            )
            r.raise_for_status()
            data = r.json()
        title = ' '.join(str(data.get('title') or '').split())[:120]
        content = str(data.get('content') or '')
        content = re.sub(r'data:image/[^)\s]+', '[image]', content)
        content = re.sub(r'\n{3,}', '\n\n', content).strip()
        if not content:
            out = f'页面「{title or url}」正文为空或无法解析。'
            _cache_put('fetch', url, False, out)
            return False, out
        out = (f'# {title}\n{content}' if title else content)[:1950]
        _cache_put('fetch', url, True, out)
        return True, out
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        return False, f'DeepSeek 网页抓取暂时不可用（{type(e).__name__}）；可改查其他链接或本地 docs。'


def fetch(url, end):
    left = end - time.monotonic()
    if left <= 0:
        raise TimeoutError()
    with httpx.Client(
        timeout=min(left, 3.5),
        follow_redirects=False,
        trust_env=False,
        headers={'User-Agent': 'CreatureWorkspace/3.1', 'Accept-Encoding': 'identity'},
    ) as c:
        with c.stream('GET', url) as r:
            r.raise_for_status()
            buf = bytearray()
            for b in r.iter_raw():
                if time.monotonic() > end:
                    raise TimeoutError()
                buf.extend(b[: max(0, 192000 - len(buf))])
                if len(buf) >= 192000:
                    break
    return bytes(buf)


def world(args):
    if args[1] == 'search':
        return _deepseek_search(args[2], count=4)
    if args[1] == 'fetch':
        return _deepseek_fetch(args[2])
    if args[1] == 'wiki':
        key, _ = _load_deepseek_cfg()
        if key:
            return _deepseek_search(f'{args[2]} 百科 简介 原理', count=3)

    end = time.monotonic() + 5.5
    try:
        if args[1] == 'hn':
            kind = 'top' if args[2] == 'top' else 'new'
            d = json.loads(
                fetch(
                    'https://hn.algolia.com/api/v1/search'
                    + ('_by_date?tags=story' if kind == 'new' else '?tags=front_page')
                    + '&hitsPerPage=6',
                    end,
                )
            )
            lines = []
            for h in d['hits']:
                t = h.get('title')
                u = h.get('url') or ''
                if t:
                    lines.append(f'{t} ({u})' if u else t)
        elif args[1] == 'rss':
            from html import unescape
            x = fetch(RSS[args[2]], end).decode('utf-8', 'replace')
            lines = [
                unescape(re.sub('<[^>]+>', '', v.removeprefix('<![CDATA[').removesuffix(']]>')))
                for v in re.findall(r'<title(?: [^>]+)?>(.*?)</title>', x, re.S)[1:8]
            ]
        elif args[1] == 'wiki':
            d = json.loads(
                fetch(
                    'https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&redirects=1&format=json&titles='
                    + quote(args[2]),
                    end,
                )
            )
            lines = [x.get('extract', '')[:750] for x in d['query']['pages'].values()]
        else:
            d = json.loads(
                fetch(
                    'https://api.open-meteo.com/v1/forecast?latitude=39.90&longitude=116.41&current=temperature_2m,wind_speed_10m,weather_code',
                    end,
                )
            )
            x = d['current']
            lines = [f"北京公共天气：{x['temperature_2m']} °C，风速 {x['wind_speed_10m']} km/h"]
        clean = [' '.join(s.split())[:280] for s in lines if isinstance(s, str) and s.strip()]
        return (bool(clean), NL.join(clean[:7]) or '无实时结果；请尝试 world hn top。')
    except (httpx.HTTPError, ValueError, TypeError, KeyError, TimeoutError):
        return False, '实时来源暂不可用；试 world search 关键词、world hn top 或读取本地 docs。'


class Playground:
    def __init__(self, path):
        self.root = Path(path)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for n in ('docs', 'scratch', 'dsh_lab'):
            p = self.root / n
            p.mkdir(mode=0o700, exist_ok=True)
            if p.is_symlink():
                raise ValueError('directory symlink prohibited')

    def _read_direct(self, d, n):
        base = os.open(self.root / d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open(n, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=base)
            with os.fdopen(fd, 'r', encoding='utf8', errors='replace') as f:
                s = os.fstat(f.fileno())
                if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
                    raise ValueError('file type disallowed')
                return f.read(16_384)
        finally:
            os.close(base)

    def read(self, name):
        if not FILE.fullmatch(name):
            raise ValueError('only in-workspace files')
        d, n = name.split('/')
        try:
            return self._read_direct(d, n)
        except FileNotFoundError:
            # Seamless fallback: if Creature looks for a dsh-written script in scratch/, also check dsh_lab/
            if d == 'scratch':
                return self._read_direct('dsh_lab', n)
            raise

    def names(self, d):
        return [
            d + '/' + x.name
            for x in sorted((self.root / d).iterdir())
            if FILE.fullmatch(d + '/' + x.name) and not x.is_symlink() and x.is_file()
        ][:150]

    def write(self, name, content):
        if not name.startswith('scratch/') or not FILE.fullmatch(name) or len(content.encode()) > 8192:
            raise ValueError('invalid scratch write')
        target = self.root / name
        if not target.exists() and len(self.names('scratch')) >= 48:
            raise ValueError('scratch file quota')
        fd, tmp = tempfile.mkstemp(dir=self.root / 'scratch', prefix='.stage-')
        try:
            with os.fdopen(fd, 'w', encoding='utf8') as f:
                f.write(content)
            os.replace(tmp, target)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def python(self, file):
        with tempfile.TemporaryDirectory(prefix='creature-python-', dir='/dev/shm') as tmp, tempfile.TemporaryFile() as log:
            p = Path(tmp)
            dsh_names = set()
            for n in self.names('dsh_lab')[:24]:
                try:
                    bn = n.split('/')[-1]
                    (p / bn).write_text(self._read_direct('dsh_lab', bn))
                    dsh_names.add(bn)
                except (OSError, ValueError):
                    continue
            for n in self.names('scratch')[:48]:
                try:
                    bn = n.split('/')[-1]
                    (p / bn).write_text(self._read_direct('scratch', bn))
                    dsh_names.discard(bn)
                except (OSError, ValueError):
                    continue
            launched = time.monotonic()
            try:
                q = subprocess.run(
                    ['/usr/bin/python3', '-I', '-S', '-B', str(ROOT / 'v31/python_worker.py'), str(p), file],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    env={'PATH': '/usr/bin', 'LC_ALL': 'C.UTF-8'},
                    close_fds=True,
                    timeout=15,
                    start_new_session=True,
                )
                rc = q.returncode
            except subprocess.TimeoutExpired:
                rc = 124
            log.seek(0)
            data = log.read(2049)
            text = data[:2048].decode('utf8', 'replace').replace(str(p), 'scratch')
            if rc == 0:
                for n in sorted(p.iterdir())[:48]:
                    if n.name in dsh_names:
                        continue
                    relative = 'scratch/' + n.name
                    if FILE.fullmatch(relative) and not n.is_symlink() and n.is_file() and n.stat().st_size <= 8192:
                        new = n.read_text(errors='replace')
                        try:
                            old = self._read_direct('scratch', n.name)
                        except OSError:
                            old = None
                        if old != new:
                            self.write(relative, new)
            return dict(
                exit_code=rc,
                output=text,
                elapsed=round(time.monotonic() - launched, 3),
                truncated=len(data) > 2048,
                timed_out=rc == 124,
                external=False,
            )

    def run(self, s):
        try:
            p = command(s)
            verb = p[0]
            ok = True
            external = False
            if verb in ('python3', 'pytest'):
                return self.python(p[1].split('/')[-1] if verb == 'python3' else '--test')
            if verb == 'self_evolve':
                return dict(exit_code=0, output='[evolution] 自我进化需由守护观察台调度显存执行。', external=False, truncated=False)
            if verb == 'ask_dsh':
                return dict(exit_code=0, output='[dsh] ask_dsh 需由守护观察台路由至沙盒 dsh 搭档执行。', external=False, truncated=False)
            if verb == 'world':
                ok, text = world(p)
                external = ok
            elif verb == 'sys_stat':
                up = float(Path('/proc/uptime').read_text().split()[0])
                free = shutil.disk_usage(self.root).free // 2**30
                try:
                    gpu = (
                        subprocess.check_output(
                            ['/usr/bin/nvidia-smi', '--query-gpu=temperature.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                            text=True,
                            timeout=3,
                            stderr=subprocess.DEVNULL,
                        )
                        .strip()
                        .splitlines()[0]
                    )
                    assert re.fullmatch(r'[0-9, ]+', gpu)
                except (OSError, subprocess.SubprocessError, IndexError, AssertionError):
                    gpu = '不可用'
                text = f'运行约 {up/3600:.0f} 小时；磁盘剩余 {free} GiB；GPU 温度 / 已用 / 总显存：{gpu}'
            elif verb in ('ls', 'find'):
                if len(p) > 1:
                    target_dir = 'docs' if (verb == 'find' or p[1] == 'docs/') else ('dsh_lab' if p[1] == 'dsh_lab/' else 'scratch')
                    text = NL.join(self.names(target_dir)) or f'（{target_dir}/ 暂时为空）'
                else:
                    text = NL.join(('docs/', 'scratch/', 'dsh_lab/'))
            elif verb == 'rg':
                matches = []
                for n in self.names('docs'):
                    try:
                        matches.extend(
                            f'{n}:{i+1}: {line[:180]}'
                            for i, line in enumerate(self.read(n).splitlines())
                            if p[1].casefold() in line.casefold()
                        )
                    except (OSError, ValueError):
                        continue
                ok = bool(matches)
                text = NL.join(matches[:20]) or '无匹配'
            else:
                raw = self.read(p[-1])
                lines = raw.splitlines()
                text = {
                    'head': lambda: NL.join(lines[:10]),
                    'tail': lambda: NL.join(lines[-10:]),
                    'sed': lambda: NL.join(lines[:80]),
                    'wc': lambda: f'{len(lines)} 行 / {len(raw)} 字符',
                    'cat': lambda: raw,
                }[verb]()
            return dict(exit_code=0 if ok else 1, output=text[:2048], external=external, truncated=len(text) > 2048)
        except (OSError, ValueError) as e:
            return dict(exit_code=1, output='工具拒绝或文件不可用：' + type(e).__name__, external=False)
