"""Async OpenAI-compatible Teacher HTTP client used by data collectors (`v31/collect*.py`).

Reads `TEACHER_BASE_URL`, `TEACHER_API_KEY`, and `TEACHER_MODEL` from `.env` (falling back
to process environment variables). Never hardcodes private endpoints or credentials.
"""
import os
import stat
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent


class TeacherError(Exception):
    pass


def _load_teacher_cfg() -> dict[str, str]:
    env: dict[str, str] = {}
    env_p = ROOT / ".env"
    if env_p.is_file():
        fd = os.open(env_p, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, encoding="utf-8") as f:
            s = os.fstat(f.fileno())
            if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid():
                raise TeacherError("invalid .env ownership or file type")
            for line in f:
                k, eq, value = line.strip().removeprefix("export ").partition("=")
                if eq and k.strip() in ("TEACHER_API_KEY", "TEACHER_MODEL", "TEACHER_BASE_URL"):
                    env[k.strip()] = value.strip().strip('"').strip("'")
    for k in ("TEACHER_API_KEY", "TEACHER_MODEL", "TEACHER_BASE_URL"):
        if not env.get(k):
            env[k] = os.environ.get(k, "").strip()
    return env


class Teacher:
    def __init__(self):
        env = _load_teacher_cfg()
        self.key = env.get("TEACHER_API_KEY", "")
        self.model = env.get("TEACHER_MODEL", "")
        base = env.get("TEACHER_BASE_URL", "").rstrip("/")
        if not self.key or not self.model or not base.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise TeacherError("missing or invalid TEACHER_BASE_URL / TEACHER_MODEL / TEACHER_API_KEY")
        if not self.key.isascii() or any(c.isspace() for c in self.key):
            raise TeacherError("invalid credential format")
        self.url = base if base.endswith("/chat/completions") else (base + "/chat/completions")
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(95, connect=10),
            limits=httpx.Limits(max_connections=24, max_keepalive_connections=24),
            follow_redirects=False,
            trust_env=False,
        )
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "requests_ok": 0}

    async def ask(self, prompt: str) -> str:
        headers = {"Authorization": "Bearer " + self.key}
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "只输出虚构角色旁白与恰好一个动作标签，禁止输出解释、推理草稿或 Markdown。",
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 2048,
            "temperature": 0.82,
        }
        try:
            r = await self.client.post(self.url, headers=headers, json=body)
            if r.status_code != 200:
                raise TeacherError("HTTP " + str(r.status_code))
            obj = r.json()
            self.usage["requests_ok"] += 1
            for k in ("prompt_tokens", "completion_tokens"):
                n = (obj.get("usage") or {}).get(k)
                if isinstance(n, int) and 0 <= n < 10_000_000:
                    self.usage[k] += n
            text = obj["choices"][0]["message"].get("content")
            if not isinstance(text, str) or not text.strip():
                raise TeacherError("empty completion")
            return text.replace(self.key, "[redacted]")
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as e:
            raise TeacherError(type(e).__name__) from None


if __name__ == "__main__":
    import asyncio

    async def probe():
        t = Teacher()
        try:
            s = await t.ask("只输出：<mind>想看看房间。</mind><sh>ls</sh>")
            print("TEACHER_HTTP_OK", "has_format=" + str("<mind>" in s and "<sh>" in s))
        finally:
            await t.client.aclose()

    try:
        asyncio.run(probe())
    except TeacherError as e:
        print("TEACHER_UNAVAILABLE", str(e))
        sys.exit(1)
