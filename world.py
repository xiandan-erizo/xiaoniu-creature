"""Minimal action-tag codec (`<mind>...</mind><sh|note|say|wait>...</...>`) for Xiaoniu Creature.

Kept intentionally dependency-free and free of any private workspace seeds so both
`v31.protocol` (`from world import parse`) and training/collection scripts
(`from world import format_action`) work cleanly out of the box.
"""
import re

PATTERN = re.compile(r"<mind>([^<>]{1,500})</mind>\s*<(sh|note|say|wait)>([^<>]{1,900})</\2>\s*")


def parse(text: str):
    m = PATTERN.fullmatch((text or "").strip())
    if not m:
        return None
    mind, kind, body = (t.strip() for t in m.groups())
    if not mind or not body or (kind == "wait" and not re.fullmatch(r"[0-9]{1,2}", body)):
        return None
    if kind == "wait" and not 5 <= int(body) <= 60:
        return None
    return mind, kind, body


def format_action(action) -> str:
    mind, kind, body = action
    return f"<mind>{mind}</mind><{kind}>{body}</{kind}>"
