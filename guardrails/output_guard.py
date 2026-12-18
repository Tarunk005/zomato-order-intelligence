"""Output guardrail: mask personal data and strip links to domains that are not allow-listed."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}  # a link is kept only if its host is one of these or a sub-domain of one

CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
PHONE = re.compile(r"(?<![\d+])(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL = re.compile(r"\b(?:https?://|www\.)[^\s<>()\"']+", re.I)


def _allowed(url):
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text):
    """Returns (clean_text, actions)."""
    actions = []

    def sub(pattern, repl, name, s):
        new, n = pattern.subn(repl, s)
        if n:
            actions.append(f"{name}x{n}")
        return new

    text = sub(EMAIL, "[EMAIL REDACTED]", "email", text)
    text = sub(CARD, "[CARD REDACTED]", "card", text)
    text = sub(PHONE, "[PHONE REDACTED]", "phone", text)

    def link(m):
        url = m.group(0).rstrip(".,;:!?")
        tail = m.group(0)[len(url):]
        if _allowed(url):
            return m.group(0)
        actions.append("link_removed")
        return "[LINK REMOVED]" + tail

    text = URL.sub(link, text)
    return text, actions
