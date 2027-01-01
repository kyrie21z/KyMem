"""Publication privacy checks, frontmatter parsing, and machine-path redaction."""

from __future__ import annotations

import ipaddress
import re

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_UNIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users)/([A-Za-z0-9._-]+)/")
_WSL_WIN_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])/mnt/([a-zA-Z])/Users/([A-Za-z0-9._-]+)/")
_WIN_HOME_RE = re.compile(r"C:" r"\\Users\\" r"([A-Za-z0-9._-]+)\\")
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_IPV4_RE = re.compile(r"(?<![0-9.])(\d{1,3}(?:\.\d{1,3}){3})(?![0-9.])")
_CN_MOBILE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_CN_ID_RE = re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")

_PLACEHOLDER_USERS = frozenset({"user", "example"})
_ALLOWED_EMAIL_SUFFIXES = (
    "@users.noreply.github.com",
    "@example.com",
    "@example.org",
)
_ALLOWED_EXACT_EMAILS = frozenset({"git" + "@" + "github.com"})

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgh[po]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN " r"(?:RSA |EC |OPENSSH )?" r"PRIVATE KEY-----"),
)

_PRIVATE_FIELD_RE = re.compile(
    r"^\s*(?:private_notes|personal_secret|api_key|password|token)\s*:",
    re.IGNORECASE | re.MULTILINE,
)

_RFC5737_NETS = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
)
_CGNAT_NET = ipaddress.IPv4Network(((100 << 24) | (64 << 16), 10))


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse simple flat YAML frontmatter key/value pairs from Markdown text."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip().lower()] = value.strip().strip("\"'")
    return meta, text[match.end() :]


def redact_machine_paths(text: str) -> str:
    """Replace host-specific home directory paths with portable placeholders."""

    def _replace_unix(match: re.Match[str]) -> str:
        user = match.group(1).lower()
        if user in _PLACEHOLDER_USERS:
            return match.group(0)
        return "${LOCAL_HOME}/"

    def _replace_wsl(match: re.Match[str]) -> str:
        user = match.group(2).lower()
        if user in _PLACEHOLDER_USERS:
            return match.group(0)
        return "${WINDOWS_USER_HOME}/"

    def _replace_win(match: re.Match[str]) -> str:
        user = match.group(1).lower()
        if user in _PLACEHOLDER_USERS:
            return match.group(0)
        return "${WINDOWS_USER_HOME}\\"

    out = _UNIX_HOME_RE.sub(_replace_unix, text)
    out = _WSL_WIN_HOME_RE.sub(_replace_wsl, out)
    out = _WIN_HOME_RE.sub(_replace_win, out)
    return out


def _is_disallowed_private_ip(addr_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr_str)
    except ValueError:
        return False
    if ip.is_loopback:
        return False
    if any(ip in net for net in _RFC5737_NETS):
        return False
    return bool(ip.is_private or ip.is_link_local or ip in _CGNAT_NET)


def publication_issues(text: str, *, document: bool = True) -> list[str]:
    """Return a list of privacy/publication gate violations (empty list means safe to publish)."""
    issues: list[str] = []
    meta, _body = parse_frontmatter(text)

    if document:
        visibility = meta.get("visibility", "").lower()
        if visibility != "shared":
            issues.append("visibility-not-shared")

    if any(pat.search(text) for pat in _SECRET_PATTERNS):
        issues.append("credential")

    for match in _UNIX_HOME_RE.finditer(text):
        if match.group(1).lower() not in _PLACEHOLDER_USERS:
            issues.append("personal-machine-path")
            break
    else:
        for match in _WSL_WIN_HOME_RE.finditer(text):
            if match.group(2).lower() not in _PLACEHOLDER_USERS:
                issues.append("personal-machine-path")
                break
        else:
            for match in _WIN_HOME_RE.finditer(text):
                if match.group(1).lower() not in _PLACEHOLDER_USERS:
                    issues.append("personal-machine-path")
                    break

    for match in _EMAIL_RE.finditer(text):
        full = match.group(0).lower()
        if full in _ALLOWED_EXACT_EMAILS:
            continue
        if any(full.endswith(sfx) for sfx in _ALLOWED_EMAIL_SUFFIXES):
            continue
        issues.append("personal-contact")
        break

    if _CN_MOBILE_RE.search(text) or _CN_ID_RE.search(text):
        issues.append("personal-identifier")

    if _PRIVATE_FIELD_RE.search(text):
        issues.append("private-field")

    for match in _IPV4_RE.finditer(text):
        if _is_disallowed_private_ip(match.group(1)):
            issues.append("private-network-address")
            break

    return issues
