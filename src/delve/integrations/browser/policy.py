from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from ..web.fetch import is_private_host


@dataclass(frozen=True)
class UrlPolicy:
    allow_private: bool = False
    allowed_hosts: tuple[str, ...] | None = None


def check_url(
    url: str,
    policy: UrlPolicy | None = None,
    *,
    allow_private: bool = False,
    allowed_hosts: Sequence[str] | None = None,
) -> str | None:
    if policy is None:
        policy = UrlPolicy(
            allow_private=allow_private,
            allowed_hosts=(
                tuple(allowed_hosts) if allowed_hosts is not None else None
            ),
        )
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        _ = parsed.port
    except ValueError:
        return f"网址格式不对：{url}。要写完整的网址，以 http:// 或 https:// 开头"
    if parsed.scheme not in ("http", "https") or not parsed.netloc or host is None:
        if parsed.scheme and parsed.scheme not in ("http", "https"):
            return f"只能打开 http 和 https 的网址，不支持 {parsed.scheme}:"
        return f"网址格式不对：{url}。要写完整的网址，以 http:// 或 https:// 开头"
    if not policy.allow_private and is_private_host(host):
        return f"不能访问本机或内网的地址：{host}"
    normalized = host.lower()
    if policy.allowed_hosts:
        allowed = [entry.lower() for entry in policy.allowed_hosts]
        if not any(
            normalized == entry or normalized.endswith(f".{entry}")
            for entry in allowed
        ):
            return (
                f"{normalized} 不在允许访问的网站里："
                f"{'、'.join(policy.allowed_hosts)}"
            )
    return None
