import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit


@dataclass
class CleanPage:
    title: str
    markdown: str


NOISE_TAGS = [
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "template",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
]

ENTITIES = {
    "amp": "&",
    "lt": "<",
    "gt": ">",
    "quot": '"',
    "apos": "'",
    "nbsp": " ",
    "middot": "·",
    "mdash": "—",
    "ndash": "–",
    "hellip": "…",
    "copy": "©",
}


def decode_entities(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name.startswith("#"):
            try:
                code = (
                    int(name[2:], 16)
                    if name[1] in ("x", "X")
                    else int(name[1:])
                )
            except ValueError:
                return match.group(0)
            if 0 < code <= 0x10FFFF:
                return chr(code)
            return match.group(0)
        return ENTITIES.get(name.lower(), match.group(0))

    return re.sub(r"&(#x[0-9a-f]+|#\d+|[a-z]+);", replace, text, flags=re.IGNORECASE)


def strip_tags(html: str) -> str:
    return re.sub(r"\s+", " ", decode_entities(re.sub(r"<[^>]*>", "", html))).strip()


def remove_noise(html: str) -> str:
    result = re.sub(r"<!--.*?-->", "", html, flags=re.DOTALL)
    for tag in NOISE_TAGS:
        result = re.sub(
            rf"<{tag}\b[^>]*>.*?</{tag}>",
            "",
            result,
            flags=re.IGNORECASE | re.DOTALL,
        )
    return result


def extract_main(html: str) -> str:
    for tag in ("article", "main", "body"):
        match = re.search(
            rf"<{tag}\b[^>]*>(.*)</{tag}>",
            html,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            return match.group(1)
    return html


def resolve_link(href: str, base_url: str) -> str | None:
    try:
        url = urljoin(base_url, decode_entities(href))
        scheme = urlsplit(url).scheme
    except ValueError:
        return None
    return url if scheme in ("http", "https") else None


def _text_of(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", html)).strip()


def to_markdown(html: str, base_url: str) -> str:
    blocks: list[str] = []

    def replace_pre(match: re.Match[str]) -> str:
        code = re.sub(r"<[^>]*>", "", match.group(1))
        blocks.append(decode_entities(code).strip())
        return f"\n\n\x00{len(blocks) - 1}\x00\n\n"

    md = re.sub(
        r"<pre\b[^>]*>(.*?)</pre>",
        replace_pre,
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )

    def replace_link(match: re.Match[str]) -> str:
        href, text = match.group(1), match.group(2)
        label = _text_of(text)
        url = resolve_link(href, base_url)
        if not label:
            return ""
        return f"[{label}]({url})" if url else label

    md = re.sub(
        r"""<a\b[^>]*?href\s*=\s*["']([^"']*)["'][^>]*>(.*?)</a>""",
        replace_link,
        md,
        flags=re.IGNORECASE | re.DOTALL,
    )
    md = re.sub(
        r"<code\b[^>]*>(.*?)</code>",
        lambda match: f"`{_text_of(match.group(1))}`",
        md,
        flags=re.IGNORECASE | re.DOTALL,
    )
    md = re.sub(
        r"<(strong|b)\b[^>]*>(.*?)</\1>",
        lambda match: f"**{_text_of(match.group(2))}**",
        md,
        flags=re.IGNORECASE | re.DOTALL,
    )
    md = re.sub(
        r"<h([1-6])\b[^>]*>(.*?)</h\1>",
        lambda match: (
            f"\n\n{'#' * int(match.group(1))} {_text_of(match.group(2))}\n\n"
        ),
        md,
        flags=re.IGNORECASE | re.DOTALL,
    )
    md = re.sub(
        r"<li\b[^>]*>(.*?)</li>",
        lambda match: f"\n- {_text_of(match.group(1))}",
        md,
        flags=re.IGNORECASE | re.DOTALL,
    )
    md = re.sub(r"<br\s*/?>", "\n", md, flags=re.IGNORECASE)
    md = re.sub(
        r"</(p|div|section|ul|ol|table|tr|blockquote)>",
        "\n\n",
        md,
        flags=re.IGNORECASE,
    )
    md = re.sub(r"</t[dh]>", " | ", md, flags=re.IGNORECASE)
    md = decode_entities(re.sub(r"<[^>]*>", "", md))
    md = "\n".join(
        re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in md.split("\n")
    )
    md = re.sub(r"\n{3,}", "\n\n", md).strip()
    return re.sub(
        r"\x00(\d+)\x00",
        lambda match: f"```\n{blocks[int(match.group(1))]}\n```",
        md,
    )


def html_to_markdown(html: str, base_url: str) -> CleanPage:
    title_match = re.search(
        r"<title\b[^>]*>(.*?)</title>", html, flags=re.IGNORECASE | re.DOTALL
    ) or re.search(
        r"<h1\b[^>]*>(.*?)</h1>", html, flags=re.IGNORECASE | re.DOTALL
    )
    title = strip_tags(title_match.group(1)) if title_match else ""
    markdown = to_markdown(extract_main(remove_noise(html)), base_url)
    return CleanPage(title=title, markdown=markdown)
