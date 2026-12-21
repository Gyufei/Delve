from dataclasses import dataclass


@dataclass
class Page:
    content: str
    body: str
    footer: str
    page: int
    pages: int


def paginate(text: str, page: int, page_size: int) -> Page:
    starts = [0]
    while len(text) - starts[-1] > page_size:
        start = starts[-1]
        newline = text.rfind("\n", start, start + page_size + 1)
        if newline > start + page_size / 2:
            starts.append(newline + 1)
        else:
            starts.append(start + page_size)
    pages = len(starts)
    if not isinstance(page, int) or isinstance(page, bool) or page < 1 or page > pages:
        raise ValueError(f"没有第 {page} 页，一共只有 {pages} 页")
    end = starts[page] if page < pages else len(text)
    body = text[starts[page - 1] : end].rstrip()
    if pages == 1:
        return Page(content=body, body=body, footer="", page=page, pages=pages)
    if page < pages:
        footer = f"（第 {page}/{pages} 页。用 page={page + 1} 读下一页）"
    else:
        footer = f"（第 {page}/{pages} 页，已经是最后一页）"
    return Page(
        content=f"{body}\n\n{footer}",
        body=body,
        footer=footer,
        page=page,
        pages=pages,
    )


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n……（内容太长，只保留了前 {max_chars} 个字符，共 {len(text)} 个字符）"
