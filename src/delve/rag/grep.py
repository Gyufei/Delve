import re
from dataclasses import dataclass
from pathlib import Path

from .indexer import list_docs


@dataclass
class GrepMatch:
    path: str
    line: int
    text: str


@dataclass
class GrepOptions:
    regex: bool = False
    path_prefix: str = ""
    max_matches: int = 30


def grep_docs(
    root: str | Path, pattern: str, options: GrepOptions | None = None
) -> list[GrepMatch]:
    options = options or GrepOptions()
    raw_pattern = pattern if options.regex else re.escape(pattern)
    try:
        compiled = re.compile(raw_pattern, re.IGNORECASE)
    except re.error as error:
        raise ValueError(
            f"正则表达式写错了：{error}。不需要正则时，把 regex 设成 false"
        ) from error
    matches: list[GrepMatch] = []
    root_path = Path(root)
    for path in list_docs(root_path):
        if not path.startswith(options.path_prefix):
            continue
        lines = (
            root_path.joinpath(*path.split("/")).read_text(encoding="utf-8").split("\n")
        )
        for index, line in enumerate(lines):
            if not compiled.search(line):
                continue
            matches.append(
                GrepMatch(path=path, line=index + 1, text=line.strip()[:300])
            )
            if len(matches) >= options.max_matches:
                return matches
    return matches
