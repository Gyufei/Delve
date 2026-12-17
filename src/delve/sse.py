import codecs
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass


@dataclass
class SSEEvent:
    data: str
    event: str | None = None


def parse_sse(chunks: Iterable[bytes]) -> Iterator[SSEEvent]:
    decoder = codecs.getincrementaldecoder("utf-8")()
    buffer = ""
    data: list[str] = []
    event: str | None = None

    for chunk in chunks:
        buffer += decoder.decode(chunk)
        lines = re.split(r"\r?\n", buffer)
        buffer = lines.pop()
        for line in lines:
            if line == "":
                if data:
                    yield SSEEvent(data="\n".join(data), event=event)
                data = []
                event = None
            elif line.startswith("data:"):
                data.append(_field_value(line, "data:"))
            elif line.startswith("event:"):
                event = _field_value(line, "event:")

    buffer += decoder.decode(b"", final=True)
    if buffer.startswith("data:"):
        data.append(_field_value(buffer, "data:"))
    if data:
        yield SSEEvent(data="\n".join(data), event=event)


def _field_value(line: str, field: str) -> str:
    value = line[len(field) :]
    return value[1:] if value.startswith(" ") else value
