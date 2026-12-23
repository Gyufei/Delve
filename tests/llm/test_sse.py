import codecs

from delve.llm.sse import parse_sse


def collect(*parts: str | bytes):
    encoded = [part.encode("utf-8") if isinstance(part, str) else part for part in parts]
    return list(parse_sse(encoded))


def datas(events):
    return [event.data for event in events]


def test_single_event_in_one_chunk():
    assert datas(collect('data: {"n":1}\n\n')) == ['{"n":1}']


def test_multiple_events_in_one_chunk():
    events = collect("data: 1\n\ndata: 2\n\ndata: [DONE]\n\n")
    assert datas(events) == ["1", "2", "[DONE]"]


def test_event_split_across_chunks_waits_for_blank_line():
    events = collect("da", 'ta: {"text":', '"你好"}', "\n", "\ndata: [DONE]\n\n")
    assert datas(events) == ['{"text":"你好"}', "[DONE]"]


def test_utf8_bytes_split_one_by_one():
    raw = 'data: {"text":"流式输出"}\n\ndata: 第二个事件\n\n'.encode("utf-8")
    events = collect(*[bytes([byte]) for byte in raw])
    assert datas(events) == ['{"text":"流式输出"}', "第二个事件"]


def test_crlf_line_endings():
    assert datas(collect("data: a\r\n\r\ndata: b\r\n\r\n")) == ["a", "b"]


def test_comments_ignored_and_event_field_kept():
    events = collect(": keep-alive\n\nevent: ping\ndata: {}\n\n")
    assert len(events) == 1
    assert events[0].event == "ping"
    assert events[0].data == "{}"


def test_multiline_data_joined_with_newline():
    assert datas(collect("data: 第一行\ndata: 第二行\n\n")) == ["第一行\n第二行"]


def test_final_event_without_blank_line_flushed_at_eof():
    assert datas(collect("data: 1\n\ndata: 2")) == ["1", "2"]


def test_incremental_decoder_handles_partial_utf8():
    raw = "data: 你好\n\n".encode("utf-8")
    decoder = codecs.getincrementaldecoder("utf-8")()
    # 直接切成两半，确保 parse_sse 自己用增量解码器处理半个汉字
    events = collect(raw[:8], raw[8:])
    assert datas(events) == ["你好"]
