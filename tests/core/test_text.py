from delve.core.text import paginate, truncate


def test_paginate_short_text_is_single_page():
    page = paginate("hello", 1, 100)
    assert page.content == "hello"
    assert page.footer == ""
    assert page.pages == 1


def test_paginate_prefers_newline_boundary():
    page = paginate("第一行\n第二行\n第三行", 1, 8)
    assert page.body == "第一行\n第二行"
    assert page.pages == 2
    assert "（第 1/2 页。用 page=2 读下一页）" == page.footer


def test_paginate_rejects_out_of_range_page():
    try:
        paginate("hello", 2, 100)
    except ValueError as error:
        assert "没有第 2 页" in str(error)
    else:
        assert False, "超出范围的页码应抛出 ValueError"


def test_truncate_keeps_short_text():
    assert truncate("hello", 10) == "hello"


def test_truncate_marks_cut_text():
    result = truncate("hello world", 5)
    assert result.startswith("hello\n……")
    assert "11 个字符" in result
