import re

from ..bench import BenchTask

TASKS: list[BenchTask] = [
    BenchTask(
        name="找到文章，读出结论",
        question="文献库里有一篇讲「三段式错误信息」的文章。用了这种错误信息以后，模型一次改对的比例提高到了多少？",
        check=lambda answer: "88" in answer,
    ),
    BenchTask(
        name="按作者搜索",
        question="文献库里，韩松参与写的文章有哪几篇？只列出标题。",
        check=lambda answer: all(
            title in answer
            for title in ["MCP 服务器上线一年的教训", "分页", "职责重叠"]
        ),
    ),
    BenchTask(
        name="读完长文",
        question="《Agent 上下文预算手册》最后一节建议，把总预算的百分之多少留给工具结果？",
        check=lambda answer: re.search(r"30\s*%|百分之三十", answer) is not None,
    ),
    BenchTask(
        name="筛选再计数",
        question="文献库里 2025 年及以后发表、带 evaluation 标签的文章有几篇？",
        check=lambda answer: re.search(r"(?<!\d)3(?!\d)\s*篇|三篇", answer)
        is not None,
    ),
]
