import math
from dataclasses import dataclass

from .chunk import Chunk, embedding_text
from .vector_store import SearchHit

# 不引入分词依赖：常见中文词按最长匹配切开，没收录的部分退化成单字。
_CHINESE_WORDS = {
    "什么", "怎么", "怎样", "如何", "多少", "哪些", "哪个", "为什么", "是否",
    "可以", "需要", "应该", "必须", "没有", "不是", "这个", "那个", "这些",
    "那些", "我们", "你们", "他们", "它们", "自己", "时候", "现在", "之前",
    "以后", "之后", "以前", "默认", "设置", "配置", "修改", "执行", "命令",
    "生效", "文件", "目录", "路径", "文档", "内容", "说明", "定义", "参数",
    "字段", "选项", "控制", "检查", "确认", "验证", "处理", "办法", "方法",
    "错误", "错误码", "问题", "原因", "结果", "返回", "失败", "成功", "超时",
    "重试", "次数", "握手", "证书", "过期", "签发", "轮换", "更新", "认证",
    "客户端", "服务端", "服务", "网关", "请求", "响应", "上游", "连续",
    "熔断", "打开", "自动", "半开", "网络", "连接", "延迟", "监控", "大盘",
    "错误率", "应急", "流程", "回滚", "版本", "排查", "根因", "值班", "手册",
    "上线", "发布", "部署", "方式", "容器", "二进制", "端口", "流量", "灰度",
    "阶段", "通知", "频道", "容量", "规划", "实例", "机器", "承受", "每秒",
    "扩容", "副本", "开始", "接收", "收费", "开源", "软件", "企业版", "提供",
    "技术", "支持", "小时", "有效", "中心", "同时", "接受", "新旧", "两张",
    "直到", "内部", "日志", "级别", "调试", "信息", "警告", "常见", "向量",
    "检索", "关键词", "关键", "标题", "段落", "路径", "答案", "所在", "块",
    "排序", "排名", "融合", "候选", "模型", "重排", "改写", "查询", "精确",
    "编号", "原词", "换说法", "对比", "评估", "问题", "类型",
}
_MAX_WORD_LENGTH = max(len(word) for word in _CHINESE_WORDS)


def _is_cjk(char: str) -> bool:
    return "\u4e00" <= char <= "\u9fff"


def _is_ascii_word_char(char: str) -> bool:
    return char.isascii() and (char.isalnum() or char == "_")


def _segment_chinese(run: str) -> list[str]:
    tokens: list[str] = []
    index = 0
    while index < len(run):
        for size in range(min(_MAX_WORD_LENGTH, len(run) - index), 1, -1):
            word = run[index : index + size]
            if word in _CHINESE_WORDS:
                tokens.append(word)
                index += size
                break
        else:
            tokens.append(run[index])
            index += 1
    return tokens


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens: list[str] = []
    index = 0
    while index < len(lowered):
        char = lowered[index]
        if _is_ascii_word_char(char):
            end = index + 1
            while end < len(lowered):
                current = lowered[end]
                if _is_ascii_word_char(current):
                    end += 1
                elif (
                    current in "._-"
                    and end + 1 < len(lowered)
                    and _is_ascii_word_char(lowered[end + 1])
                ):
                    end += 1
                else:
                    break
            tokens.append(lowered[index:end])
            index = end
        elif _is_cjk(char):
            end = index + 1
            while end < len(lowered) and _is_cjk(lowered[end]):
                end += 1
            tokens.extend(_segment_chinese(lowered[index:end]))
            index = end
        elif char.isalnum():
            end = index + 1
            while (
                end < len(lowered)
                and lowered[end].isalnum()
                and not _is_cjk(lowered[end])
            ):
                end += 1
            tokens.append(lowered[index:end])
            index = end
        else:
            index += 1
    return tokens


@dataclass
class BM25Options:
    k1: float = 1.2
    b: float = 0.75


@dataclass
class _Document:
    chunk: Chunk
    term_frequencies: dict[str, int]
    length: int


class BM25Index:
    def __init__(self, chunks: list[Chunk], options: BM25Options | None = None) -> None:
        options = options or BM25Options()
        self.k1 = options.k1
        self.b = options.b
        self._documents: list[_Document] = []
        document_frequency: dict[str, int] = {}
        for chunk in chunks:
            tokens = tokenize(embedding_text(chunk))
            frequencies: dict[str, int] = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            self._documents.append(
                _Document(chunk=chunk, term_frequencies=frequencies, length=len(tokens))
            )
            for token in frequencies:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        self._document_frequency = document_frequency
        self._count = len(self._documents)
        total_length = sum(document.length for document in self._documents)
        self._average_length = total_length / (self._count or 1)

    @property
    def size(self) -> int:
        return self._count

    def _idf(self, token: str) -> float:
        frequency = self._document_frequency.get(token, 0)
        return math.log(
            1 + (self._count - frequency + 0.5) / (frequency + 0.5)
        )

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        terms = dict.fromkeys(tokenize(query))
        hits: list[SearchHit] = []
        for document in self._documents:
            score = 0.0
            for term in terms:
                frequency = document.term_frequencies.get(term)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1
                    - self.b
                    + self.b * document.length / (self._average_length or 1)
                )
                score += (
                    self._idf(term) * frequency * (self.k1 + 1) / denominator
                )
            if score > 0:
                hits.append(SearchHit(chunk=document.chunk, score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]


def create_bm25_index(
    chunks: list[Chunk], options: BM25Options | None = None
) -> BM25Index:
    return BM25Index(chunks, options)
