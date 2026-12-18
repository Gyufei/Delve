import math
import re


def evaluate(expression: str) -> float:
    tokens = tokenize(expression)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def advance():
        nonlocal pos
        token = peek()
        pos += 1
        return token

    # 优先级从低到高：加减 < 乘除取余 < 负号 < 乘方 < 数字和括号
    def parse_sum() -> float:
        value = parse_product()
        while peek() in ("+", "-"):
            value = value + parse_product() if advance() == "+" else value - parse_product()
        return value

    def parse_product() -> float:
        value = parse_unary()
        while peek() in ("*", "/", "%"):
            op = advance()
            right = parse_unary()
            if op == "*":
                value = value * right
            elif op == "/":
                value = _divide(value, right)
            else:
                value = _modulo(value, right)
        return value

    def parse_unary() -> float:
        if peek() == "-":
            advance()
            return -parse_unary()
        if peek() == "+":
            advance()
            return parse_unary()
        return parse_power()

    def parse_power() -> float:
        base = parse_primary()
        if peek() != "^":
            return base
        advance()
        return _power(base, parse_unary())

    def parse_primary() -> float:
        token = advance()
        if token == "(":
            value = parse_sum()
            if advance() != ")":
                raise ValueError("括号没有配对")
            return value
        if token is None:
            raise ValueError("算式不完整，或者有看不懂的内容：（已经到结尾了）")
        try:
            return float(token)
        except ValueError:
            raise ValueError(f"算式不完整，或者有看不懂的内容：{token}") from None

    result = parse_sum()
    if pos < len(tokens):
        raise ValueError(f"算式里有多余的内容：{''.join(tokens[pos:])}")
    if not math.isfinite(result):
        raise ValueError("结果不是一个有限的数，可能除以了 0")
    return result


def _divide(a: float, b: float) -> float:
    if b == 0:
        if a == 0:
            return float("nan")
        return math.copysign(float("inf"), a) * math.copysign(1.0, b)
    return a / b


def _modulo(a: float, b: float) -> float:
    if b == 0:
        return float("nan")
    return math.fmod(a, b)


def _power(base: float, exponent: float) -> float:
    try:
        return math.pow(base, exponent)
    except (OverflowError, ValueError):
        return float("nan")


def tokenize(expression: str) -> list[str]:
    normalized = (
        expression.replace("×", "*").replace("÷", "/").replace("（", "(").replace("）", ")")
    )
    tokens = re.findall(r"\d+(?:\.\d+)?|\.\d+|[-+*/%^()]|\S", normalized)
    if not tokens:
        raise ValueError("算式是空的")
    return tokens
