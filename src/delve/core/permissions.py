from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Risk = Literal["read", "write", "irreversible"]
Decision = Literal["allow", "ask", "deny"]

RISKS: tuple[Risk, ...] = ("read", "write", "irreversible")


@dataclass
class PermissionPolicy:
    """每一级风险默认怎么处理；tools 按工具名覆盖默认值"""

    read: Decision = "allow"
    write: Decision = "ask"
    irreversible: Decision = "ask"
    tools: dict[str, Decision] = field(default_factory=dict)


DEFAULT_POLICY = PermissionPolicy(
    read="allow",
    write="ask",
    irreversible="ask",
    tools={"remember": "allow", "forget": "allow"},
)

RISK_NAMES: dict[Risk, str] = {
    "read": "只读",
    "write": "可写",
    "irreversible": "不可逆",
}


class _RiskedTool(Protocol):
    name: str
    risk: Any
    requires_approval: Any


def describe_risk(risk: Risk) -> str:
    return RISK_NAMES[risk]


def risk_of(tool: _RiskedTool, input: Any) -> Risk:
    declared = getattr(tool, "risk", None)
    if declared is not None:
        return declared(input) if callable(declared) else declared
    requires_approval = getattr(tool, "requires_approval", False)
    needs_approval = (
        requires_approval(input)
        if callable(requires_approval)
        else requires_approval is True
    )
    return "write" if needs_approval else "read"


def decide(
    policy: PermissionPolicy,
    tool: _RiskedTool,
    input: Any,
    grants: AbstractSet[str] | None = None,
) -> Decision:
    risk = risk_of(tool, input)
    decision = (policy.tools or {}).get(tool.name) or getattr(policy, risk)
    if (
        decision == "ask"
        and risk != "irreversible"
        and grants is not None
        and tool.name in grants
    ):
        return "allow"
    return decision
