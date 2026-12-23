# AGENTS.md

## 项目概览

- delve 是一个 Python 3.12+ 的 Agent 项目，使用 `uv` 管理依赖，源码位于 `src/delve/`。
- 模型调用与 Agent 循环手写实现，不引入 OpenAI / Anthropic 官方 SDK，也不使用 LangChain、LlamaIndex、LangGraph、CrewAI 等 Agent 框架。
- 运行时依赖保持精简：`httpx`、`pydantic`、`python-dotenv`、MCP 官方 `mcp` SDK 和中文分词库 `jieba`。需要新依赖时先确认标准库或现有依赖无法满足，必须新增时用 `uv add`，并同步更新 README 的依赖说明。
- 功能清单、运行方式和目录结构以 `README.md` 为准。开始改动前先读其中的「功能特性」和「当前结构」；功能状态或模块边界变化时同步更新 README。

## 常用命令

```bash
uv sync
uv run delve
.venv/bin/delve
uv run pytest
```

## 关键约束

- 模型协议适配分别放在 `llm/openai.py`、`llm/anthropic.py`，由 `llm/providers.py` 按协议创建。新增协议时实现 `Model` 接口并注册到 `PROVIDERS`。
- 模型配置只在程序入口读取，Agent 通过构造函数接收注入的 `Model`，不要在 Agent 循环内部读取环境变量。
- SSE 解析放在 `llm/sse.py`；用量与费用计算放在 `core/usage.py`；错误分类与重试放在 `llm/errors.py` / `llm/retry.py`，重试只包裹模型调用，不重复执行工具。
- 工具定义、参数校验、审批和并行执行放在 `core/tool.py` / `tools/`。有副作用的工具执行前需要用户确认且默认拒绝；文件工具的读写范围限制在 `AGENT_WORKSPACE`。
- MCP 的传输、协议协商与 JSON-RPC 消息交给官方 `mcp` SDK；`integrations/mcp/` 保留配置解析、环境变量展开、工具转换、审批规则、多服务器状态与容错。
- 分层约定：`core/` 只依赖自身；`llm/`、`tools/`、`integrations/`、`rag/` 依赖 `core/`；只有 `cli/` 负责读取环境变量并装配各层。
- 功能按小步、独立、可插拔的方式实现，避免为假设需求提前抽象。
- 面向用户的 CLI 文案使用中文；注释只解释不明显的约束或原因。

## 验证

- 改动后至少离线验证主链路：模型调用使用本地假模型或模拟 SSE 服务，MCP 使用本地 fixture 或临时模拟服务器，不需要真实 API Key。
- 临时验证脚本和数据放在 `/tmp`，验证后删除；仓库只保留主链路改动和必要的文档更新。
- 结束前确认涉及的调用链（CLI 启动、工具执行与审批、错误分支等）已覆盖，并检查 `git status` 只包含预期文件。

## 协作与提交

- `.env` 只保存在本地且已被忽略；需要新增环境变量时写入 `.env.example`，真实密钥不进入仓库。
- 一个功能点对应一个 commit；提交信息使用中文，只描述本次功能点。
- 文档、注释、配置示例和提交信息只描述项目自身的功能与实现，不引用外部课程、教程或天数编号。
- 改动完成后先汇报结果，收到用户明确要求后再 commit、push、创建 PR 或改写提交历史。
