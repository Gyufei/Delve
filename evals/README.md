# 评估

存放评估数据集、评估基线以及每次评估运行的结果，用于对比模型、提示词、工具与研究流程的效果；评估代码不在主链路上。

## 目录约定

- `agent/`：研究助手评估。
  - `dataset.py`：解析并校验评估集，支持按标签或 id 筛选、标签统计。
  - `run.py`：并行运行每条用例、收集回答 / 工具调用 / 引用 / 用时与用量，检查期望事实并输出汇总。
  - `graders.py`：代码评分器（事实、引用、轨迹）、LLM 细则评分、成对比较、人工标注校准与多遍运行方差统计。
  - `regression.py`：评估记录 JSON 存取、评估集版本、基线与回归对比、门禁策略、模型横评及 Markdown 报告。
  - `pipeline.py`：`evaluate` / `check` 组合评估运行、评分、基线对比与门禁。
  - `env.py`：固定离线环境，启动假网页与搜索服务、给本地示例文档建索引，并为每条用例创建临时工作目录。
  - `fake_web.py`：假互联网与假搜索服务，提供评估集中用到的网页和搜索路由。
  - `cli.py`：本地命令行入口。
  - `data/research.jsonl`：研究助手评估集，一行一条 JSON，`//` 开头为注释。
  - `data/judge-labels.jsonl`：用于校准 LLM 评审的人工标注，正负样本各占一半。
- `rag/eval.py`：检索评估脚本，对比向量、关键词、混合、重排与查询改写。
- `rag/rewrite.py`：查询改写的多查询检索，供评估脚本使用，不在主链路上。
- `rag/qa.json`：检索评估问答集，每项包含 `question`、`path`、`heading`（答案所在块），可选 `answer` 和 `kind`。
- `rag/docs/`：问答集配套的示例文档，用于离线跑通评估。
- `runs/`：评估运行结果，文件名带时间戳或版本号，便于回归对比。
- `baseline.json`：当前认可的基线结果（按需生成）。

## 研究助手评估集字段

- `id`：唯一且只包含小写字母、数字与连字符。
- `question`：用户问题。
- `tags`：分组统计与筛选标签，例如 `web`、`docs`、`multi-hop`、`unanswerable`、`chat`；带 `must-pass` 的用例在门禁里不允许回归。
- `expected`：全部可选：
  - `facts`：回答必须包含的事实，每项是字符串或同义表述数组，数组表示命中任意一个即可。
  - `forbidden`：回答里不允许出现的文本。
  - `sources`：需要引用的来源，网页写路径（如 `/benchmark.html`），本地文档写 `doc:<相对路径>`。
  - `tools`：期望调用的工具名序列，实际轨迹需要按顺序包含它（允许穿插其他调用）。
  - `max_tool_calls`：最多允许的工具调用次数，`0` 表示不该调用工具。
  - `unanswerable`：资料里没有答案，回答需要明确说明没有查到，且不能引用来源。
- `notes`：可选说明。

## 常用命令

```bash
# 用示例文档和问答集评估向量、关键词、混合、重排与查询改写
uv run python -m evals.rag.eval evals/rag/docs evals/rag/qa.json

# 只跑一条研究助手用例
uv run python -m evals.agent.cli --ids web-latency

# 跑多遍并增加 LLM 细则评分
uv run python -m evals.agent.cli --name main --repeat 3 --judge

# 对比基线并生成门禁报告（不符合门禁时退出码为 1）
uv run python -m evals.agent.cli --name pr --baseline evals/baseline.json --report eval-report.md

# 把最近一次结果存成基线
uv run python -m evals.agent.cli --name main --update-baseline
```

研究助手评估需要配置对话模型与 embedding（与主程序使用同一套环境变量）。离线测试通过本地模拟服务提供模型与 embedding，不需要真实 API Key。
