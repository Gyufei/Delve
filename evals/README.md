# 评估

存放评估数据集、评估基线以及每次评估运行的结果，用于对比模型、提示词和检索策略的效果。

## 目录约定

- `rag/eval.py`：检索评估脚本，对比向量、关键词、混合、重排与查询改写。
- `rag/rewrite.py`：查询改写的多查询检索，供评估脚本使用，不在主链路上。
- `rag/qa.json`：检索评估问答集，每项包含 `question`、`path`、`heading`（答案所在块），可选 `answer` 和 `kind`。
- `rag/docs/`：问答集配套的示例文档，用于离线跑通评估。
- `runs/`：评估运行结果，文件名带时间戳或版本号，便于回归对比。
- `baseline.json`：当前认可的基线结果。

## 常用命令

```bash
# 用示例文档和问答集评估向量、关键词、混合、重排与查询改写
uv run python -m evals.rag.eval evals/rag/docs evals/rag/qa.json
```
