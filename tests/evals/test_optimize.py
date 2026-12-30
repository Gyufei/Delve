from delve.core.usage import Price, Usage
from delve.llm.providers import create_model

from evals.agent.dataset import parse_dataset
from evals.agent.env import DATASET_FILE, start_eval_env
from evals.agent.optimize import (
    ResearchConfig,
    cost_reduction,
    price_of,
    with_config,
)
from evals.agent.regression import (
    Comparison,
    CostComparison,
    CostStats,
    RecordInfo,
)
from evals.agent.run import research_target, run_eval
from tests.helpers.fake_model import ScriptedModel


def usage(input_tokens: int, output_tokens: int) -> Usage:
    return Usage(input_tokens=input_tokens, output_tokens=output_tokens)


def comparison(
    base_cost: float | None,
    cand_cost: float | None,
    base_usage: Usage | None = None,
    cand_usage: Usage | None = None,
) -> Comparison:
    return Comparison(
        baseline=RecordInfo("base", "a", "v1"),
        candidate=RecordInfo("cand", "b", "v1"),
        dataset_changed=False,
        shared=1,
        added=[],
        removed=[],
        graders=[],
        cost=CostComparison(
            baseline=CostStats(
                usage=base_usage or usage(1000, 100),
                median_ms=0,
                errors=0,
                cost_per_case=base_cost,
            ),
            candidate=CostStats(
                usage=cand_usage or usage(500, 50),
                median_ms=0,
                errors=0,
                cost_per_case=cand_cost,
            ),
        ),
    )


def test_cost_reduction_uses_cost_when_prices_exist():
    assert cost_reduction(comparison(0.01, 0.006)) == 0.4


def test_cost_reduction_falls_back_to_weighted_tokens():
    assert cost_reduction(comparison(None, None)) == 0.5
    assert (
        cost_reduction(
            comparison(
                None,
                None,
                usage(1000, 0),
                usage(0, 250),
            )
        )
        == 0
    )
    assert (
        cost_reduction(
            comparison(
                None,
                None,
                usage(0, 0),
                usage(0, 0),
            )
        )
        == 0
    )


def test_price_of_matches_model_name():
    model = ScriptedModel(name="openai:a")
    price = Price(input=2, output=8)
    assert price_of({model.name: price}, model) == price
    assert price_of({}, model) is None


def test_with_config_overrides_page_size():
    class Setup:
        page_size = None

    setup = Setup()
    make_setup = lambda: setup
    model = ScriptedModel(name="lean")
    configured = with_config(
        make_setup,
        ResearchConfig(
            name="lean",
            model=model,
            page_size=2000,
        ),
    )
    assert configured().page_size == 2000
    unchanged = with_config(
        make_setup,
        ResearchConfig(name="base", model=model),
    )
    assert unchanged() is setup


def test_page_size_shrinks_fetched_page_in_eval_target(mock_llm):
    cases = parse_dataset(
        DATASET_FILE.read_text(encoding="utf-8")
    )
    case = next(item for item in cases if item.id == "web-latency")
    with start_eval_env() as env:
        model = create_model("openai")
        mock_llm.reply(
            tool_calls=[
                {
                    "name": "fetch_page",
                    "arguments": {
                        "url": f"{env.web.base}/long.html"
                    },
                }
            ]
        )
        mock_llm.reply(content="答案藏在最后一段 [1]。")
        config = ResearchConfig(
            name="lean",
            model=model,
            page_size=500,
        )
        setup = with_config(env.make_setup, config)()
        assert setup.page_size == 500
        result = run_eval(
            [case],
            research_target(lambda: setup, model),
        )
    item = result.results[0]
    assert item.error is None
    body = mock_llm.requests[1]
    tool_message = next(
        message
        for message in body["messages"]
        if message.get("role") == "tool"
    )
    assert len(str(tool_message["content"])) < 1000
    assert "用 page=2 读下一页" in str(tool_message["content"])
