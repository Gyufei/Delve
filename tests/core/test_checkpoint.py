import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from delve.core.checkpoint import open_checkpoint


def test_checkpoint_step_caches_success_but_not_failure(tmp_path):
    file = tmp_path / "nested" / "checkpoint.json"
    checkpoint = open_checkpoint(file)
    assert checkpoint.get("missing") is None
    assert checkpoint.step("plan", lambda: {"steps": ["甲"]}) == {"steps": ["甲"]}
    assert checkpoint.step("plan", lambda: pytest.fail("不该再执行")) == {"steps": ["甲"]}

    def boom():
        raise RuntimeError("失败")

    with pytest.raises(RuntimeError):
        checkpoint.step("bad", boom)
    assert not checkpoint.has("bad")
    assert checkpoint.keys() == ["plan"]
    assert json.loads(file.read_text(encoding="utf-8")) == {"plan": {"steps": ["甲"]}}


def test_checkpoint_concurrent_sets_persist_atomically(tmp_path):
    file = tmp_path / "nested" / "checkpoint.json"
    checkpoint = open_checkpoint(file)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda item: checkpoint.set(*item), [("a", 1), ("b", 2), ("c", 3)]))
    reopened = open_checkpoint(file)
    assert sorted(reopened.keys()) == ["a", "b", "c"]
    assert reopened.get("c") == 3
    assert json.loads(file.read_text(encoding="utf-8"))["c"] == 3
