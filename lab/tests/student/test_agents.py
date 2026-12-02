from __future__ import annotations

import json
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore
import agent_advanced


def make_config(tmp_path: Path):
    """Build an offline config whose state is isolated to this test."""
    config = load_config(tmp_path)
    config.state_dir = tmp_path / "state"
    config.compact_threshold_tokens = 80
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")

    assert store.read_text("learner") == ""
    path = store.write_text("learner", "Sống ở Huế; thích Python.")
    assert path.is_file()
    assert path.name == "User.md"
    assert store.read_text("learner") == "Sống ở Huế; thích Python."
    assert store.edit_text("learner", "Huế", "Đà Lạt") is True
    assert store.read_text("learner") == "Sống ở Đà Lạt; thích Python."
    assert store.edit_text("learner", "không có", "khác") is False


def test_compact_trigger(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    recent = ("Ghi chú gần đây về công việc. ", "Chi tiết mới nhất cần giữ.")
    for index in range(12):
        agent.reply("learner", "long-thread", "Bối cảnh kỹ thuật dài để kiểm tra compact. " * 10 + str(index))
    for message in recent:
        agent.reply("learner", "long-thread", message)

    assert agent.compaction_count("long-thread") > 0
    context = agent.compact_memory.context("long-thread")
    assert context["summary"].strip()
    kept_user_messages = [item["content"] for item in context["messages"] if item["role"] == "user"]
    assert kept_user_messages[-2:] == list(recent)


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("learner", "learning", "Mình tên là Minh Châu.")
    restarted = AdvancedAgent(config, force_offline=True)
    advanced_answer = restarted.reply("learner", "recall", "Mình tên gì?")["response"].casefold()
    assert "minh châu" in advanced_answer

    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("learner", "learning", "Mình tên là Minh Châu.")
    baseline_answer = baseline.reply("learner", "recall", "Mình tên gì?")["response"].casefold()
    assert "minh châu" not in baseline_answer


def test_profile_confidence_threshold_controls_persistence(tmp_path: Path) -> None:
    low_config = make_config(tmp_path / "low")
    low_config.confidence_threshold = 0.8
    high_config = make_config(tmp_path / "high")
    high_config.confidence_threshold = 0.95

    message = "Mình tên là Minh Châu."
    low_agent = AdvancedAgent(low_config, force_offline=True)
    high_agent = AdvancedAgent(high_config, force_offline=True)
    low_agent.reply("learner", "thread", message)
    high_agent.reply("learner", "thread", message)

    assert "minh châu" in low_agent.profile_store.read_text("learner").casefold()
    assert high_agent.profile_store.read_text("learner") == ""


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    baseline_config = make_config(tmp_path / "baseline")
    advanced_config = make_config(tmp_path / "advanced")
    baseline = BaselineAgent(baseline_config, force_offline=True)
    advanced = AdvancedAgent(advanced_config, force_offline=True)
    for index in range(24):
        message = ("Thông tin kỹ thuật và bối cảnh hệ thống để thử tải prompt. " * 8) + str(index)
        baseline.reply("reader", "long-thread", message)
        advanced.reply("reader", "long-thread", message)

    baseline_load = baseline.prompt_token_usage("long-thread")
    advanced_load = advanced.prompt_token_usage("long-thread")
    assert baseline_load > 0
    assert advanced.compaction_count("long-thread") > 0
    assert 0 < advanced_load < baseline_load


def test_opt_in_profile_decay_expires_stale_facts_but_keeps_fresh_corrections(tmp_path: Path, monkeypatch) -> None:
    """Expiry reduces stale recall, but can also forget a still-valid fact."""
    monkeypatch.setenv("PROFILE_FACT_MAX_AGE_SECONDS", "100")
    clock = [1_000.0]
    monkeypatch.setattr(agent_advanced.time, "time", lambda: clock[0])
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("learner", "facts", "Mình tên là Minh Châu.")
    metadata_path = agent.profile_store.path_for("learner").with_name("User.md.meta.json")
    saved = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert saved["name"] == 1_000.0

    clock[0] += 50
    agent.reply("learner", "facts", "Mình tên là Lan Anh.")
    clock[0] += 60
    answer = agent.reply("learner", "recall", "Mình tên gì?")["response"].casefold()
    assert "lan anh" in answer
    assert "minh châu" not in answer

    clock[0] += 101
    expired = agent.reply("learner", "later", "Mình tên gì?")["response"]
    assert "tên:" not in expired.casefold()
    assert "name" not in json.loads(metadata_path.read_text(encoding="utf-8"))


def test_live_model_construction_is_explicitly_gated(tmp_path: Path, monkeypatch) -> None:
    calls = []
    sentinel = object()
    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda model: calls.append(model) or sentinel)
    config = make_config(tmp_path)

    config.live_mode = False
    offline = AdvancedAgent(config)
    assert offline.langchain_agent is None
    assert calls == []

    config.live_mode = True
    forced_offline = AdvancedAgent(config, force_offline=True)
    assert forced_offline.langchain_agent is None
    assert calls == []

    live = AdvancedAgent(config)
    assert live.langchain_agent is sentinel
    assert calls == [config.model]


def test_live_response_uses_mock_model_and_persists_thread_memory(tmp_path: Path, monkeypatch) -> None:
    class FakeResponse:
        content = "Mock response"
        usage_metadata = {"input_tokens": 13, "output_tokens": 4}

    class FakeModel:
        def __init__(self):
            self.invocations = []
            self.bound_options = None

        def bind(self, **options):
            self.bound_options = options
            return self

        def invoke(self, messages):
            self.invocations.append(messages)
            return FakeResponse()

    model = FakeModel()
    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda _config: model)
    config = make_config(tmp_path)
    config.live_mode = True
    agent = AdvancedAgent(config)

    result = agent.reply("learner", "thread", "Mình tên là Minh Châu.")

    assert result["response"] == "Mock response"
    assert result["mode"] == "live"
    assert result["prompt_tokens"] > 0
    assert agent.token_usage("thread") == 17
    assert agent.prompt_token_usage("thread") == result["prompt_tokens"]
    assert model.bound_options == {"max_output_tokens": 16}
    assert "minh châu" in agent.profile_store.read_text("learner").casefold()
    assert model.invocations[0][0]["role"] == "system"
    assert "minh châu" in model.invocations[0][0]["content"].casefold()

    agent.reply("learner", "thread", "Tiếp tục nhé.")
    assert any(item["role"] == "assistant" and item["content"] == "Mock response" for item in model.invocations[1])
