from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Load a benchmark dataset without modifying its source file."""
    with path.open(encoding="utf-8") as dataset:
        conversations = json.load(dataset)
    if not isinstance(conversations, list):
        raise ValueError(f"Expected a list of conversations in {path}")
    return conversations


def recall_points(answer: str, expected: list[str]) -> float:
    """Score expected facts by normalized substring coverage."""
    if not expected:
        return 0.0
    normalized_answer = unicodedata.normalize("NFC", answer).casefold()
    matches = sum(
        unicodedata.normalize("NFC", fact).casefold() in normalized_answer
        for fact in expected
    )
    if matches == len(expected):
        return 1.0
    return 0.5 if matches else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Score recall coverage (0-4) plus a small non-empty-answer bonus (0-1).

    This is a deterministic surface heuristic, not a semantic quality judgment.
    """
    coverage = 0.0
    if expected:
        normalized_answer = unicodedata.normalize("NFC", answer).casefold()
        coverage = sum(
            unicodedata.normalize("NFC", fact).casefold() in normalized_answer
            for fact in expected
        ) / len(expected)
    nonempty_bonus = 1.0 if answer.strip() else 0.0
    return 4.0 * coverage + nonempty_bonus


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """TODO CP4: evaluate one agent over many conversations.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    users = {conversation["user_id"] for conversation in conversations}
    memory_before = sum(agent.memory_file_size(user_id) for user_id in users)
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    threads: list[str] = []

    for conversation_index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        conversation_id = str(conversation.get("id", conversation_index))
        training_thread = f"benchmark-{conversation_index}-{conversation_id}-training"
        threads.append(training_thread)

        for message in conversation.get("turns", []):
            agent.reply(user_id, training_thread, message)

        for recall_index, recall in enumerate(conversation.get("recall_questions", [])):
            thread_id = f"benchmark-{conversation_index}-{conversation_id}-recall-{recall_index}"
            threads.append(thread_id)
            result = agent.reply(user_id, thread_id, recall["question"])
            answer = result["response"]
            expected = recall.get("expected_contains", [])
            # Expected answers are used only here, never passed to the agent.
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread_id) for thread_id in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread_id) for thread_id in threads),
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user_id) for user_id in users) - memory_before,
        compactions=sum(agent.compaction_count(thread_id) for thread_id in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format all required benchmark metrics as a Markdown table."""
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_rows = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    widths = [max(len(str(header)), *(len(str(row[index])) for row in table_rows)) for index, header in enumerate(headers)]
    line = "| " + " | ".join("-" * width for width in widths) + " |"
    render = lambda row: "| " + " | ".join(str(value).ljust(widths[index]) for index, value in enumerate(row)) + " |"
    return "\n".join([render(headers), line, *(render(row) for row in table_rows)])


def main() -> None:
    """TODO CP4: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    config = load_config(Path(__file__).resolve().parents[2])

    suites = (
        ("Standard benchmark", config.data_dir / "conversations.json"),
        ("Long-context stress benchmark", config.data_dir / "advanced_long_context.json"),
    )
    for suite_name, dataset_path in suites:
        conversations = load_conversations(dataset_path)
        rows: list[BenchmarkRow] = []
        for agent_name, agent_type in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            # Each agent gets an independent clean state for every suite.
            with tempfile.TemporaryDirectory(prefix="memory-benchmark-") as state_dir:
                isolated_config = replace(config, state_dir=Path(state_dir))
                agent = agent_type(isolated_config, force_offline=True)
                rows.append(run_agent_benchmark(agent_name, agent, conversations, isolated_config))
        print(f"## {suite_name}")
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
