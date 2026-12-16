from __future__ import annotations

import argparse
import dataclasses
import json
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)
_HEDGES = ("chưa có thông tin", "không biết", "chưa đủ thông tin", "không rõ")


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
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path}: dataset phải là list conversation")
    for conv in data:
        missing = {"id", "user_id", "turns", "recall_questions"} - set(conv)
        if missing:
            raise ValueError(f"{path}: conversation thiếu field {sorted(missing)}")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """Đủ mọi chuỗi kỳ vọng = 1, có một phần = 0.5, không có (hoặc expected rỗng) = 0."""

    if not expected:
        return 0
    answer_n = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in answer_n)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic 0–5 (không phải đánh giá ngữ nghĩa của model thật).

    quality = 3 × recall_points + 1 (ngắn gọn: 1–60 từ) + 1 (không rào đón kiểu "chưa có thông tin").
    Câu trả lời rỗng = 0.
    """

    text = (answer or "").strip()
    if not text:
        return 0.0
    score = 3 * recall_points(text, expected)
    if len(text.split()) <= 60:
        score += 1
    if not any(h in _norm(text) for h in _HEDGES):
        score += 1
    return float(max(0.0, min(5.0, score)))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua mọi conversation theo giao thức thống nhất (docs/contracts.md)."""

    users = sorted({str(conv["user_id"]) for conv in conversations})
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []

    for conv in conversations:
        user, conv_id = str(conv["user_id"]), str(conv["id"])
        train_thread = f"{conv_id}::train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user, train_thread, turn)
        # Recall ngay sau conversation; mỗi câu một thread mới chưa có message.
        for index, item in enumerate(conv["recall_questions"], start=1):
            recall_thread = f"{conv_id}::recall-{index}"
            threads.append(recall_thread)
            answer = str(agent.reply(user, recall_thread, str(item["question"]))["response"])
            expected = list(item.get("expected_contains", []))  # chỉ hàm chấm dùng expected
            recalls.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    growth = sum(agent.memory_file_size(user) - size_before[user] for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        response_quality=round(sum(qualities) / len(qualities), 4) if qualities else 0.0,
        memory_growth_bytes=growth,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    table = [
        (
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.4f}",
            f"{row.response_quality:.4f}",
            row.memory_growth_bytes,
            row.compactions,
        )
        for row in rows
    ]
    try:
        from tabulate import tabulate

        return tabulate(table, headers=COLUMNS, tablefmt="github")
    except ImportError:  # pragma: no cover - tabulate có trong requirements
        lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in table]
        return "\n".join(lines)


def _suite_stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c["recall_questions"]) for c in conversations)
    return f"{len(conversations)} conversation, {turns} lượt, {questions} câu recall"


def run_suite(title: str, conversations: list[dict[str, Any]], base_config, live: bool = False) -> list[BenchmarkRow]:
    """Mỗi suite: state tạm mới, agent mới, cùng input/thứ tự cho Baseline và Advanced."""

    rows = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
            suite_config = dataclasses.replace(base_config, state_dir=Path(tmp))
            agent = cls(suite_config, force_offline=not live)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    print(f"## {title} ({_suite_stats(conversations)})\n")
    print(format_rows(rows))
    print()
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Day18 memory benchmark")
    parser.add_argument("--live", action="store_true", help="bonus B3: gọi LLM thật theo .env (mặc định offline)")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    if args.live and not config.live_mode:
        raise SystemExit("--live cần LLM_PROVIDER + API key trong .env và LAB_FORCE_OFFLINE khác 1.")
    standard = load_conversations(root / "lab/raw-data/conversations.json")
    stress = load_conversations(root / "lab/raw-data/advanced_long_context.json")

    mode = f"live ({config.model.provider}/{config.model.model_name})" if args.live else "offline"
    print(f"# Day18 memory benchmark — mode: {mode}")
    print(
        f"compact_threshold_tokens={config.compact_threshold_tokens}, "
        f"compact_keep_messages={config.compact_keep_messages}, "
        f"confidence_threshold={config.confidence_threshold}\n"
    )
    run_suite("Standard benchmark", standard, config, live=args.live)
    run_suite("Long-context stress benchmark", stress, config, live=args.live)
    print(
        "Quality = 3×recall + 1 (≤60 từ) + 1 (không rào đón); token ước lượng = ceil(ký tự/4), "
        "không phải hóa đơn API."
    )


if __name__ == "__main__":
    main()
