from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    answer_from_facts,
    apply_candidates,
    estimate_tokens,
    extract_profile_candidates,
)
from model_provider import build_chat_model, message_text

BASELINE_SYSTEM_PROMPT = (
    "Bạn là trợ lý tiếng Việt. Chỉ dùng lịch sử của thread hiện tại; trả lời ngắn gọn, đúng sự thật, "
    "không bịa thông tin người dùng chưa nói trong thread này."
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ nhớ trong một thread (within-session), không có `User.md`.

    Lịch sử được giữ theo khoá (user_id, thread_id) nên hai user dùng trùng tên thread không thấy
    lịch sử của nhau; counter công khai theo `thread_id` (cộng mọi user của thread đó).
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._thread_tokens: dict[str, int] = {}
        self._thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        return f"{user_id}\x1f{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(thread_id, message, user_id=user_id)

    def token_usage(self, thread_id: str) -> int:
        return self._thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self._thread_prompt_tokens.get(thread_id, 0)

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _record(self, thread_id: str, session: SessionState, message: str, answer: str, prompt_tokens: int) -> None:
        turn_tokens = estimate_tokens(message) + estimate_tokens(answer)
        session.token_usage += turn_tokens
        session.prompt_tokens_processed += prompt_tokens
        self._thread_tokens[thread_id] = self._thread_tokens.get(thread_id, 0) + turn_tokens
        self._thread_prompt_tokens[thread_id] = self._thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

    def _reply_offline(self, thread_id: str, message: str, user_id: str = "") -> dict[str, Any]:
        """Offline xác định: đọc fact từ chính lịch sử thread, không mang sang thread khác."""

        session = self.sessions.setdefault(self._key(user_id, thread_id), SessionState())
        session.messages.append({"role": "user", "content": message})
        # Prompt của lượt này = toàn bộ lịch sử thread (gồm user hiện tại đúng một lần).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts = apply_candidates(facts, extract_profile_candidates(item["content"]), DEFAULT_CONFIDENCE_THRESHOLD)
        answer = answer_from_facts(message, facts)

        session.messages.append({"role": "assistant", "content": answer})
        self._record(thread_id, session, message, answer, prompt_tokens)
        return {"response": answer, "prompt_tokens": prompt_tokens, "mode": "offline"}

    # ------------------------------------------------------------------
    # Bonus B3: live mode (chỉ bật khi LLM_PROVIDER + key có trong môi trường)
    # ------------------------------------------------------------------

    def _maybe_build_langchain_agent(self):
        """Live baseline: chat model thật + lịch sử thread tự quản (tương đương InMemorySaver)."""

        return build_chat_model(self.config.model)

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(self._key(user_id, thread_id), SessionState())
        session.messages.append({"role": "user", "content": message})
        payload = [("system", BASELINE_SYSTEM_PROMPT)] + [(m["role"], m["content"]) for m in session.messages]
        prompt_tokens = estimate_tokens(BASELINE_SYSTEM_PROMPT) + sum(
            estimate_tokens(m["content"]) for m in session.messages
        )
        result = self.langchain_agent.invoke(payload)
        answer = message_text(result).strip()
        usage = getattr(result, "usage_metadata", None) or {}
        session.messages.append({"role": "assistant", "content": answer})
        self._record(thread_id, session, message, answer, prompt_tokens)
        return {"response": answer, "prompt_tokens": prompt_tokens, "mode": "live", "api_usage": dict(usage)}
