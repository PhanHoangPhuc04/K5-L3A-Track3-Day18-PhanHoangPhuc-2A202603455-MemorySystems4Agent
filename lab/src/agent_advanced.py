from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_candidates,
    merge_fact,
)
from model_provider import build_chat_model, message_text

ADVANCED_SYSTEM_PROMPT = (
    "Bạn là trợ lý tiếng Việt có bộ nhớ dài hạn. Hồ sơ User.md bên dưới là nguồn sự thật về người dùng; "
    "luôn dùng giá trị hiện tại trong hồ sơ, không nhắc giá trị cũ đã bị đính chính. Trả lời ngắn gọn."
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp nhớ.

    1. within-session: recent messages trong `CompactMemoryManager` (khoá theo user + thread)
    2. persistent: `User.md` của từng user qua `UserProfileStore`
    3. compact: summary cho thread dài
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_keys: dict[str, set[str]] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    # ------------------------------------------------------------------
    # API công khai
    # ------------------------------------------------------------------

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, ()))

    def context(self, user_id: str) -> AgentContext:
        return AgentContext(user_id=user_id, memory_path=str(self.profile_store.path_for(user_id)))

    # ------------------------------------------------------------------
    # Các bước dùng chung offline/live
    # ------------------------------------------------------------------

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}\x1f{thread_id}"
        self._thread_keys.setdefault(thread_id, set()).add(key)
        return key

    def _update_profile(self, user_id: str, message: str) -> list[str]:
        """Bước 1–2: trích fact (lọc theo confidence threshold) rồi ghi vào User.md."""

        changed: list[str] = []
        threshold = float(self.config.confidence_threshold)
        for item in extract_profile_candidates(message):
            if float(item["confidence"]) < threshold:
                continue
            field_name = str(item["field"])
            current = self.profile_store.facts(user_id).get(field_name)
            value = merge_fact(field_name, current, str(item["value"]), str(item["mode"]))
            if value != current and self.profile_store.upsert_fact(user_id, field_name, value):
                changed.append(field_name)
        return changed

    def _record(self, thread_id: str, message: str, answer: str, prompt_tokens: int) -> None:
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(answer)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        self._update_profile(user_id, message)
        key = self._memory_key(user_id, thread_id)
        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        answer = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", answer)
        self._record(thread_id, message, answer, prompt_tokens)
        return {"response": answer, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """User.md + summary + recent messages (đã gồm message user hiện tại đúng một lần)."""

        key = self._memory_key(user_id, thread_id)
        profile_tokens = estimate_tokens(self.profile_store.read_text(user_id))
        return profile_tokens + self.compact_memory.context_tokens(key)

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời từ hồ sơ bền vững (chỉ giá trị hiện tại), không đọc đáp án benchmark."""

        return answer_from_facts(message, self.profile_store.facts(user_id))

    # ------------------------------------------------------------------
    # Bonus B3: live mode
    # ------------------------------------------------------------------

    def _maybe_build_langchain_agent(self):
        """Live: model thật đọc User.md + summary + recent; ghi User.md vẫn bằng extractor xác định
        (để correction/nhiễu được kiểm soát giống offline và không phụ thuộc tool-calling của model)."""

        return build_chat_model(self.config.model)

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        self._update_profile(user_id, message)
        key = self._memory_key(user_id, thread_id)
        self.compact_memory.append(key, "user", message)
        profile = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(key)
        system = ADVANCED_SYSTEM_PROMPT + "\n\n" + (profile or "(chưa có hồ sơ)")
        if ctx["summary"]:
            system += "\n\nTóm tắt phần hội thoại cũ:\n" + str(ctx["summary"])
        payload = [("system", system)] + [(m["role"], m["content"]) for m in ctx["messages"]]
        prompt_tokens = estimate_tokens(ADVANCED_SYSTEM_PROMPT) + self._estimate_prompt_context_tokens(user_id, thread_id)
        result = self.langchain_agent.invoke(payload)
        answer = message_text(result).strip()
        self.compact_memory.append(key, "assistant", answer)
        self._record(thread_id, message, answer, prompt_tokens)
        usage = getattr(result, "usage_metadata", None) or {}
        return {"response": answer, "prompt_tokens": prompt_tokens, "mode": "live", "api_usage": dict(usage)}
