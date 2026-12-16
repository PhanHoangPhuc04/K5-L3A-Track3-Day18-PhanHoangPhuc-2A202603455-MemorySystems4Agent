from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field "cộng dồn" (nhiều giá trị) và field "ghi đè" (một giá trị hiện tại).
LIST_FIELDS = {"interests": 8, "response_style": 3}
LIST_SEPARATOR = " / "
PROFILE_HEADER = "# User.md — hồ sơ bền vững\n\n"
_LABEL_TO_FIELD = {label: key for key, label in PROFILE_FIELDS.items()}

# Độ tin cậy của một fact (bonus B1): câu khẳng định trực tiếp = cao, câu rào đón = thấp.
CONFIDENCE_HIGH = 0.9
CONFIDENCE_LOW = 0.4
DEFAULT_CONFIDENCE_THRESHOLD = 0.7
_HEDGE_PATTERN = re.compile(
    r"\b(hình như|có lẽ|chắc là|chắc sẽ|có khi|đang cân nhắc|cân nhắc|dự định|định|sắp|biết đâu|không chắc)\b"
)


def estimate_tokens(text: str) -> int:
    """Ước lượng token dùng chung cho mọi agent: ceil(số ký tự sau strip / 4), chuỗi trắng = 0."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return math.ceil(len(stripped) / 4)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


# ---------------------------------------------------------------------------
# Lớp 2: persistent memory `User.md`
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"[\w-]+(?:\.[\w-]+)*")


@dataclass
class UserProfileStore:
    """Persistent storage cho `User.md`: mỗi user một file `<root>/<user>/User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        """Trả đường dẫn hồ sơ; ID không an toàn (`..`, `/`, `\\`, `:`...) bị từ chối bằng ValueError.

        ID chỉ gồm chữ thường/số/`_`/`-` dùng nguyên tên thư mục. ID có chữ hoa hoặc ký tự
        Unicode được thêm hậu tố băm để hai ID khác nhau không trùng thư mục trên ổ đĩa
        không phân biệt hoa thường (macOS, Windows).
        """

        if not isinstance(user_id, str):
            raise ValueError("user_id phải là chuỗi")
        raw = unicodedata.normalize("NFC", user_id)
        if not raw or len(raw) > 128 or not _SAFE_ID.fullmatch(raw):
            raise ValueError(f"user_id không an toàn: {user_id!r}")
        if re.fullmatch(r"[a-z0-9_-]+", raw):
            folder = raw
        else:
            digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
            ascii_part = re.sub(r"[^a-z0-9_-]+", "_", raw.casefold()).strip("_") or "user"
            folder = f"{ascii_part}-{digest}"
        root = self.root_dir.resolve()
        path = (root / folder / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"user_id thoát khỏi thư mục hồ sơ: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helper có cấu trúc: dòng `- <Nhãn>: <giá trị>` -------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def upsert_fact(self, user_id: str, field_name: str, value: str) -> bool:
        """Ghi/sửa một field. Sửa bằng `edit_text` để chỉ thay đúng dòng cũ; trả True nếu file đổi."""

        label = PROFILE_FIELDS.get(field_name, field_name)
        new_line = f"- {label}: {value}"
        content = self.read_text(user_id)
        if not content:
            self.write_text(user_id, PROFILE_HEADER + new_line + "\n")
            return True
        match = re.search(rf"^- {re.escape(label)}: .*$", content, flags=re.MULTILINE)
        if match:
            if match.group(0) == new_line:
                return False
            return self.edit_text(user_id, match.group(0), new_line)
        if not content.endswith("\n"):
            content += "\n"
        self.write_text(user_id, content + new_line + "\n")
        return True


def parse_profile(text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in (text or "").splitlines():
        match = re.match(r"^- (.+?): (.+)$", line.strip())
        if match:
            key = _LABEL_TO_FIELD.get(match.group(1), match.group(1))
            facts[key] = match.group(2).strip()
    return facts


# ---------------------------------------------------------------------------
# Trích fact từ lời người dùng
# ---------------------------------------------------------------------------

_QUESTION_END = re.compile(r"(?:\b(?:gì|đâu|nào|sao|mấy|bao nhiêu|không|chưa|chứ|hả|nhỉ)|thế nào)\s*[.!…]*$")
_REQUEST = re.compile(
    r"\b(nhắc lại giúp|nhắc giúp|hãy nhắc|nhắc lại xem|tóm tắt (?:ngắn )?(?:về|giúp)|cho mình biết|bạn có biết|bạn biết|nhớ lại xem|có nhớ)\b"
)
_CONDITIONAL_START = re.compile(r"^(nếu|giả sử|lỡ|khi nào|trong trường hợp)\b")
_CLAUSE_SPLIT = re.compile(r"\s*[,;:]\s*|\s+(?=(?:chứ|nhưng|dù|mặc dù|thay vì|trong khi)\b)")
_NEGATIVE_CUES = re.compile(
    r"\b(không còn|không phải|không sống|không ở|chẳng|chỉ là|đi họp|bay ra|công tác|du lịch|đùa|trước đó|"
    r"trước đây|lúc đầu|hồi trước|cũ|nhắc|đừng|từng)\b"
)
_LOCATION_CUES = re.compile(r"\b(ở|sống|chuyển|sang|tại|về|nơi ở)\b")
_ROLE_WORDS = r"(?:engineer|developer|manager|designer|scientist|analyst|architect|researcher|consultant|intern|tester|devops)"
_ROLE_PATTERN = re.compile(
    rf"\b((?:[A-Za-z][\w+.#-]*\s+){{0,2}}{_ROLE_WORDS})\b"
    r"|\b(?:làm|là|sang)\s+(giáo viên|bác sĩ|y tá|luật sư|kế toán|lập trình viên|sinh viên|nhà thiết kế|kỹ sư(?: [\wÀ-ỹ]+)?)\b",
    re.IGNORECASE,
)
_ROLE_PREFIX_STOP = {"làm", "là", "sang", "nghề", "vẫn", "đang", "một", "the", "a", "an", "của", "mình", "giờ"}
_PROFESSION_CUES = re.compile(r"\b(làm|nghề|là|chuyển sang|hiện)\b")
_STYLE_CUES = re.compile(r"\b(câu trả lời|trả lời|giải thích|trình bày|style)\b")
_STYLE_PREFERENCE = re.compile(r"\b(muốn|thích|hãy|ưu tiên|giữ|nên|cần)\b")
_STYLE_DESCRIPTORS = re.compile(
    r"\b(ngắn|gọn|dài|chi tiết|bullet|ví dụ|cấu trúc|rõ|đơn giản|trade-off|so sánh|số liệu|định lượng|"
    r"tiếng anh|tiếng việt|markdown|bảng|từng bước|lan man|súc tích|thân thiện|trang trọng)\b"
)
_STYLE_RESET = re.compile(r"\b(không còn muốn|đổi style|thay vì|từ giờ|thay đổi style)\b")
_INTEREST_PATTERN = re.compile(
    r"(?:^|\b(?:mình|tôi|em|vẫn|còn|cũng|rất)\s+)(?<!không )(?<!yêu )(?<!ưa )thích\s+(.+)"
    r"|\bquan tâm(?: nhiều| nhất)?\s+(?:đến|tới)\s+(.+)"
)
_DRINK_PATTERN = re.compile(
    r"\bđồ uống (?:yêu thích|ưa thích|ruột|quen)(?: của (?:mình|tôi|em))?(?: vẫn)? là\s+(.+)"
    r"|\b(?:mình|tôi|em)\s+(?:vẫn |hay |thường |thích |chỉ )?uống\s+(.+)"
)
_FOOD_PATTERN = re.compile(r"\bmón (?:ăn )?(?:yêu thích|ưa thích|ruột|khoái khẩu)(?: của (?:mình|tôi|em))?(?: vẫn)? là\s+(.+)")
_PET_PATTERN = re.compile(r"\bnuôi\s+(?:một |hai |1 |2 )?(?:bé |con |chú |em |cô )?(.+)")
_VALUE_STOP = re.compile(r"\s*(?:[,;.!?]|\s(?:như|nhưng|vì|để|mỗi|từ|khi|rồi|và thấy|nữa)\b)")


def is_question(sentence: str) -> bool:
    """Câu hỏi hoặc yêu cầu nhắc lại: không được ghi thành fact."""

    text = _fold(normalize_text(sentence))
    if not text:
        return False
    if text.endswith("?") or _QUESTION_END.search(text):
        return True
    return bool(_REQUEST.search(text) or re.match(r"(?:hãy |bạn )?nhắc lại\b(?! lần cuối)", text))


def _clauses(sentence: str) -> list[str]:
    return [part for part in _CLAUSE_SPLIT.split(sentence) if part and part.strip()]


def _clip_value(text: str, max_words: int = 6) -> str:
    value = _VALUE_STOP.split(text.strip(), maxsplit=1)[0].strip()
    value = re.sub(r"\s+(nhé|nha|nhá|ạ|đó|đấy|cả)$", "", value)
    words = value.split()
    return " ".join(words[:max_words]).strip(" .,:;!-")


def _confidence(sentence: str) -> float:
    return CONFIDENCE_LOW if _HEDGE_PATTERN.search(_fold(sentence)) else CONFIDENCE_HIGH


def _extract_name(sentence: str) -> str | None:
    tokens = re.findall(r"\w[\w'-]*|[^\w\s]", sentence)
    for index, token in enumerate(tokens):
        if _fold(token) != "tên":
            continue
        previous = _fold(tokens[index - 1]) if index > 0 else ""
        if previous and previous not in {"mình", "tôi", "em", ",", ":", ";", "(", "-"} and previous.isalpha():
            continue  # "corgi tên Bơ" là tên thú cưng, không phải tên người dùng
        cursor = index + 1
        while cursor < len(tokens) and _fold(tokens[cursor]) in {"mình", "tôi", "em", "của", "là", "thật", "đầy", "đủ"}:
            cursor += 1
        parts: list[str] = []
        while cursor < len(tokens) and len(parts) < 4 and tokens[cursor][:1].isupper() and tokens[cursor][:1].isalpha():
            parts.append(tokens[cursor])
            cursor += 1
        if parts:
            return " ".join(parts)
    return None


def _extract_location(sentence: str) -> str | None:
    folded = _fold(sentence)
    if _CONDITIONAL_START.search(folded):
        return None
    transfer = re.search(r"\btừ\s+(.+?)\s+sang\s+(.+)", sentence, flags=re.IGNORECASE)
    if transfer:
        target = find_known_locations(transfer.group(2))
        if target and find_known_locations(transfer.group(1)):
            return target[0][0]
    current: str | None = None
    for clause in _clauses(sentence):
        folded_clause = _fold(clause)
        found = find_known_locations(clause)
        if not found or _NEGATIVE_CUES.search(folded_clause):
            continue
        for name, start in found:
            if _LOCATION_CUES.search(folded_clause[:start]):
                current = name
    return current


def _extract_profession(sentence: str) -> str | None:
    folded = _fold(sentence)
    if _CONDITIONAL_START.search(folded):
        return None
    current: str | None = None
    for clause in _clauses(sentence):
        folded_clause = _fold(clause)
        if _NEGATIVE_CUES.search(folded_clause) or not _PROFESSION_CUES.search(folded_clause):
            continue
        for match in _ROLE_PATTERN.finditer(clause):
            role = (match.group(1) or match.group(2) or "").split()
            while len(role) > 1 and _fold(role[0]) in _ROLE_PREFIX_STOP:
                role = role[1:]
            if role:
                current = " ".join(role)
    return current


def _extract_style(sentence: str) -> tuple[str, str] | None:
    folded = _fold(sentence)
    cue = _STYLE_CUES.search(folded)
    if not cue or not _STYLE_PREFERENCE.search(folded):
        return None
    fragment = normalize_text(sentence[cue.start():]).rstrip(" .!")
    fragment = re.sub(r"\s+(nhé|nha|ạ)$", "", fragment)
    if not _STYLE_DESCRIPTORS.search(_fold(fragment)):
        return None
    mode = "reset" if _STYLE_RESET.search(folded) else "add"
    return fragment[:160], mode


def _extract_interests(sentence: str) -> list[str]:
    folded = _fold(sentence)
    match = _INTEREST_PATTERN.search(folded)
    if not match:
        return []
    start = match.start(1) if match.group(1) is not None else match.start(2)
    tail = sentence[start:]
    tail = re.split(r"\s+(?:vì|để|khi|hơn là|lúc)\s+|[.!;]", tail, maxsplit=1)[0]
    items = re.split(r"\s*,\s*(?:và\s+)?|\s+và\s+", tail)
    results = []
    for item in items:
        item = re.sub(r"^(?:nhiều|cả|các)\s+", "", item.strip(" .,"))
        folded_item = _fold(item)
        if not item or len(item.split()) > 4:
            continue
        if _STYLE_CUES.search(folded_item) or re.search(r"\b(này|đó|kia|ấy)\b", folded_item):
            continue
        results.append(item)
    return results


def extract_profile_candidates(message: str) -> list[dict[str, object]]:
    """Trích fact kèm độ tin cậy và chế độ ghi (`set` | `add` | `reset`).

    Mỗi phần tử: {"field", "value", "confidence", "mode"}. Câu hỏi/yêu cầu nhắc lại bị bỏ qua;
    các mệnh đề phủ định, câu đùa, nơi đi họp, giá trị cũ ("không còn...", "từ X sang Y") không
    được chọn làm giá trị hiện tại.
    """

    candidates: list[dict[str, object]] = []
    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        confidence = _confidence(sentence)

        def add(field_name: str, value: str | None, mode: str = "set") -> None:
            if value:
                candidates.append({"field": field_name, "value": value, "confidence": confidence, "mode": mode})

        add("name", _extract_name(sentence))
        add("location", _extract_location(sentence))
        add("profession", _extract_profession(sentence))
        style = _extract_style(sentence)
        if style:
            add("response_style", style[0], style[1])
        for interest in _extract_interests(sentence):
            add("interests", interest, "add")
        folded = _fold(sentence)
        drink = _DRINK_PATTERN.search(folded)
        if drink:
            start = drink.start(1) if drink.group(1) is not None else drink.start(2)
            add("favorite_drink", _clip_value(sentence[start:], 5))
        food = _FOOD_PATTERN.search(folded)
        if food:
            add("favorite_food", _clip_value(sentence[food.start(1):], 5))
        pet = _PET_PATTERN.search(folded)
        if pet:
            add("pet", _clip_value(sentence[pet.start(1):], 5))
    return candidates


def merge_fact(field_name: str, old: str | None, new: str, mode: str = "set") -> str:
    """Gộp giá trị mới vào giá trị cũ: field đơn bị ghi đè; field danh sách cộng dồn có giới hạn."""

    if field_name not in LIST_FIELDS:
        return new
    limit = LIST_FIELDS[field_name]
    items = [] if (mode == "reset" or not old) else [x for x in old.split(LIST_SEPARATOR) if x]
    items = [x for x in items if _fold(x) != _fold(new)]
    items.append(new)
    return LIST_SEPARATOR.join(items[-limit:])


def apply_candidates(facts: dict[str, str], candidates: list[dict[str, object]], threshold: float) -> dict[str, str]:
    merged = dict(facts)
    for item in candidates:
        if float(item["confidence"]) < threshold:
            continue
        field_name = str(item["field"])
        merged[field_name] = merge_fact(field_name, merged.get(field_name), str(item["value"]), str(item["mode"]))
    return merged


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển lời người dùng thành fact ổn định (field -> giá trị), chỉ lấy fact đủ tin cậy."""

    return apply_candidates({}, extract_profile_candidates(message), DEFAULT_CONFIDENCE_THRESHOLD)


# ---------------------------------------------------------------------------
# Trả lời từ fact (dùng chung cho hai agent offline, chỉ khác phạm vi nhớ)
# ---------------------------------------------------------------------------

_FIELD_QUERY_CUES = {
    "name": r"\btên\b|\blà ai\b",
    "location": r"ở đâu|nơi ở|\bsống\b|đang ở|còn ở|\bở huế\b",
    "profession": r"nghề|làm gì|công việc",
    "response_style": r"style|trả lời|kiểu trả lời",
    "interests": r"quan tâm|sở thích|là ai",
    "favorite_drink": r"đồ uống|\buống\b",
    "favorite_food": r"\bmón\b|\băn\b",
    "pet": r"\bnuôi\b|thú cưng",
}


def requested_fields(message: str) -> list[str]:
    folded = _fold(message)
    return [key for key, pattern in _FIELD_QUERY_CUES.items() if re.search(pattern, folded)]


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    """Sinh câu trả lời xác định: chỉ nêu giá trị hiện tại của field được hỏi."""

    is_ask = any(is_question(s) for s in split_sentences(message))
    fields = requested_fields(message) if is_ask else []
    if not is_ask:
        return "Đã ghi nhận."
    if not fields:
        return "Mình chưa đủ thông tin để trả lời câu này."
    known = [f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in fields if facts.get(key)]
    missing = [PROFILE_FIELDS[key].lower() for key in fields if not facts.get(key)]
    parts = []
    if known:
        parts.append("; ".join(known) + ".")
    if missing:
        parts.append("Chưa có thông tin về " + ", ".join(missing) + ".")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Lớp 3: compact memory
# ---------------------------------------------------------------------------

_SUMMARY_FACTS_PREFIX = "Fact: "
_SUMMARY_NOTE_PREFIX = "- "


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for line in (summary or "").splitlines():
        if line.startswith(_SUMMARY_FACTS_PREFIX):
            for chunk in line[len(_SUMMARY_FACTS_PREFIX):].split(" | "):
                if "=" in chunk:
                    label, value = chunk.split("=", 1)
                    facts[_LABEL_TO_FIELD.get(label.strip(), label.strip())] = value.strip()
        elif line.startswith(_SUMMARY_NOTE_PREFIX):
            notes.append(line[len(_SUMMARY_NOTE_PREFIX):])
    return facts, notes


def _snippet(content: str, max_words: int) -> str:
    sentences = split_sentences(content)
    first = sentences[0] if sentences else normalize_text(content)
    words = first.split()
    text = " ".join(words[:max_words])
    return text + ("…" if len(words) > max_words or len(sentences) > 1 else "")


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic phần lịch sử cũ.

    - Dòng `Fact:` giữ fact ổn định (trích bằng cùng extractor với `User.md`), kế thừa từ summary
      trước (message role `summary`) nên fact cũ không mất qua nhiều lần compact.
    - Tối đa `max_items` dòng ghi chú ngắn (câu đầu, ≤ 14 từ) cho các message gần nhất bị nén.
    """

    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "")
        if role == "summary":
            old_facts, old_notes = _parse_summary(content)
            facts.update(old_facts)
            notes.extend(old_notes)
            continue
        if role == "user":
            facts = apply_candidates(facts, extract_profile_candidates(content), DEFAULT_CONFIDENCE_THRESHOLD)
        snippet = _snippet(content, 14 if role == "user" else 8)
        if snippet:
            notes.append(f"{role}: {snippet}")
    lines = []
    if facts:
        ordered = [key for key in PROFILE_FIELDS if key in facts] + [k for k in facts if k not in PROFILE_FIELDS]
        lines.append(_SUMMARY_FACTS_PREFIX + " | ".join(f"{PROFILE_FIELDS.get(k, k)}={facts[k]}" for k in ordered))
    lines.extend(_SUMMARY_NOTE_PREFIX + note for note in notes[-max_items:])
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory theo thread: giữ `keep_messages` message gần nhất, nén phần cũ vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def context_tokens(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        messages = thread["messages"]
        return estimate_tokens(str(thread["summary"])) + sum(estimate_tokens(m["content"]) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, int(self.keep_messages))
        if self.context_tokens(thread_id) <= self.threshold_tokens or len(messages) <= keep:
            return
        cut = len(messages) - keep
        older, recent = messages[:cut], messages[cut:]
        source = ([{"role": "summary", "content": str(thread["summary"])}] if thread["summary"] else []) + older
        thread["summary"] = summarize_messages(source)
        thread["messages"] = recent
        thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
