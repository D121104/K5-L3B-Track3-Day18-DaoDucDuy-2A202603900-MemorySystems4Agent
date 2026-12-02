from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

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


def estimate_tokens(text: str) -> int:
    """TODO CP1: implement a simple token estimator.

    Example idea:
    - Strip whitespace
    - Return 0 for empty text
    - Approximate tokens from character count, e.g. len(text) / 4
    """

    stripped = text.strip()
    return (len(stripped) + 3) // 4 if stripped else 0


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id or user_id in {".", ".."}:
            raise ValueError("user_id must be a non-empty safe identifier")
        if user_id.strip() != user_id or any(c in user_id for c in ("/", "\\", "\x00")):
            raise ValueError("user_id must not contain path components")
        if re.match(r"^[A-Za-z]:", user_id):
            raise ValueError("drive-qualified user_id is not allowed")
        root = Path(self.root_dir).resolve()
        path = (root / user_id / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError("user_id resolves outside profile root")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0


def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    text = normalize_text(message)
    facts: dict[str, str] = {}
    # Negated/noisy assertions are not reliable updates to a stable profile.
    for sentence in split_sentences(text):
        lowered = sentence.casefold()
        if "?" in sentence or any(marker in lowered for marker in (
            "chỉ là nơi đi họp", "chỉ là câu đùa", "không sống ở", "không phải nơi ở",
        )):
            continue
        if re.search(r"\b(?:tên|mình tên)\b", lowered):
            match = re.search(r"(?:mình\s+)?tên\s+(?:là\s+)?([^,.!?]+)", sentence, re.IGNORECASE)
            if match:
                value = normalize_text(match.group(1))
                if value and not value.casefold().startswith(("gì", "bao nhiêu", "ai")):
                    facts["name"] = value
        locations = find_known_locations(sentence)
        if locations and re.search(r"\b(?:sống|ở|đang ở)\b", lowered):
            # Prefer the location nearest an explicit current-residence phrase.
            residence = re.search(r"(?:đang\s+)?sống\s+ở|(?:đang\s+)?ở\s+", sentence, re.IGNORECASE)
            if residence:
                after = [item for item in locations if item[1] >= residence.end()]
                if after:
                    facts["location"] = after[0][0]
        if re.search(r"\b(?:làm|nghề|engineer|developer|manager)\b", lowered):
            if not any(marker in lowered for marker in ("chỉ là câu đùa", "không còn làm")):
                match = re.search(r"(?:làm|nghề của mình là|nghề là)\s+(.+?)(?:[,.!?]|$)", sentence, re.IGNORECASE)
                if match:
                    value = normalize_text(match.group(1))
                    if "vẫn là" in lowered:
                        value = normalize_text(sentence[lowered.index("vẫn là") + len("vẫn là"):].rstrip(".!? "))
                    if value:
                        facts["profession"] = value
        if re.search(r"\b(?:thích|yêu thích|ưa thích)\b", lowered) and not re.search(r"\b(?:không|chẳng)\s+(?:thích|yêu thích|ưa thích)\b", lowered):
            match = re.search(r"(?:thích|yêu thích|ưa thích)\s+(.+?)(?:[,.!?]|$)", sentence, re.IGNORECASE)
            if match:
                value = normalize_text(match.group(1))
                facts["interests"] = value
                if any(word in lowered for word in ("cà phê", "trà", "nước")):
                    facts["favorite_drink"] = value
                if any(word in lowered for word in ("phở", "bún", "món ăn")):
                    facts["favorite_food"] = value
    return facts


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """TODO CP1: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """

    # Keep concise, deduplicated salient clauses, including prior summary facts.
    candidates = []
    for message in messages:
        content = normalize_text(message.get("content", ""))
        if content:
            candidates.extend(split_sentences(content))
    unique = list(dict.fromkeys(candidates))
    selected = unique[:max_items]
    return " ".join(selected)


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        item = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        item["messages"].append({"role": role, "content": content})
        messages = item["messages"]
        keep_user_messages = max(0, self.keep_messages)
        user_indexes = [index for index, message in enumerate(messages) if message["role"] == "user"]
        has_older_messages = (
            len(user_indexes) > keep_user_messages
            if user_indexes
            else len(messages) > keep_user_messages
        )
        if estimate_tokens(str(item["summary"])) + sum(estimate_tokens(m["content"]) for m in messages) > self.threshold_tokens and has_older_messages:
            split_at = (
                user_indexes[-keep_user_messages]
                if user_indexes and keep_user_messages
                else max(1, len(messages) - keep_user_messages)
            )
            older = messages[:split_at]
            prior = str(item["summary"])
            summary_messages = ([{"role": "summary", "content": prior}] if prior else []) + older
            item["summary"] = summarize_messages(summary_messages, max_items=12)
            item["messages"] = messages[split_at:]
            item["compactions"] = int(item["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        item = self.state.get(thread_id)
        if item is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {"messages": list(item["messages"]), "summary": str(item["summary"]), "compactions": int(item["compactions"])}

    def compaction_count(self, thread_id: str) -> int:
        # TODO CP1: return number of compactions for this thread.
        return int(self.state.get(thread_id, {}).get("compactions", 0))
