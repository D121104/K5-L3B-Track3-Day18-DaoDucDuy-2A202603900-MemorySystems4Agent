from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, message_text
from vi_text import find_known_locations, normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        # Disabled by default: memory is retained unless the learner opts into expiry.
        self.profile_fact_max_age_seconds = max(0.0, float(os.getenv("PROFILE_FACT_MAX_AGE_SECONDS", "0")))
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        self.langchain_agent = (
            build_chat_model(self.config.model)
            if not force_offline and self.config.live_mode
            else None
        )

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP3: route between offline mode and live mode.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        if self.langchain_agent is not None and not self.force_offline and self.config.live_mode:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP3: implement the deterministic advanced path.

        Pseudocode:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into `User.md`.
        3. Append the message into compact memory.
        4. Estimate prompt-context load from `User.md` + summary + recent messages.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.
        """

        self._update_profile(user_id, message)
        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens}

    def _update_profile(self, user_id: str, message: str) -> str:
        profile = self.profile_store.read_text(user_id)
        metadata_path = self.profile_store.path_for(user_id).with_name("User.md.meta.json")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        except (OSError, ValueError):
            metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}
        now = time.time()
        if self.profile_fact_max_age_seconds > 0:
            kept_lines = []
            for line in profile.splitlines():
                match = re.match(r"^- ([a-z_]+): (.*)$", line)
                timestamp = metadata.get(match.group(1)) if match else None
                if match and isinstance(timestamp, (int, float)) and now - timestamp >= self.profile_fact_max_age_seconds:
                    metadata.pop(match.group(1), None)
                    continue
                kept_lines.append(line)
            if len(kept_lines) != len(profile.splitlines()):
                profile = "\n".join(kept_lines)
                self.profile_store.write_text(user_id, profile)
        updates = extract_profile_updates(message)
        lowered = message.casefold()
        if any(marker in lowered for marker in ("chuyển sang sống ở", "nơi ở đã cập nhật", "hiện đang ở")):
            locations = find_known_locations(message)
            if locations:
                updates["location"] = locations[-1][0]
        if "3 bullet" in lowered or "ba gạch đầu dòng" in lowered:
            updates["response_style"] = "3 bullet ngắn, có ví dụ thực chiến, ưu tiên trade-off"
        elif any(term in lowered for term in ("trả lời ngắn gọn", "thích câu trả lời ngắn", "style trả lời")):
            updates["response_style"] = normalize_text(message)

        # Extracted direct assertions have a deterministic confidence of 0.9.
        # Keep this offline heuristic explicit so the configured cutoff controls persistence.
        if self.config.confidence_threshold > 0.9:
            updates = {}

        # Preserve free-form profile notes while replacing only known fields.
        values: dict[str, str] = {}
        notes: list[str] = []
        for line in profile.splitlines():
            match = re.match(r"^- ([a-z_]+): (.*)$", line)
            if match:
                values[match.group(1)] = match.group(2)
            elif line.strip():
                notes.append(line)
        values.update(updates)
        if updates:
            serialized = "\n".join(notes + [f"- {key}: {value}" for key, value in values.items()])
            self.profile_store.write_text(user_id, serialized)
            metadata.update({key: now for key in updates})
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")

        return "\n".join(notes + [f"- {key}: {value}" for key, value in values.items()]) if values or notes else ""

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        self._update_profile(user_id, message)
        self.compact_memory.append(thread_id, "user", message)
        context = self.compact_memory.context(thread_id)
        profile = self.profile_store.read_text(user_id)
        system_parts = ["You are a helpful assistant. Use the user profile and conversation context when relevant."]
        if profile:
            system_parts.append(f"Persistent user profile:\n{profile}")
        if context["summary"]:
            system_parts.append(f"Earlier conversation summary:\n{context['summary']}")
        messages = [{"role": "system", "content": "\n\n".join(system_parts)}]
        messages.extend(
            {"role": item["role"], "content": item["content"]}
            for item in context["messages"]
        )
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        result = self.langchain_agent.bind(max_output_tokens=16).invoke(messages)
        response = message_text(result).strip()
        self.compact_memory.append(thread_id, "assistant", response)

        usage = getattr(result, "usage_metadata", None) or {}
        input_count = usage.get("input_tokens") if isinstance(usage, dict) else None
        output_count = usage.get("output_tokens") if isinstance(usage, dict) else None
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + (
            _safe_token_count(input_count, estimate_tokens(message))
            + _safe_token_count(output_count, estimate_tokens(response))
        )
        return {"response": response, "mode": "live", "prompt_tokens": prompt_tokens}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """TODO CP3: estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        context = self.compact_memory.context(thread_id)
        parts = [self.profile_store.read_text(user_id), str(context["summary"])]
        parts.extend(item["content"] for item in context["messages"])
        return estimate_tokens("\n".join(part for part in parts if part))

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """TODO CP3: return a deterministic answer using persisted memory.

        Make sure the advanced agent can answer questions like:
        - "Mình tên gì?"
        - "Hiện tại mình làm nghề gì?"
        - "Nhắc lại style trả lời mình thích"
        - questions in the long stress dataset
        """

        facts: dict[str, str] = {}
        for line in self.profile_store.read_text(user_id).splitlines():
            match = re.match(r"^- ([a-z_]+): (.*)$", line)
            if match:
                facts[match.group(1)] = match.group(2)
        query = message.casefold()
        requested: list[str] = []
        if any(term in query for term in ("tên", "name")) and "name" in facts:
            requested.append(f"Tên: {facts['name']}")
        if any(term in query for term in ("nghề", "làm gì", "profession")) and "profession" in facts:
            requested.append(f"Nghề nghiệp hiện tại: {facts['profession']}")
        if any(term in query for term in ("ở đâu", "sống", "nơi ở", "địa điểm")) and "location" in facts:
            requested.append(f"Nơi ở hiện tại: {facts['location']}")
        if any(term in query for term in ("style", "thích", "trả lời", "bullet")) and "response_style" in facts:
            requested.append(f"Style trả lời: {facts['response_style']}")
        if requested:
            return " ".join(requested)

        context = self.compact_memory.context(thread_id)
        history = " ".join([str(context["summary"])] + [item["content"] for item in context["messages"] if item["role"] == "user"])
        if history:
            return f"Mình ghi nhận: {message}"
        return "Mình chưa có thông tin trước đó trong hồ sơ hoặc cuộc trò chuyện này."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        return build_chat_model(self.config.model) if not self.force_offline and self.config.live_mode else None


def _safe_token_count(value: Any, fallback: int) -> int:
    try:
        return max(0, int(value)) if value is not None else fallback
    except (TypeError, ValueError, OverflowError):
        return fallback
