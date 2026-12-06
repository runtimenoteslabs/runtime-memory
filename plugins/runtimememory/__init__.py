"""Runtime Memory Hermes plugin: MemoryProvider with register_memory_provider.

Thin directory provider so Hermes can discover and load this plugin before
``runtime-memory`` is installed into the Hermes environment. ``hermes memory
setup runtimememory`` prepares the package. Tool schemas are available before
``initialize``; ``initialize`` then constructs the real ``RuntimeMemoryProvider``.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from agent.memory_provider import MemoryProvider, RecallStatus

logger = logging.getLogger(__name__)

PROVIDER_NAME = "runtimememory"


def _load_impl_class():
    """Return RuntimeMemoryProvider, or None if runtime_memory cannot be imported."""
    try:
        from runtime_memory.hermes.provider import RuntimeMemoryProvider
    except ImportError as exc:
        logger.debug("runtime_memory is not importable yet: %s", exc)
        return None
    return RuntimeMemoryProvider


class RuntimeMemoryPlugin(MemoryProvider):
    """Delegating MemoryProvider. The real engine loads on initialize()."""

    pre_compress_checkpoint_api_version = 1

    def __init__(self) -> None:
        self._impl: Any = None

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    def is_available(self) -> bool:
        if self._impl is not None:
            return self._impl.is_available()
        cls = _load_impl_class()
        if cls is None:
            return False
        try:
            return cls().is_available()
        except Exception:
            return False

    def unavailable_reason(self) -> str:
        if self._impl is not None:
            return self._impl.unavailable_reason()
        if _load_impl_class() is None:
            return (
                "runtime-memory is not importable in the Hermes environment. "
                "Run `hermes memory setup runtimememory`."
            )
        return "Cannot open the Runtime Memory store."

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        cls = _load_impl_class()
        if cls is None:
            raise RuntimeError(self.unavailable_reason())
        self._impl = cls()
        self._impl.initialize(session_id, **kwargs)

    def system_prompt_block(self) -> str:
        return self._impl.system_prompt_block() if self._impl else ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        return self._impl.prefetch(query, session_id=session_id) if self._impl else ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if self._impl is not None:
            self._impl.queue_prefetch(query, session_id=session_id)

    def recall_status(self) -> Optional[RecallStatus]:
        return self._impl.recall_status() if self._impl else None

    def sync_turn(self, user_content: str, assistant_content: str, **kwargs: Any) -> None:
        if self._impl is not None:
            self._impl.sync_turn(user_content, assistant_content, **kwargs)

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        # Hermes MemoryManager.add_provider() reads schemas before initialize().
        if self._impl is not None:
            return self._impl.get_tool_schemas()
        try:
            from runtime_memory.hermes.tools import TOOL_SCHEMAS
        except ImportError:
            return []
        return list(TOOL_SCHEMAS)

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        if self._impl is None:
            raise NotImplementedError(f"Provider {self.name} is not initialized")
        return self._impl.handle_tool_call(tool_name, args, **kwargs)

    def shutdown(self) -> None:
        if self._impl is not None:
            self._impl.shutdown()

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        if self._impl is not None:
            self._impl.on_session_end(messages)

    def on_session_switch(self, new_session_id: str, **kwargs: Any) -> None:
        if self._impl is not None:
            self._impl.on_session_switch(new_session_id, **kwargs)

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._impl is not None:
            self._impl.on_memory_write(action, target, content, metadata)

    def get_config_schema(self) -> list[dict[str, Any]]:
        cls = _load_impl_class()
        if cls is None:
            return []
        impl = self._impl or cls()
        return impl.get_config_schema()

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        return None

    def backup_paths(self) -> list[str]:
        cls = _load_impl_class()
        if cls is None:
            return []
        impl = self._impl or cls()
        return impl.backup_paths()


def register(ctx: Any) -> None:
    """Register the provider with Hermes' plugin loader."""
    ctx.register_memory_provider(RuntimeMemoryPlugin())


__all__ = ["RuntimeMemoryPlugin", "register"]
