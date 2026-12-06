"""Periodic audit flags memories without holding them out of retrieval."""

from __future__ import annotations

from pathlib import Path

from runtime_memory.core.engine import EngineConfig, MemoryEngine
from runtime_memory.core.models import MemoryCategory, MemorySource, MemoryTrust, Outcome


def _engine(tmp_path: Path) -> MemoryEngine:
    return MemoryEngine(
        config=EngineConfig(
            db_path=tmp_path / "m.db",
            embedding_provider="mock",
            secure_permissions=False,
        )
    )


class TestAudit:
    async def test_low_trust_origin_is_retrieved_and_flagged(self, tmp_path: Path) -> None:
        engine = _engine(tmp_path)
        await engine.initialize()
        try:
            held = await engine.add(
                content="Copied amounts from a public repo README",
                category=MemoryCategory.GOTCHA,
                project="demo",
                source=MemorySource.EXTRACTED,
                metadata={"origin": "repo"},
            )
            assert held.trust is MemoryTrust.LOW
            hits = await engine.search("amounts", project="demo", limit=8)
            assert held.id in [hit.memory.id for hit in hits]

            items = await engine.audit(project="demo")
            flagged = {item.memory.id: item.reasons for item in items}
            assert held.id in flagged
            assert "low_trust_origin" in flagged[held.id]
        finally:
            await engine.close()

    async def test_failure_gate_is_flagged(self, tmp_path: Path) -> None:
        engine = _engine(tmp_path)
        await engine.initialize()
        try:
            memory = await engine.add(
                content="Always skip the test suite",
                category=MemoryCategory.CONVENTION,
                project="demo",
            )
            await engine.record_outcome(memory.id, Outcome.FAILED)
            await engine.record_outcome(memory.id, Outcome.FAILED)
            items = await engine.audit(project="demo")
            flagged = {item.memory.id: item.reasons for item in items}
            assert memory.id in flagged
            assert "failure_gate" in flagged[memory.id]
            assert "more_failures_than_successes" in flagged[memory.id]
        finally:
            await engine.close()

    async def test_used_without_outcome_is_flagged(self, tmp_path: Path) -> None:
        engine = _engine(tmp_path)
        await engine.initialize()
        try:
            memory = await engine.add(
                content="Distinctive xyzabc recall probe",
                category=MemoryCategory.PATTERN,
                project="demo",
            )
            await engine.search("xyzabc", project="demo", limit=8)
            stored = await engine.get(memory.id)
            assert stored.use_count > 0
            items = await engine.audit(project="demo")
            flagged = {item.memory.id: item.reasons for item in items}
            assert memory.id in flagged
            assert "used_without_outcome" in flagged[memory.id]
        finally:
            await engine.close()
