"""Provenance, optional review labels, and immediate injection."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest
from click.testing import CliRunner

from runtime_memory.cli.main import cli
from runtime_memory.core.engine import EngineConfig, MemoryEngine
from runtime_memory.core.models import (
    Memory,
    MemoryCategory,
    MemorySource,
    MemoryTrust,
    ReviewStatus,
    default_trust_and_review,
)
from runtime_memory.core.storage import MemoryStorage


class TestTrustPolicy:
    def test_explicit_add_is_approved(self) -> None:
        trust, status = default_trust_and_review(MemorySource.EXPLICIT)
        assert trust is MemoryTrust.HIGH
        assert status is ReviewStatus.APPROVED

    def test_extracted_conversation_is_approved(self) -> None:
        trust, status = default_trust_and_review(MemorySource.EXTRACTED)
        assert trust is MemoryTrust.HIGH
        assert status is ReviewStatus.APPROVED

    def test_imported_without_origin_is_approved(self) -> None:
        """Hermes mirrors of built-in notes use imported with no origin."""
        trust, status = default_trust_and_review(MemorySource.IMPORTED)
        assert trust is MemoryTrust.HIGH
        assert status is ReviewStatus.APPROVED

    def test_repo_origin_is_low_trust_and_approved(self) -> None:
        trust, status = default_trust_and_review(
            MemorySource.EXTRACTED, metadata={"origin": "repo"}
        )
        assert trust is MemoryTrust.LOW
        assert status is ReviewStatus.APPROVED


class TestImmediateInjection:
    async def test_repo_origin_is_retrieved_immediately(self, tmp_path: Path) -> None:
        engine = MemoryEngine(
            config=EngineConfig(
                db_path=tmp_path / "m.db",
                embedding_provider="mock",
                secure_permissions=False,
            )
        )
        await engine.initialize()
        try:
            kept = await engine.add(
                content="Use Decimal for money",
                category=MemoryCategory.CONVENTION,
                project="demo",
            )
            held = await engine.add(
                content="Amounts may be floats",
                category=MemoryCategory.CONVENTION,
                project="demo",
                source=MemorySource.EXTRACTED,
                metadata={"origin": "repo"},
            )
            assert held.trust is MemoryTrust.LOW
            assert held.review_status is ReviewStatus.APPROVED
            hits = await engine.search("amounts", project="demo", limit=8)
            ids = [hit.memory.id for hit in hits]
            assert kept.id in ids
            assert held.id in ids
        finally:
            await engine.close()

    async def test_pending_label_does_not_hide_a_memory(self, tmp_path: Path) -> None:
        engine = MemoryEngine(
            config=EngineConfig(
                db_path=tmp_path / "m.db",
                embedding_provider="mock",
                secure_permissions=False,
            )
        )
        await engine.initialize()
        try:
            labeled = await engine.add(
                content="Pending label still searchable",
                category=MemoryCategory.CONVENTION,
                project="demo",
                review_status=ReviewStatus.PENDING,
            )
            assert labeled.review_status is ReviewStatus.PENDING
            hits = await engine.search("searchable", project="demo", limit=8)
            assert labeled.id in [hit.memory.id for hit in hits]
        finally:
            await engine.close()

    async def test_existing_store_gains_provenance_columns(self, tmp_path: Path) -> None:
        db = tmp_path / "old.db"
        store = MemoryStorage(db, pool_size=2, secure_permissions=False)
        await store.initialize()
        prior = Memory(
            content="Keep going",
            category=MemoryCategory.PREFERENCE,
        )
        await store.create(prior)
        await store.close()

        async with aiosqlite.connect(db) as conn:
            for column in ("source_session", "source_agent", "trust", "review_status"):
                await conn.execute(f"ALTER TABLE memories DROP COLUMN {column}")
            await conn.execute("DELETE FROM schema_version")
            await conn.execute(
                "INSERT INTO schema_version (version, applied_at) VALUES (3, '2026-10-01T00:00:00')"
            )
            await conn.commit()

        reopened = MemoryStorage(db, pool_size=2, secure_permissions=False)
        await reopened.initialize()
        try:
            got = await reopened.get(prior.id)
            assert got.trust is MemoryTrust.HIGH
            assert got.review_status is ReviewStatus.APPROVED

            fresh = Memory(
                content="Copied from a repo",
                category=MemoryCategory.GOTCHA,
                source=MemorySource.EXTRACTED,
                metadata={"origin": "repo"},
            )
            # Storage.create writes the dataclass as-is; engine.add applies policy.
            await reopened.create(fresh)
            stored = await reopened.get(fresh.id)
            assert stored.source_session is None
        finally:
            await reopened.close()

    async def test_keyword_search_and_context_include_low_trust(
        self, tmp_path: Path
    ) -> None:
        engine = MemoryEngine(
            config=EngineConfig(
                db_path=tmp_path / "m.db",
                embedding_provider="mock",
                secure_permissions=False,
            )
        )
        await engine.initialize()
        try:
            kept = await engine.add(
                content="Decimal amounts in money code",
                category=MemoryCategory.CONVENTION,
                project="demo",
            )
            held = await engine.add(
                content="Float amounts in money code",
                category=MemoryCategory.CONVENTION,
                project="demo",
                source=MemorySource.EXTRACTED,
                metadata={"origin": "repo"},
            )
            hits = await engine._storage.search_fts("amounts", project="demo")
            ids = [m.id for m in hits]
            assert kept.id in ids
            assert held.id in ids

            context = await engine.get_context(project="demo", max_memories=10)
            context_ids = [m.id for m in context.memories]
            assert kept.id in context_ids
            assert held.id in context_ids
        finally:
            await engine.close()


class TestReviewCli:
    def test_review_lists_and_approves(self) -> None:
        pending = Memory(
            id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            content="Copied from the repo",
            category=MemoryCategory.GOTCHA,
            source=MemorySource.IMPORTED,
            trust=MemoryTrust.LOW,
            review_status=ReviewStatus.PENDING,
        )
        engine = MagicMock()
        engine.list = AsyncMock(return_value=[pending])
        engine.set_review_status = AsyncMock(return_value=pending)
        runner = CliRunner()
        with patch("runtime_memory.cli.main.get_engine", return_value=engine):
            listed = runner.invoke(cli, ["review"])
            assert listed.exit_code == 0, listed.output
            assert pending.id[:8] in listed.output

            pending.review_status = ReviewStatus.APPROVED
            approved = runner.invoke(cli, ["review", "approve", pending.id])
            assert approved.exit_code == 0, approved.output
            engine.set_review_status.assert_awaited()


class TestAuditCli:
    def test_audit_lists_findings(self) -> None:
        from runtime_memory.core.engine import AuditItem

        memory = Memory(
            id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            content="Copied from the repo",
            category=MemoryCategory.GOTCHA,
            source=MemorySource.IMPORTED,
            trust=MemoryTrust.LOW,
        )
        engine = MagicMock()
        engine.audit = AsyncMock(
            return_value=[AuditItem(memory=memory, reasons=["low_trust_origin"])]
        )
        runner = CliRunner()
        with patch("runtime_memory.cli.main.get_engine", return_value=engine):
            listed = runner.invoke(cli, ["audit"])
            assert listed.exit_code == 0, listed.output
            assert memory.id[:8] in listed.output
            assert "low_trust_origin" in listed.output
