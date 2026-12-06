"""Memory extraction pipeline.

Extracts actionable memories from conversation transcripts.
"""

from __future__ import annotations

from runtime_memory.extraction.cost import estimate_usd, usage_with_cost
from runtime_memory.extraction.extractor import (
    ConflictRelationship,
    ConflictResult,
    ExtractedMemory,
    ExtractionConfig,
    ExtractionResult,
    MemoryExtractor,
    detect_entities,
    detect_pii,
    extract_from_transcript,
    filter_pii,
)
from runtime_memory.extraction.providers import (
    AnthropicProvider,
    ExtractionProvider,
    OpenAICompatibleProvider,
    build_provider,
    extraction_unavailable_reason,
)

__all__ = [
    # Main class
    "MemoryExtractor",
    # Config
    "ExtractionConfig",
    # Results
    "ExtractionResult",
    "ExtractedMemory",
    "ConflictResult",
    "ConflictRelationship",
    # Providers
    "ExtractionProvider",
    "AnthropicProvider",
    "OpenAICompatibleProvider",
    "build_provider",
    "extraction_unavailable_reason",
    "estimate_usd",
    "usage_with_cost",
    # Convenience functions
    "extract_from_transcript",
    "detect_entities",
    "detect_pii",
    "filter_pii",
]
