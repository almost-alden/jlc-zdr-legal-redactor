"""Unit tests for BenchmarkTracker, cost comparisons, GPU stats fallback, and PRF evaluation."""

from __future__ import annotations

from src.metrics import (
    BenchmarkTracker,
    evaluate_spans_against_ground_truth,
    format_benchmark_markdown,
    get_gpu_stats,
)
from src.models import DetectedSpan, DetectionSource, EntityCategory, RiskLevel


def test_get_gpu_stats_cpu_fallback_and_tracker_costs() -> None:
    stats = get_gpu_stats()
    assert "gpu_tier" in stats
    assert "vram_peak_mb" in stats

    tracker = BenchmarkTracker()
    rec = tracker.record_document(
        document_id="doc_1",
        source_filename="contract.pdf",
        page_count=10,
        ingest_sec=0.1,
        deterministic_sec=0.1,
        llm_sec=0.8,
        gate_sec=0.2,
        input_tokens=5000,
        output_tokens=1000,
        detected_count=12,
        redacted_count=11,
        gpu_stats={"gpu_tier": "L4", "gpu_name": "NVIDIA L4", "vram_peak_mb": 6420.0},
        evaluation={"tp": 10, "fp": 1, "fn": 1, "precision": 0.9091, "recall": 0.9091, "f1": 0.9091},
    )
    assert rec["total_sec"] == 1.2
    assert rec["pages_per_min"] == 500.0
    assert rec["local_compute_usd"] > 0.0
    assert rec["commercial_costs_usd"]["claude-opus-4"] > rec["commercial_costs_usd"]["gpt-4o"]

    agg = tracker.aggregate()
    assert agg["documents"] == 1
    assert agg["pages"] == 10
    assert agg["savings_vs_claude_opus_pct"] > 90.0
    md = format_benchmark_markdown([rec], agg)
    assert "contract.pdf" in md
    assert "10,000-Page Projected Cost" in md


def test_evaluate_spans_precision_recall_f1() -> None:
    predicted = [
        DetectedSpan(
            span_id="s1",
            category=EntityCategory.SSN,
            text="901-00-1111",
            start=10,
            end=21,
            page=1,
            line=1,
            confidence=0.98,
            source=DetectionSource.DETERMINISTIC,
            risk_level=RiskLevel.CRITICAL,
            detector_rule="regex_ssn",
            rationale="SSN",
        ),
        DetectedSpan(
            span_id="s2",
            category=EntityCategory.CLIENT_IDENTITY,
            text="False Corp",
            start=30,
            end=40,
            page=1,
            line=2,
            confidence=0.85,
            source=DetectionSource.LOCAL_LLM,
            risk_level=RiskLevel.HIGH,
            detector_rule="mock",
            rationale="FP",
        ),
    ]
    ground_truth = [
        {"text": "901-00-1111", "category": "SSN", "start": 10, "end": 21},
        {"text": "$5,000,000", "category": "DEAL_DOLLAR_AMOUNT", "start": 50, "end": 60},
    ]
    res = evaluate_spans_against_ground_truth(predicted, ground_truth)
    assert res["tp"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["precision"] == 0.5
    assert res["recall"] == 0.5
    assert res["f1"] == 0.5
    assert res["by_group"]["deterministic_pii"]["tp"] == 1
    assert res["by_group"]["contextual_legal"]["fn"] == 1
