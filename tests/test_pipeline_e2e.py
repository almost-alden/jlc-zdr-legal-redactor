"""End-to-end pipeline integration tests across the 10-document synthetic corpus and checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.detectors.deterministic import DeterministicDetector
from src.detectors.local_llm import LocalLLMDetector, MockLocalLLMBackend
from src.gate import verify_audit_log_chain
from src.pipeline import CheckpointManager, ZDRRedactionPipeline


def test_e2e_mock_corpus_accuracy_and_checkpoint_resume(
    mock_corpus_data: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    corpus_dir, gt_payload = mock_corpus_data
    docs = gt_payload["documents"]
    assert len(docs) == 10

    file_paths = [corpus_dir / d["filename"] for d in docs]
    gt_by_filename = {d["filename"]: d["ground_truth"] for d in docs}

    out_dir = tmp_path / "run_out"
    audit_log = out_dir / "audit_log.jsonl"
    ckpt_path = out_dir / "checkpoint.json"

    # Simulate partial run (first 4 docs), disconnect, then resume remaining 6 docs
    pipeline_part1 = ZDRRedactionPipeline(
        deterministic_detector=DeterministicDetector(use_presidio=False),
        llm_detector=LocalLLMDetector(backend=MockLocalLLMBackend(), zdr_strict_mode=True),
        zdr_strict_mode=True,
    )
    summary_part1 = pipeline_part1.run_batch(
        file_paths=file_paths[:4],
        output_dir=out_dir,
        audit_log_path=audit_log,
        checkpoint_path=ckpt_path,
        checkpoint_every_n=2,
        auto_approve_reviewer="ci_reviewer",
        ground_truth_by_filename=gt_by_filename,
    )
    assert summary_part1["processed_now"] == 4
    assert summary_part1["skipped_from_checkpoint"] == 0

    # Resume across all 10 documents — first 4 must be skipped via checkpoint!
    pipeline_resumed = ZDRRedactionPipeline(
        deterministic_detector=DeterministicDetector(use_presidio=False),
        llm_detector=LocalLLMDetector(backend=MockLocalLLMBackend(), zdr_strict_mode=True),
        zdr_strict_mode=True,
    )
    summary_full = pipeline_resumed.run_batch(
        file_paths=file_paths,
        output_dir=out_dir,
        audit_log_path=audit_log,
        checkpoint_path=ckpt_path,
        checkpoint_every_n=2,
        auto_approve_reviewer="ci_reviewer",
        ground_truth_by_filename=gt_by_filename,
    )
    assert summary_full["skipped_from_checkpoint"] == 4
    assert summary_full["processed_now"] == 6
    assert summary_full["aggregate"]["documents"] == 10
    assert summary_full["aggregate"]["evaluation"]["f1"] >= 0.90

    # Audit log must contain 10 chained entries with intact hash chain
    lines = [line for line in audit_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 10
    ok, errors = verify_audit_log_chain(audit_log)
    assert ok is True
    assert errors == []

    # Checkpoint state reflects all 10 completed documents
    ckpt_reloaded = CheckpointManager(ckpt_path)
    assert len(ckpt_reloaded.state["completed"]) == 10
