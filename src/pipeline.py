"""End-to-end ZDR Redaction Pipeline and atomic Google Drive CheckpointManager."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.detectors.deterministic import DeterministicDetector
from src.detectors.local_llm import (
    LocalLLMDetector,
    is_zdr_strict_mode_enabled,
    verify_egress_blocked,
)
from src.gate import MotherMayIGate, merge_detections
from src.ingest import compute_file_sha256, ingest_document
from src.metrics import BenchmarkTracker, evaluate_spans_against_ground_truth, get_gpu_stats
from src.models import (
    DetectedSpan,
    IngestedDocument,
    RedactionResult,
    ReviewQueue,
    ReviewerDecision,
)


class CheckpointManager:
    """Atomic JSON checkpoint manager enabling 24-hour unattended Colab runs to resume cleanly."""

    def __init__(self, checkpoint_path: str | Path, checkpoint_every_n: int = 2) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_every_n = max(1, checkpoint_every_n)
        self._since_flush = 0
        self.state: dict[str, Any] = {
            "version": 1,
            "updated_at_utc": None,
            "completed": {},
        }
        self._load()

    def _load(self) -> None:
        if not self.checkpoint_path.exists():
            return
        try:
            loaded = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("completed"), dict):
                self.state = loaded
        except (json.JSONDecodeError, OSError):
            # Preserve corrupt-file resilience by starting fresh if partial file is unreadable
            pass

    def is_completed(self, doc_sha256: str) -> bool:
        """Return True if document digest has already been finalized in a prior run."""
        return doc_sha256 in self.state["completed"]

    def get_record(self, doc_sha256: str) -> dict[str, Any] | None:
        """Retrieve cached summary record for a completed document."""
        rec = self.state["completed"].get(doc_sha256)
        return dict(rec) if isinstance(rec, dict) else None

    def mark_completed(
        self,
        doc_sha256: str,
        record: dict[str, Any],
        force_flush: bool = False,
    ) -> None:
        """Record a completed document and atomically persist every N documents."""
        self.state["completed"][doc_sha256] = record
        self._since_flush += 1
        if force_flush or self._since_flush >= self.checkpoint_every_n:
            self.flush()

    def flush(self) -> None:
        """Atomically write checkpoint JSON via temp file + os.replace."""
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.state["updated_at_utc"] = (
            datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        )
        tmp_path = self.checkpoint_path.with_name(f"{self.checkpoint_path.name}.tmp")
        tmp_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.checkpoint_path)
        self._since_flush = 0


class ZDRRedactionPipeline:
    """Orchestrates Ingestion -> Layer 1 -> Layer 2 (Air-Gapped) -> Mother-May-I Gate -> Audit Log."""

    def __init__(
        self,
        deterministic_detector: DeterministicDetector | None = None,
        llm_detector: LocalLLMDetector | None = None,
        gate: MotherMayIGate | None = None,
        tracker: BenchmarkTracker | None = None,
        zdr_strict_mode: bool | None = None,
    ) -> None:
        self.zdr_strict_mode = is_zdr_strict_mode_enabled(zdr_strict_mode)
        self.deterministic_detector = deterministic_detector or DeterministicDetector()
        self.llm_detector = llm_detector or LocalLLMDetector(zdr_strict_mode=self.zdr_strict_mode)
        self.gate = gate or MotherMayIGate()
        self.tracker = tracker or BenchmarkTracker()

    def analyze_and_stage(
        self,
        file_path: str | Path,
        output_dir: str | Path | None = None,
    ) -> tuple[IngestedDocument, list[DetectedSpan], ReviewQueue, dict[str, Any]]:
        """Ingest a document, run two-layer detection under ZDR guard, and build ReviewQueue."""
        egress_verified = True
        if self.zdr_strict_mode:
            egress_verified = verify_egress_blocked()
            if not egress_verified:
                raise RuntimeError("ZDR egress guard self-test failed under ZDR_STRICT_MODE=true.")

        t0 = time.perf_counter()
        doc = ingest_document(file_path)
        ingest_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        det_spans = self.deterministic_detector.detect(doc)
        deterministic_sec = time.perf_counter() - t1

        llm_spans, llm_meta = self.llm_detector.detect(doc)
        llm_sec = float(llm_meta.get("latency_sec", 0.0))

        merged_spans = merge_detections(det_spans, llm_spans)

        queue_path: Path | None = None
        if output_dir is not None:
            out_dir = Path(output_dir)
            queue_path = out_dir / f"{doc.document_id}.review_queue.json"

        queue = self.gate.stage_for_review(
            doc=doc,
            spans=merged_spans,
            model_fingerprint=llm_meta.get("model_fingerprint", {}),
            prompt_sha256=str(llm_meta.get("prompt_sha256", self.llm_detector.prompt_sha256)),
            zdr_strict_mode=self.zdr_strict_mode,
            queue_output_path=queue_path,
        )

        stage_meta = {
            "ingest_sec": round(ingest_sec, 4),
            "deterministic_sec": round(deterministic_sec, 4),
            "llm_sec": round(llm_sec, 4),
            "input_tokens": int(llm_meta.get("input_tokens", 0)),
            "output_tokens": int(llm_meta.get("output_tokens", 0)),
            "det_count": len(det_spans),
            "llm_count": len(llm_spans),
            "merged_count": len(merged_spans),
            "egress_guard_verified": egress_verified,
            "presidio_active": self.deterministic_detector.presidio_available,
            "gpu_stats": get_gpu_stats(),
        }
        return doc, merged_spans, queue, stage_meta

    def finalize_document(
        self,
        doc: IngestedDocument,
        merged_spans: list[DetectedSpan],
        queue: ReviewQueue,
        stage_meta: dict[str, Any],
        output_dir: str | Path,
        audit_log_path: str | Path,
        ground_truth_spans: list[dict[str, Any]] | None = None,
    ) -> tuple[RedactionResult, dict[str, Any]]:
        """Finalize redactions after human decisions, score against ground truth, and log audit."""
        t_gate = time.perf_counter()
        result = self.gate.finalize(
            doc=doc,
            queue=queue,
            output_dir=output_dir,
            audit_log_path=audit_log_path,
            run_metrics={
                "ingest_sec": stage_meta["ingest_sec"],
                "deterministic_sec": stage_meta["deterministic_sec"],
                "llm_sec": stage_meta["llm_sec"],
                "input_tokens": stage_meta["input_tokens"],
                "output_tokens": stage_meta["output_tokens"],
                "gpu_stats": stage_meta["gpu_stats"],
            },
            egress_guard_verified=bool(stage_meta.get("egress_guard_verified", True)),
        )
        gate_sec = time.perf_counter() - t_gate

        evaluation: dict[str, Any] = {}
        if ground_truth_spans is not None:
            evaluation = evaluate_spans_against_ground_truth(merged_spans, ground_truth_spans)

        doc_record = self.tracker.record_document(
            document_id=doc.document_id,
            source_filename=Path(doc.source_path).name,
            page_count=doc.page_count,
            ingest_sec=float(stage_meta["ingest_sec"]),
            deterministic_sec=float(stage_meta["deterministic_sec"]),
            llm_sec=float(stage_meta["llm_sec"]),
            gate_sec=gate_sec,
            input_tokens=int(stage_meta["input_tokens"]),
            output_tokens=int(stage_meta["output_tokens"]),
            detected_count=len(merged_spans),
            redacted_count=result.redacted_count,
            gpu_stats=stage_meta.get("gpu_stats"),
            evaluation=evaluation,
        )
        return result, doc_record

    def apply_human_decisions_and_finalize(
        self,
        doc: IngestedDocument,
        merged_spans: list[DetectedSpan],
        queue: ReviewQueue,
        decisions: list[ReviewerDecision],
        stage_meta: dict[str, Any],
        output_dir: str | Path,
        audit_log_path: str | Path,
        ground_truth_spans: list[dict[str, Any]] | None = None,
    ) -> tuple[RedactionResult, dict[str, Any]]:
        """Apply explicit ReviewerDecisions then execute finalize_document."""
        self.gate.apply_decisions(queue, decisions)
        return self.finalize_document(
            doc=doc,
            merged_spans=merged_spans,
            queue=queue,
            stage_meta=stage_meta,
            output_dir=output_dir,
            audit_log_path=audit_log_path,
            ground_truth_spans=ground_truth_spans,
        )

    def run_batch(
        self,
        file_paths: list[str | Path],
        output_dir: str | Path,
        audit_log_path: str | Path,
        checkpoint_path: str | Path | None = None,
        checkpoint_every_n: int = 2,
        auto_approve_reviewer: str | None = "synthetic_benchmark_reviewer",
        ground_truth_by_filename: dict[str, list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Run a multi-document batch with atomic checkpointing and resume support."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt = (
            CheckpointManager(checkpoint_path, checkpoint_every_n=checkpoint_every_n)
            if checkpoint_path is not None
            else None
        )

        results: list[RedactionResult] = []
        skipped_from_checkpoint = 0

        for path_item in file_paths:
            path = Path(path_item)
            file_sha = compute_file_sha256(path)
            if ckpt is not None and ckpt.is_completed(file_sha):
                cached = ckpt.get_record(file_sha)
                if cached and "benchmark" in cached:
                    self.tracker.records.append(cached["benchmark"])
                skipped_from_checkpoint += 1
                continue

            doc, merged_spans, queue, stage_meta = self.analyze_and_stage(path, output_dir=out_dir)

            if auto_approve_reviewer:
                self.gate.approve_all_pending(
                    queue,
                    reviewer_id=auto_approve_reviewer,
                    comment="Approved in automated benchmark run.",
                )

            gt_spans = (
                ground_truth_by_filename.get(path.name)
                if ground_truth_by_filename is not None
                else None
            )
            result, doc_record = self.finalize_document(
                doc=doc,
                merged_spans=merged_spans,
                queue=queue,
                stage_meta=stage_meta,
                output_dir=out_dir,
                audit_log_path=audit_log_path,
                ground_truth_spans=gt_spans,
            )
            results.append(result)

            if ckpt is not None:
                ckpt.mark_completed(
                    doc.doc_sha256,
                    {
                        "document_id": doc.document_id,
                        "filename": path.name,
                        "audit_entry_hash": result.audit_entry_hash,
                        "benchmark": doc_record,
                    },
                )

        if ckpt is not None:
            ckpt.flush()

        return {
            "processed_now": len(results),
            "skipped_from_checkpoint": skipped_from_checkpoint,
            "results": results,
            "doc_records": list(self.tracker.records),
            "aggregate": self.tracker.aggregate(),
        }
