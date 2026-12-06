"""Run the full ZDR Legal Redaction & Audit benchmark across the synthetic corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.detectors.deterministic import DeterministicDetector
from src.detectors.local_llm import (
    LocalLLMDetector,
    MockLocalLLMBackend,
    Transformers4BitBackend,
    VLLMBackend,
)
from src.gate import verify_audit_log_chain
from src.metrics import format_benchmark_markdown
from src.pipeline import ZDRRedactionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ZDR Redactor benchmark across synthetic corpus.")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=ROOT_DIR / "data" / "mock_corpus",
        help="Directory containing mock documents and ground_truth.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "runs" / "benchmark_latest",
        help="Directory to write redacted files, review queues, checkpoints, and audit_log.jsonl",
    )
    parser.add_argument(
        "--mode",
        choices=["mock", "transformers", "vllm"],
        default="mock",
        help="Local LLM backend mode.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Hugging Face model ID when using transformers or vllm mode.",
    )
    parser.add_argument(
        "--checkpoint-every-n",
        type=int,
        default=2,
        help="Flush checkpoint JSON atomically every N documents.",
    )
    args = parser.parse_args()

    gt_path = args.corpus_dir / "ground_truth.json"
    gt_by_filename: dict[str, list[dict[str, Any]]] | None = None
    if gt_path.exists():
        gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_by_filename = {
            entry["filename"]: entry["ground_truth"] for entry in gt_payload["documents"]
        }
        doc_paths = [args.corpus_dir / entry["filename"] for entry in gt_payload["documents"]]
    else:
        supported_ext = {".pdf", ".docx", ".txt", ".md"}
        doc_paths = sorted(
            p
            for p in args.corpus_dir.iterdir()
            if p.is_file() and p.suffix.lower() in supported_ext
        )
        if not doc_paths:
            raise FileNotFoundError(
                f"No ground_truth.json and no supported documents (.pdf/.docx/.txt/.md) found in {args.corpus_dir}."
            )

    if args.mode == "mock":
        backend = MockLocalLLMBackend()
    elif args.mode == "transformers":
        backend = Transformers4BitBackend(model_id=args.model_id, local_files_only=True)
    else:
        backend = VLLMBackend(model_id=args.model_id)

    pipeline = ZDRRedactionPipeline(
        deterministic_detector=DeterministicDetector(use_presidio=True),
        llm_detector=LocalLLMDetector(backend=backend, zdr_strict_mode=True),
        zdr_strict_mode=True,
    )

    audit_log_path = args.output_dir / "audit_log.jsonl"
    checkpoint_path = args.output_dir / "checkpoint.json"

    summary = pipeline.run_batch(
        file_paths=doc_paths,
        output_dir=args.output_dir,
        audit_log_path=audit_log_path,
        checkpoint_path=checkpoint_path,
        checkpoint_every_n=args.checkpoint_every_n,
        auto_approve_reviewer="benchmark_cli_reviewer",
        ground_truth_by_filename=gt_by_filename,
    )

    print(format_benchmark_markdown(summary["doc_records"], summary["aggregate"]))
    chain_ok, chain_errors = verify_audit_log_chain(audit_log_path)
    print(f"\nAudit Log Chain Verified: {chain_ok} (errors={len(chain_errors)})")
    if not chain_ok:
        for err in chain_errors:
            print("  ERROR:", err)
        sys.exit(1)


if __name__ == "__main__":
    main()
