# jlc-zdr-legal-redactor

**Zero-Trust, Zero-Data-Retention (ZDR) Legal Document Redaction & Audit Pipeline for Google Colab Ultra**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/almost-alden/jlc-zdr-legal-redactor/blob/main/notebooks/01_colab_ultra_zdr_redactor.ipynb)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

`jlc-zdr-legal-redactor` is a technical proof-of-work designed for enterprise CIOs, Chief Information Security Officers, and AmLaw legal innovation teams. It demonstrates how sensitive legal matter files (leases, NDAs, M&A term sheets, outside counsel guidelines, litigation holds) can be analyzed, reviewed, and physically redacted **100% locally** on dedicated GPU compute with **zero outbound LLM API telemetry**, deterministic + neural coverage, and an explicit human sign-off gate.

> [!IMPORTANT]
> **Production & Enterprise ZDR Deployment Boundary:** Consumer Google Colab / Colab Ultra is used here strictly as a reproducible proof-of-work sandbox operating exclusively on **synthetic legal documents** (`data/mock_corpus/`) and **public-domain SEC EDGAR filings** (`EX-10` / `EX-2`). **Privileged or production client matters never run on consumer Colab or public `gradio.live` tunnels.** For production workloads, this exact Python pipeline (`src/`) deploys inside our corporate cloud environment or directly within the client's own private VPC / on-premises GPU infrastructure (e.g., Google Cloud Colab Enterprise / Vertex AI Workbench with VPC Service Controls, AWS EC2/SageMaker in a private VPC, Azure Private GPU VMs, or air-gapped on-prem servers) under an executed enterprise DPA/BAA, corporate SSO/IAM, private storage, and zero public ingress.

---

## Executive Guarantees

1. **100% Local / ZDR Inference (`ZDR_STRICT_MODE=true`)**
   - Open-weight models (`Qwen/Qwen2.5-7B-Instruct` or `Qwen/Qwen2.5-14B-Instruct` in 4-bit NF4 quantization via `transformers` + `bitsandbytes`, or offline `vllm`) are pre-staged into local cache before any client document is loaded.
   - During document inference, [`ZDREgressGuard`](src/detectors/local_llm.py) enforces `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` and intercepts `socket.socket.connect`, `socket.create_connection`, and `socket.getaddrinfo`, raising `ZDREgressViolationError` on any non-loopback network attempt.
2. **Deterministic + Neural Two-Layer Detection**
   - **Layer 1 ([`DeterministicDetector`](src/detectors/deterministic.py))**: Curated regex rules + optional Microsoft Presidio/spaCy NER catch SSNs, EINs, ABA routing numbers, bank accounts, Luhn-verified payment cards, emails, phone numbers, matter IDs, dates, street addresses, and explicit privilege legends.
   - **Layer 2 ([`LocalLLMDetector`](src/detectors/local_llm.py))**: Local 4-bit LLM emitting strict Pydantic-validated JSON detects contextual legal sensitivities (`CLIENT_IDENTITY`, deal codenames like `Project Titan`, `DEAL_DOLLAR_AMOUNT`, `OCG_EXCEPTION`, and counsel mental impressions).
   - Overlaps merge cleanly into `HYBRID` detections while preserving enclosing contextual clauses.
3. **"Mother May I" Human-in-the-Loop Audit Gate & Immutable JSONL Ledger**
   - [`MotherMayIGate`](src/gate.py) auto-stages high-confidence deterministic PII (`>= 0.92`) and routes all contextual/legal/low-confidence spans to `PENDING_REVIEW` in a structured JSON review queue.
   - Attempting to finalize redactions while any `PENDING_REVIEW` item remains raises [`UnapprovedSpansError`](src/gate.py).
   - Approved spans are scrubbed from Markdown and **physically removed from PDF text layers** via PyMuPDF (`add_redact_annot` + `apply_redactions`).
   - Every finalized document appends a tamper-evident entry to `audit_log.jsonl` storing SHA-256 hashes of span text (never raw PII plaintext), document SHA-256, model fingerprint, prompt hash, reviewer decisions, latency, and commercial API cost comparison, chained via `prev_entry_hash -> entry_hash`.

---

## Architecture

```mermaid
flowchart LR
    A["PDF / DOCX / TXT<br/>(Ingest + Page/Line Offsets)"] --> B["Layer 1: Regex + Presidio/spaCy<br/>(Standard PII & Legends)"]
    A --> C["Layer 2: Local 4-bit LLM<br/>(Contextual Legal & OCG)"]
    subgraph AIRGAP["Air-Gap Boundary: ZDR_STRICT_MODE=true (ZDREgressGuard blocks outbound sockets)"]
        C
    end
    B --> D["Overlap Merger<br/>(HYBRID Promotion)"]
    C --> D
    D --> E["Mother-May-I Gate<br/>(ReviewQueue JSON)"]
    E -->|"Auto-Stage High-Conf PII"| F{"Any PENDING_REVIEW?"}
    E -->|"Human Attorney Sign-Off"| F
    F -->|"Yes -> UnapprovedSpansError"| E
    F -->|"No (All Approved/Rejected)"| G["Physical PDF Scrub +<br/>Redacted Markdown"]
    F --> H["Hash-Chained audit_log.jsonl<br/>(Zero Raw PII + Metrics)"]
```

---

## Repository Structure

```text
jlc-zdr-legal-redactor/
├── src/
│   ├── models.py                    # Pydantic v2 schemas (Ingestion, Spans, ReviewQueue, AuditLog)
│   ├── ingest.py                    # PyMuPDF (+ optional Docling fallback), python-docx, TXT/MD
│   ├── gate.py                      # Mother-May-I gate, PDF redaction scrubbing, audit hash-chain
│   ├── metrics.py                   # Latency, VRAM, Precision/Recall/F1, commercial API cost comparison
│   ├── pipeline.py                  # End-to-end orchestrator & atomic Drive CheckpointManager
│   └── detectors/
│       ├── deterministic.py         # Curated legal/PII regex + optional Microsoft Presidio
│       └── local_llm.py             # ZDREgressGuard, Qwen 4-bit/vLLM backends, CPU Mock backend
├── scripts/
│   ├── generate_mock_corpus.py      # Generates 10 synthetic legal docs + aligned ground_truth.json
│   ├── fetch_edgar_contracts.py     # Pre-stages public SEC EDGAR EX-10/EX-2 contracts for stress tests
│   └── run_benchmark.py             # CLI batch benchmark (labeled or unlabeled folders) + audit verification
├── data/
│   └── mock_corpus/                 # 10 completely synthetic PDF/DOCX/TXT legal documents + ground truth
├── notebooks/
│   └── 01_colab_ultra_zdr_redactor.ipynb  # Colab Ultra (L4/A100/T4), Drive checkpoints & Gradio demo
├── tests/                           # CPU-runnable pytest suite (22 unit & e2e tests)
├── requirements.txt                 # Local CPU dependencies
├── requirements-colab.txt           # Colab Ultra GPU + Presidio + Gradio dependencies
└── pyproject.toml
```

---

## Google Colab Ultra Setup (L4 / A100 / T4 & 24-Hour Checkpointing)

1. Open `notebooks/01_colab_ultra_zdr_redactor.ipynb` in **Google Colab Ultra** (`Runtime -> Change runtime type -> L4 GPU, A100 GPU, or T4 GPU`).
2. Run Cells 1–6 sequentially:
   - **Auto-selected models**: `A100` -> `Qwen/Qwen2.5-14B-Instruct` (4-bit NF4, bfloat16); `L4` -> `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, bfloat16); `T4` -> `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, float16); CPU -> `MockLocalLLMBackend`.
   - **24-hour resilience**: Cell 3 mounts Google Drive (`/content/drive/MyDrive/jlc_zdr_redactor_runs`) and flushes `checkpoint.json` atomically (`os.replace`) every `CHECKPOINT_EVERY_N` documents so interrupted background runs resume cleanly.
   - **Pre-staging & Air-Gap**: Cell 4 downloads model weights into local Hugging Face cache first, then enables `ZDR_STRICT_MODE=true` and verifies `ZDREgressViolationError` blocks outbound HTTP/DNS calls.
   - **Optional Real-Contract Stress Test (Cell 5B)**: Flip `FETCH_EDGAR_STRESS_TEST = True` to pull 5 public SEC EDGAR `EX-10` / `EX-2` corporate agreements (`data/sec_edgar_corpus/`) before running Cell 6.
3. Run Cell 7 to launch the **Interactive Gradio Workbench** for live 15-minute CIO / General Counsel demos.

---

## Local CPU Quickstart & Testing

Run the entire synthetic corpus, benchmark, and test suite locally on CPU with zero GPU or network access required:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run all unit & end-to-end tests (includes ZDR egress block & PDF scrubbing tests)
pytest -v

# 2. (Optional) Regenerate the 10-document synthetic legal corpus
python scripts/generate_mock_corpus.py

# 3. Run the CLI batch benchmark with atomic checkpointing & audit verification
python scripts/run_benchmark.py --mode mock --output-dir runs/local_check

# 4. (Optional) Pre-stage 5 public SEC EDGAR EX-10/EX-2 contracts & benchmark unlabeled PDFs
python scripts/fetch_edgar_contracts.py --limit 5 --max-pages 12
python scripts/run_benchmark.py --corpus-dir data/sec_edgar_corpus --mode mock --output-dir runs/edgar_check
```

---

## Benchmark Table Template

Baseline numbers below reflect the verified local CPU/mock execution across the 10-document, 20-page synthetic legal corpus (`149` planted ground-truth spans across PDF, DOCX, and TXT). Run Cell 6 of the Colab Ultra notebook to populate the `L4` and `A100` columns on your target open-weight model.

| Environment / Backend | Model | Precision | Recall | F1 | Throughput (pages/min) | Peak VRAM (MB) | Est. 10k-Page Cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Local CPU (Verified Mock)** | `mock-qwen2.5-7b-instruct-4bit-cpu` | `1.000` | `1.000` | `1.000` | `2,799.8` | `0.0` | `$0.00` (local CPU) |
| **Colab Ultra L4 (24 GB)** | `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` (`$0.25/hr`) |
| **Colab Ultra A100 (40/80 GB)** | `Qwen/Qwen2.5-14B-Instruct` (4-bit NF4 / vLLM) | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` (`$1.10/hr`) |
| *Baseline Reference: Commercial APIs* | *GPT-4o / Claude Sonnet 4 / Claude Opus 4* | *—* | *—* | *—* | *API-bound* | *N/A (Cloud)* | *`$19.59` / `$27.32` / `$136.62`* |

> Note: Commercial API cost estimates are computed strictly from observed prompt/completion token counts (`10k` pages extrapolated linearly from the 20-page corpus) using reference rates in [`CommercialPricingConfig`](src/metrics.py).

---

## ZDR Security & Auditability Guarantees

- **Zero External Telemetry**: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `DO_NOT_TRACK=1`, and socket-level blocking via [`ZDREgressGuard`](src/detectors/local_llm.py) prevent accidental cloud LLM calls or Hugging Face phone-home requests during inference.
- **Zero Raw PII in Audit Logs**: [`AuditSpanRecord`](src/models.py) records `text_sha256` and `text_length`, never plaintext SSNs, client names, or dollar amounts.
- **Tamper-Evident Chain**: Every JSONL record links `prev_entry_hash` to `entry_hash` (`SHA-256`), verifiable at any time via `verify_audit_log_chain("audit_log.jsonl")`.
- **Synthetic & Public Test Data Only in Sandbox**: All 10 corpus documents in `data/mock_corpus/` are 100% fictitious (`901-00-xxxx` synthetic SSNs, `555-01xx` phones, `.example` domains), and optional stress tests use public SEC EDGAR filings. Production matters run strictly inside our or the client's enterprise-governed corporate cloud VPC / on-prem GPU enclave (with `share=False`).
