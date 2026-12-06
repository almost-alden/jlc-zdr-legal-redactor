"""Layer 2 local open-weight GPU detector with strict JSON output and air-gap egress guard."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from src.ingest import locate_span
from src.models import DetectedSpan, DetectionSource, EntityCategory, IngestedDocument, RiskLevel

SYSTEM_PROMPT = (
    "You are a Zero-Data-Retention (ZDR) legal redaction assistant operating inside an "
    "air-gapped GPU runtime. Analyze the provided legal document excerpt and extract ONLY "
    "contextually sensitive spans that require redaction or legal review:\n"
    "- CLIENT_IDENTITY: Named client, counterparty, target, landlord/tenant entity names, or "
    "deal codenames (e.g., 'Project Titan', 'Meridian Holdings LLC').\n"
    "- DEAL_DOLLAR_AMOUNT: Purchase prices, settlement authority, valuations, annual rent, "
    "retainer caps, or deal consideration. MUST contain a currency symbol or numeric value "
    "(e.g., '$12,500,000'). NEVER assign DEAL_DOLLAR_AMOUNT to project codenames or entity names.\n"
    "- PRIVILEGE_MARKER: Attorney-client privilege notices, work-product legends, FRE 408 "
    "settlement markers, or counsel mental-impression statements.\n"
    "- OCG_EXCEPTION: Outside counsel guideline exceptions, rate-freeze waivers, staffing caps, "
    "or non-standard billing carve-outs.\n"
    "- CONTEXTUAL_SECRET: Confidential deal terms, non-public financial projections, or "
    "proprietary IP/trade-secret descriptors.\n"
    "- PERSON / ORGANIZATION: Named individuals or organizations appearing in sensitive context.\n\n"
    "Verify that each span's category strictly matches exact_text. "
    "Return STRICT JSON ONLY with no surrounding prose, following this example:\n"
    '{"spans": ['
    '{"exact_text": "Project Solstice", "category": "CLIENT_IDENTITY", '
    '"confidence": 0.90, "risk_level": "CRITICAL", "rationale": "Confidential M&A deal codename."}, '
    '{"exact_text": "$12,500,000", "category": "DEAL_DOLLAR_AMOUNT", '
    '"confidence": 0.92, "risk_level": "HIGH", "rationale": "Material transaction breakup fee."}'
    "]}"
)

USER_PROMPT_TEMPLATE = (
    "Document ID: {document_id}\n"
    "Chunk Offset: {chunk_offset}\n"
    "Analyze the following legal excerpt and return strict JSON matching the schema:\n\n"
    "<<<EXCERPT>>>\n{excerpt}\n<<<END_EXCERPT>>>"
)


class ZDREgressViolationError(RuntimeError):
    """Raised when code attempts an outbound network connection under ZDR_STRICT_MODE=true."""


def is_zdr_strict_mode_enabled(explicit: bool | None = None) -> bool:
    """Resolve ZDR strict mode from explicit override or ZDR_STRICT_MODE env var (default true)."""
    if explicit is not None:
        return explicit
    return os.getenv("ZDR_STRICT_MODE", "true").strip().lower() in {"1", "true", "yes", "on"}


def _is_allowed_host(host: Any) -> bool:
    """Return True only for loopback hosts and local/empty addresses."""
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("utf-8", errors="ignore")
    host_str = str(host).strip().lower()
    if host_str in {"", "localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        return True
    # Strip IPv6 zone index if present
    host_clean = host_str.split("%")[0]
    try:
        ip_obj = ipaddress.ip_address(host_clean)
        return ip_obj.is_loopback
    except ValueError:
        return False


class ZDREgressGuard:
    """Process-level network egress guard blocking all non-loopback sockets when strict=True."""

    _lock = threading.RLock()
    _active_count = 0
    _orig_connect: Any = None
    _orig_connect_ex: Any = None
    _orig_create_connection: Any = None
    _orig_getaddrinfo: Any = None
    _saved_env: dict[str, str | None] = {}

    _OFFLINE_ENV = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "DO_NOT_TRACK": "1",
        "ANONYMIZED_TELEMETRY": "False",
    }

    def __init__(self, strict: bool | None = None) -> None:
        self.strict = is_zdr_strict_mode_enabled(strict)
        self._entered = False

    def __enter__(self) -> "ZDREgressGuard":
        if self.strict:
            self._activate()
            self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._entered:
            self._deactivate()
            self._entered = False

    @classmethod
    def _activate(cls) -> None:
        with cls._lock:
            if cls._active_count == 0:
                cls._saved_env = {k: os.environ.get(k) for k in cls._OFFLINE_ENV}
                for k, v in cls._OFFLINE_ENV.items():
                    os.environ[k] = v

                cls._orig_connect = socket.socket.connect
                cls._orig_connect_ex = socket.socket.connect_ex
                cls._orig_create_connection = socket.create_connection
                cls._orig_getaddrinfo = socket.getaddrinfo

                orig_connect = cls._orig_connect
                orig_connect_ex = cls._orig_connect_ex
                orig_create_connection = cls._orig_create_connection
                orig_getaddrinfo = cls._orig_getaddrinfo

                def _check_addr(sock: socket.socket, address: Any) -> None:
                    if getattr(sock, "family", None) == getattr(socket, "AF_UNIX", None):
                        return
                    if isinstance(address, tuple) and len(address) >= 1:
                        host = address[0]
                        if not _is_allowed_host(host):
                            raise ZDREgressViolationError(
                                f"Blocked outbound socket connection to '{host}' under ZDR_STRICT_MODE=true."
                            )

                def guarded_connect(self_sock: socket.socket, address: Any) -> Any:
                    _check_addr(self_sock, address)
                    return orig_connect(self_sock, address)

                def guarded_connect_ex(self_sock: socket.socket, address: Any) -> Any:
                    _check_addr(self_sock, address)
                    return orig_connect_ex(self_sock, address)

                def guarded_create_connection(
                    address: tuple[Any, int],
                    timeout: float | None = socket._GLOBAL_DEFAULT_TIMEOUT,  # type: ignore[attr-defined]
                    source_address: tuple[Any, int] | None = None,
                    **kwargs: Any,
                ) -> socket.socket:
                    host = address[0] if isinstance(address, tuple) and address else None
                    if not _is_allowed_host(host):
                        raise ZDREgressViolationError(
                            f"Blocked outbound create_connection to '{host}' under ZDR_STRICT_MODE=true."
                        )
                    return orig_create_connection(address, timeout, source_address, **kwargs)

                def guarded_getaddrinfo(
                    host: Any,
                    port: Any,
                    family: int = 0,
                    type: int = 0,
                    proto: int = 0,
                    flags: int = 0,
                ) -> Any:
                    if not _is_allowed_host(host):
                        raise ZDREgressViolationError(
                            f"Blocked outbound DNS/network lookup for '{host}' under ZDR_STRICT_MODE=true."
                        )
                    return orig_getaddrinfo(host, port, family, type, proto, flags)

                socket.socket.connect = guarded_connect  # type: ignore[method-assign]
                socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
                socket.create_connection = guarded_create_connection  # type: ignore[assignment]
                socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]

            cls._active_count += 1

    @classmethod
    def _deactivate(cls) -> None:
        with cls._lock:
            if cls._active_count <= 0:
                return
            cls._active_count -= 1
            if cls._active_count == 0:
                socket.socket.connect = cls._orig_connect  # type: ignore[method-assign]
                socket.socket.connect_ex = cls._orig_connect_ex  # type: ignore[method-assign]
                socket.create_connection = cls._orig_create_connection  # type: ignore[assignment]
                socket.getaddrinfo = cls._orig_getaddrinfo  # type: ignore[assignment]

                for k, old_val in cls._saved_env.items():
                    if old_val is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = old_val
                cls._saved_env = {}


def verify_egress_blocked() -> bool:
    """Self-test confirming outbound network connections raise ZDREgressViolationError inside guard."""
    with ZDREgressGuard(strict=True):
        try:
            socket.create_connection(("1.1.1.1", 443), timeout=0.5)
        except ZDREgressViolationError:
            return True
    return False


def compute_prompt_sha256() -> str:
    """Return deterministic SHA-256 hash of the active LLM system and user prompt templates."""
    combined = f"{SYSTEM_PROMPT}\n---\n{USER_PROMPT_TEMPLATE}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


class LLMDetectedSpanItem(BaseModel):
    """Single item expected inside the local LLM structured JSON output."""

    exact_text: str = Field(..., min_length=1)
    category: EntityCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel = RiskLevel.HIGH
    rationale: str = ""


class LLMResponseSchema(BaseModel):
    """Top-level JSON schema returned by local LLM generation."""

    spans: list[LLMDetectedSpanItem] = Field(default_factory=list)


_CURRENCY_AMOUNT_RE = re.compile(
    r"(?:\d|[$€£¥]|\b(?:USD|EUR|GBP|CAD|million|billion|thousand)\b)",
    re.IGNORECASE,
)
_CODENAME_OR_ENTITY_RE = re.compile(
    r"(?:\bProject\s+[A-Z][A-Za-z0-9-]*\b|"
    r"\b(?:LLC|L\.L\.C\.|Inc\.|Corp\.|Corporation|Ltd\.|LLP|L\.P\.|Partners|Holdings|Capital|Bank|Health|BioSciences|Properties)\b)",
)


def _sanitize_llm_span(item: LLMDetectedSpanItem) -> LLMDetectedSpanItem:
    """Correct obvious category/value mismatches emitted by smaller quantized local LLMs."""
    text = item.exact_text.strip()
    rationale = item.rationale.strip()

    if item.category == EntityCategory.DEAL_DOLLAR_AMOUNT and not _CURRENCY_AMOUNT_RE.search(text):
        if _CODENAME_OR_ENTITY_RE.search(text):
            note = "[Auto-reclassified from DEAL_DOLLAR_AMOUNT: non-numeric entity]"
            new_rationale = f"{rationale} {note}".strip() if note not in rationale else rationale
            return item.model_copy(
                update={
                    "category": EntityCategory.CLIENT_IDENTITY,
                    "confidence": round(min(item.confidence, 0.80), 4),
                    "rationale": new_rationale,
                }
            )
        note = "[Auto-reclassified from DEAL_DOLLAR_AMOUNT: non-numeric span]"
        new_rationale = f"{rationale} {note}".strip() if note not in rationale else rationale
        return item.model_copy(
            update={
                "category": EntityCategory.CONTEXTUAL_SECRET,
                "confidence": round(min(item.confidence, 0.75), 4),
                "rationale": new_rationale,
            }
        )

    if item.category == EntityCategory.SSN and sum(ch.isdigit() for ch in text) != 9:
        note = "[Auto-reclassified from SSN: non-9-digit span]"
        new_rationale = f"{rationale} {note}".strip() if note not in rationale else rationale
        return item.model_copy(
            update={
                "category": EntityCategory.CONTEXTUAL_SECRET,
                "confidence": round(min(item.confidence, 0.70), 4),
                "rationale": new_rationale,
            }
        )

    if item.category == EntityCategory.EMAIL and "@" not in text:
        note = "[Auto-reclassified from EMAIL: missing '@']"
        new_rationale = f"{rationale} {note}".strip() if note not in rationale else rationale
        return item.model_copy(
            update={
                "category": EntityCategory.CONTEXTUAL_SECRET,
                "confidence": round(min(item.confidence, 0.70), 4),
                "rationale": new_rationale,
            }
        )

    return item


def parse_llm_json_output(raw_text: str) -> tuple[list[LLMDetectedSpanItem], list[str]]:
    """Parse strict JSON output from a local LLM, tolerating markdown fences and invalid items."""
    warnings: list[str] = []
    cleaned = raw_text.strip()
    if not cleaned:
        return [], ["Empty response from local LLM."]

    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return [], [f"Invalid JSON from local LLM: {exc}"]

    if not isinstance(payload, dict) or not isinstance(payload.get("spans"), list):
        return [], ["JSON payload missing 'spans' array."]

    valid_items: list[LLMDetectedSpanItem] = []
    for idx, entry in enumerate(payload["spans"]):
        try:
            validated = LLMDetectedSpanItem.model_validate(entry)
            valid_items.append(_sanitize_llm_span(validated))
        except ValidationError as exc:
            warnings.append(f"Skipped invalid LLM span[{idx}]: {exc.errors()[0].get('msg')}")
    return valid_items, warnings


def chunk_document(text: str, chunk_size: int = 3000, overlap: int = 300) -> list[tuple[int, str]]:
    """Split text into overlapping character chunks returning (global_offset, chunk_text)."""
    if not text:
        return []
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap.")
    if len(text) <= chunk_size:
        return [(0, text)]

    chunks: list[tuple[int, str]] = []
    start = 0
    step = chunk_size - overlap
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append((start, text[start:end]))
        if end == len(text):
            break
        start += step
    return chunks


def _find_exact_or_ws_spans(chunk_text: str, exact_text: str) -> list[tuple[int, int]]:
    """Find occurrences of exact_text inside chunk_text, with whitespace-normalized fallback."""
    matches: list[tuple[int, int]] = []
    start_idx = 0
    while True:
        pos = chunk_text.find(exact_text, start_idx)
        if pos == -1:
            break
        matches.append((pos, pos + len(exact_text)))
        start_idx = pos + max(1, len(exact_text))
    if matches:
        return matches

    # Fallback: collapse internal whitespace discrepancies
    tokens = exact_text.strip().split()
    if not tokens:
        return []
    ws_pattern = re.compile(r"\s+".join(re.escape(tok) for tok in tokens))
    return [(m.start(), m.end()) for m in ws_pattern.finditer(chunk_text)]


class LocalLLMBackend(Protocol):
    """Protocol implemented by CPU mock, Transformers 4-bit, and vLLM backends."""

    @property
    def model_fingerprint(self) -> dict[str, Any]:
        """Return immutable metadata identifying model weights and quantization."""
        ...

    def generate(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        """Generate strict JSON response plus (input_tokens, output_tokens)."""
        ...


def _select_bnb_compute_dtype(torch_mod: Any) -> Any:
    """Return bfloat16 on Ampere+ GPUs (L4/A100) and float16 on Turing GPUs (T4)."""
    if (
        torch_mod.cuda.is_available()
        and getattr(torch_mod.cuda, "is_bf16_supported", lambda: False)()
    ):
        return torch_mod.bfloat16
    return torch_mod.float16


class Transformers4BitBackend:
    """Open-weight local GPU inference backend using Transformers + bitsandbytes NF4 4-bit."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        max_new_tokens: int = 1024,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.local_files_only = local_files_only
        self._model: Any = None
        self._tokenizer: Any = None
        self._fingerprint: dict[str, Any] = {
            "backend": "transformers-4bit-nf4",
            "model_id": model_id,
            "quantization": "bitsandbytes-nf4-4bit",
            "local_files_only": local_files_only,
            "config_sha256": "unloaded",
        }

    def load(self) -> None:
        """Load 4-bit quantized weights strictly from local Hugging Face cache."""
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError(
                "Transformers4BitBackend requires torch, transformers, bitsandbytes, and accelerate."
            ) from exc

        compute_dtype = _select_bnb_compute_dtype(torch)
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            local_files_only=self.local_files_only,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=quant_config,
            device_map="auto",
            local_files_only=self.local_files_only,
        )

        config_hash = "unavailable"
        name_or_path = getattr(self._model.config, "_name_or_path", "")
        if name_or_path:
            cfg_path = Path(name_or_path) / "config.json"
            if cfg_path.exists():
                config_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
        self._fingerprint["config_sha256"] = config_hash
        self._fingerprint["compute_dtype"] = str(compute_dtype)

    @property
    def model_fingerprint(self) -> dict[str, Any]:
        return dict(self._fingerprint)

    def generate(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        """Run offline 4-bit local generation on CUDA GPU."""
        self.load()
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer([prompt_text], return_tensors="pt").to(self._model.device)
        input_tokens = int(inputs["input_ids"].shape[-1])

        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        output_ids = generated_ids[0][input_tokens:]
        output_tokens = int(output_ids.shape[-1])
        decoded = self._tokenizer.decode(output_ids, skip_special_tokens=True)
        return decoded, input_tokens, output_tokens


class VLLMBackend:
    """Optional high-throughput offline vLLM backend for Colab Ultra A100 GPUs."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-14B-Instruct-AWQ",
        max_model_len: int = 8192,
        max_tokens: int = 1024,
        gpu_memory_utilization: float = 0.90,
    ) -> None:
        self.model_id = model_id
        self.max_model_len = max_model_len
        self.max_tokens = max_tokens
        self.gpu_memory_utilization = gpu_memory_utilization
        self._llm: Any = None
        self._fingerprint: dict[str, Any] = {
            "backend": "vllm-offline",
            "model_id": model_id,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
        }

    def load(self) -> None:
        if self._llm is not None:
            return
        try:
            from vllm import LLM  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("VLLMBackend requires the 'vllm' package installed.") from exc

        self._llm = LLM(
            model=self.model_id,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            trust_remote_code=False,
        )

    @property
    def model_fingerprint(self) -> dict[str, Any]:
        return dict(self._fingerprint)

    def generate(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        self.load()
        from vllm import SamplingParams  # type: ignore[import-not-found]

        tokenizer = self._llm.get_tokenizer()
        prompt_text = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        params = SamplingParams(temperature=0.0, max_tokens=self.max_tokens)
        outputs = self._llm.generate([prompt_text], params)
        first = outputs[0]
        in_tok = len(first.prompt_token_ids)
        out_tok = len(first.outputs[0].token_ids)
        return first.outputs[0].text, in_tok, out_tok


class MockLocalLLMBackend:
    """Zero-GPU deterministic mock LLM backend for CPU tests, CI, and CPU dry-runs.

    Emits strict JSON matching LLMResponseSchema so the full prompt, JSON parser,
    chunk alignment, and ZDREgressGuard paths are exercised identically to GPU execution.
    """

    _CODENAME_RE = re.compile(r"\bProject\s+[A-Z][a-zA-Z0-9-]{2,24}\b")
    _LEGAL_ENTITY_RE = re.compile(
        r"\b([A-Z][A-Za-z0-9&.,'-]+(?:\s+[A-Z][A-Za-z0-9&.,'-]+){0,4}\s+"
        r"(?:LLC|L\.L\.C\.|Inc\.|Corp\.|Corporation|Ltd\.|LLP|L\.P\.|Partners|Holdings|Capital|Bank|Health|BioSciences|Properties))(?=$|[\s,;:])"
    )
    _OCG_EXCEPTION_RE = re.compile(
        r"((?:OCG\s+Exception|Rate\s+Freeze\s+Exception|Billing\s+Carve-Out|Staffing\s+Waiver|Alternative\s+Fee\s+Cap)"
        r"\s*[:\-]\s*[^.\n]{12,180}\.?)",
        re.IGNORECASE,
    )
    _CONTEXTUAL_DEAL_RE = re.compile(
        r"(?:purchase\s+price|enterprise\s+value|settlement\s+authority|breakup\s+fee|earnout\s+cap|"
        r"base\s+rent|security\s+deposit|retainer\s+cap)\s*(?:of|:)?\s*"
        r"(\$[\d,]+(?:\.\d{1,2})?(?:\s*(?:million|billion|thousand|M|B))?)",
        re.IGNORECASE,
    )
    _PRIVILEGE_CONTEXT_RE = re.compile(
        r"((?:Counsel\s+Mental\s+Impression|Litigation\s+Reserve\s+Assessment|Privileged\s+Strategy\s+Note)"
        r"\s*[:\-]\s*[^.\n]{12,180}\.?)",
        re.IGNORECASE,
    )

    def __init__(self, model_id: str = "mock-qwen2.5-7b-instruct-4bit-cpu") -> None:
        self.model_id = model_id
        self._fingerprint: dict[str, Any] = {
            "backend": "mock-local-llm-cpu",
            "model_id": model_id,
            "quantization": "simulated-nf4-4bit",
            "config_sha256": hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:16],
        }

    @property
    def model_fingerprint(self) -> dict[str, Any]:
        return dict(self._fingerprint)

    @staticmethod
    def _extract_excerpt(user_prompt: str) -> str:
        marker_start = "<<<EXCERPT>>>\n"
        marker_end = "\n<<<END_EXCERPT>>>"
        i = user_prompt.find(marker_start)
        j = user_prompt.find(marker_end)
        if i != -1 and j != -1 and j > i:
            return user_prompt[i + len(marker_start) : j]
        return user_prompt

    def generate(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        excerpt = self._extract_excerpt(user_prompt)
        spans: list[dict[str, Any]] = []
        seen_texts: set[tuple[str, str]] = set()

        def _add(exact_text: str, category: EntityCategory, conf: float, risk: RiskLevel, rationale: str) -> None:
            key = (exact_text, category.value)
            if key in seen_texts or not exact_text.strip():
                return
            seen_texts.add(key)
            spans.append(
                {
                    "exact_text": exact_text,
                    "category": category.value,
                    "confidence": conf,
                    "risk_level": risk.value,
                    "rationale": rationale,
                }
            )

        for m in self._CODENAME_RE.finditer(excerpt):
            _add(
                m.group(0),
                EntityCategory.CLIENT_IDENTITY,
                0.88,
                RiskLevel.CRITICAL,
                "Confidential transaction codename identifying M&A deal or client matter.",
            )

        for m in self._LEGAL_ENTITY_RE.finditer(excerpt):
            entity_text = m.group(1).strip()
            # Filter obvious generic boilerplate phrases
            if entity_text.lower().startswith(("the ", "this ", "such ", "any ")):
                continue
            _add(
                entity_text,
                EntityCategory.CLIENT_IDENTITY,
                0.84,
                RiskLevel.HIGH,
                "Named corporate party or client entity identified in legal context.",
            )

        for m in self._OCG_EXCEPTION_RE.finditer(excerpt):
            _add(
                m.group(1).strip(),
                EntityCategory.OCG_EXCEPTION,
                0.83,
                RiskLevel.HIGH,
                "Outside counsel guideline exception or non-standard billing carve-out.",
            )

        for m in self._CONTEXTUAL_DEAL_RE.finditer(excerpt):
            _add(
                m.group(1).strip(),
                EntityCategory.DEAL_DOLLAR_AMOUNT,
                0.89,
                RiskLevel.HIGH,
                "Material transaction value, settlement cap, or commercial pricing figure.",
            )

        for m in self._PRIVILEGE_CONTEXT_RE.finditer(excerpt):
            _add(
                m.group(1).strip(),
                EntityCategory.PRIVILEGE_MARKER,
                0.87,
                RiskLevel.CRITICAL,
                "Attorney mental impression or privileged litigation reserve assessment.",
            )

        payload_json = json.dumps({"spans": spans}, ensure_ascii=False)
        approx_in_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        approx_out_tokens = max(1, len(payload_json) // 4)
        return payload_json, approx_in_tokens, approx_out_tokens


class LocalLLMDetector:
    """Layer 2 contextual legal detector enforcing ZDR egress guard and strict JSON parsing."""

    def __init__(
        self,
        backend: LocalLLMBackend | None = None,
        zdr_strict_mode: bool | None = None,
        chunk_size: int = 3000,
        chunk_overlap: int = 300,
    ) -> None:
        self.backend: LocalLLMBackend = backend or MockLocalLLMBackend()
        self.zdr_strict_mode = is_zdr_strict_mode_enabled(zdr_strict_mode)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.prompt_sha256 = compute_prompt_sha256()

    def detect(self, doc: IngestedDocument) -> tuple[list[DetectedSpan], dict[str, Any]]:
        """Detect contextual legal spans within ZDREgressGuard and align to global offsets."""
        if not doc.full_text:
            return [], {
                "model_fingerprint": self.backend.model_fingerprint,
                "prompt_sha256": self.prompt_sha256,
                "chunks": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "parse_warnings": [],
                "egress_guard_active": self.zdr_strict_mode,
                "latency_sec": 0.0,
            }

        t0 = time.perf_counter()
        chunks = chunk_document(doc.full_text, self.chunk_size, self.chunk_overlap)
        total_in_tokens = 0
        total_out_tokens = 0
        all_warnings: list[str] = []
        collected: list[DetectedSpan] = []
        seen_keys: set[tuple[int, int, EntityCategory]] = set()

        with ZDREgressGuard(strict=self.zdr_strict_mode):
            for chunk_offset, chunk_text in chunks:
                user_prompt = USER_PROMPT_TEMPLATE.format(
                    document_id=doc.document_id,
                    chunk_offset=chunk_offset,
                    excerpt=chunk_text,
                )
                raw_json, in_tok, out_tok = self.backend.generate(SYSTEM_PROMPT, user_prompt)
                total_in_tokens += in_tok
                total_out_tokens += out_tok

                items, warnings = parse_llm_json_output(raw_json)
                all_warnings.extend(warnings)

                for item in items:
                    local_matches = _find_exact_or_ws_spans(chunk_text, item.exact_text)
                    for local_start, local_end in local_matches:
                        global_start = chunk_offset + local_start
                        global_end = chunk_offset + local_end
                        key = (global_start, global_end, item.category)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        page, line = locate_span(doc, global_start, global_end)
                        span_digest = hashlib.sha256(
                            f"llm:{item.category.value}:{global_start}:{global_end}".encode("utf-8")
                        ).hexdigest()
                        collected.append(
                            DetectedSpan(
                                span_id=f"sp_{span_digest[:12]}",
                                category=item.category,
                                text=doc.full_text[global_start:global_end],
                                start=global_start,
                                end=global_end,
                                page=page,
                                line=line,
                                confidence=round(item.confidence, 4),
                                source=DetectionSource.LOCAL_LLM,
                                risk_level=item.risk_level,
                                detector_rule=f"local_llm:{self.backend.model_fingerprint.get('model_id', 'unknown')}",
                                rationale=item.rationale
                                or f"Local open-weight LLM flagged {item.category.value}.",
                            )
                        )

        elapsed = round(time.perf_counter() - t0, 4)
        collected.sort(key=lambda s: (s.start, s.end))
        meta = {
            "model_fingerprint": self.backend.model_fingerprint,
            "prompt_sha256": self.prompt_sha256,
            "chunks": len(chunks),
            "input_tokens": total_in_tokens,
            "output_tokens": total_out_tokens,
            "parse_warnings": all_warnings,
            "egress_guard_active": self.zdr_strict_mode,
            "latency_sec": elapsed,
        }
        return collected, meta
