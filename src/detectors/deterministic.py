"""Layer 1 deterministic PII and legal pattern detector (Regex + optional Microsoft Presidio/spaCy)."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Any

from src.ingest import locate_span
from src.models import DetectedSpan, DetectionSource, EntityCategory, IngestedDocument, RiskLevel


@dataclass(frozen=True)
class _RegexRule:
    name: str
    category: EntityCategory
    pattern: re.Pattern[str]
    confidence: float
    risk_level: RiskLevel
    rationale: str
    group: int = 0
    requires_luhn: bool = False
    min_digits: int = 0


def _passes_luhn(candidate: str) -> bool:
    """Validate a candidate payment card string using the Luhn checksum."""
    digits = [int(ch) for ch in candidate if ch.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


_DEFAULT_RULES: tuple[_RegexRule, ...] = (
    _RegexRule(
        name="regex_ssn",
        category=EntityCategory.SSN,
        pattern=re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        confidence=0.98,
        risk_level=RiskLevel.CRITICAL,
        rationale="Deterministic US Social Security Number format (XXX-XX-XXXX).",
    ),
    _RegexRule(
        name="regex_ein",
        category=EntityCategory.EIN,
        pattern=re.compile(
            r"\b(?:EIN|FEIN|Tax\s*ID|Employer\s*Identification\s*(?:No\.?|Number))[:#\s-]*(\d{2}-\d{7})\b",
            re.IGNORECASE,
        ),
        confidence=0.96,
        risk_level=RiskLevel.HIGH,
        rationale="Context-anchored Federal Employer Identification Number (XX-XXXXXXX).",
        group=1,
    ),
    _RegexRule(
        name="regex_email",
        category=EntityCategory.EMAIL,
        pattern=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        confidence=0.98,
        risk_level=RiskLevel.HIGH,
        rationale="Deterministic RFC-style email address pattern.",
    ),
    _RegexRule(
        name="regex_phone",
        category=EntityCategory.PHONE,
        pattern=re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"),
        confidence=0.94,
        risk_level=RiskLevel.HIGH,
        rationale="Deterministic North American telephone number format.",
    ),
    _RegexRule(
        name="regex_routing_number",
        category=EntityCategory.ROUTING_NUMBER,
        pattern=re.compile(
            r"\b(?:ABA|Routing(?:\s*(?:No\.?|Number|#))?)[:#\s-]*(\d{9})\b",
            re.IGNORECASE,
        ),
        confidence=0.95,
        risk_level=RiskLevel.CRITICAL,
        rationale="Context-anchored 9-digit ABA bank routing transit number.",
        group=1,
    ),
    _RegexRule(
        name="regex_bank_account",
        category=EntityCategory.BANK_ACCOUNT,
        pattern=re.compile(
            r"\b(?:Account(?:\s*(?:No\.?|Number|#))?|Acct(?:\s*(?:No\.?|#))?|IBAN)[:#\s-]*([A-Z0-9-]{6,22})\b",
            re.IGNORECASE,
        ),
        confidence=0.95,
        risk_level=RiskLevel.CRITICAL,
        rationale="Context-anchored financial account or IBAN identifier.",
        group=1,
        min_digits=4,
    ),
    _RegexRule(
        name="regex_credit_card",
        category=EntityCategory.CREDIT_CARD,
        pattern=re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        confidence=0.97,
        risk_level=RiskLevel.CRITICAL,
        rationale="Payment card pattern verified via Luhn checksum.",
        requires_luhn=True,
    ),
    _RegexRule(
        name="regex_matter_id",
        category=EntityCategory.MATTER_ID,
        pattern=re.compile(
            r"\b(?:Matter|Client|File|Engagement)\s*(?:No\.?|ID|Number|#)[:\s-]*([A-Z0-9][A-Z0-9-]{3,24})\b",
            re.IGNORECASE,
        ),
        confidence=0.93,
        risk_level=RiskLevel.HIGH,
        rationale="Law-firm client/matter tracking identifier.",
        group=1,
        min_digits=2,
    ),
    _RegexRule(
        name="regex_privilege_marker",
        category=EntityCategory.PRIVILEGE_MARKER,
        pattern=re.compile(
            r"\b(?:"
            r"ATTORNEY[- ]CLIENT\s+PRIVILEGED(?:\s*(?:&|AND|//|/)\s*(?:CONFIDENTIAL|ATTORNEY\s+WORK\s+PRODUCT|WORK\s+PRODUCT))?|"
            r"ATTORNEY\s+WORK\s+PRODUCT|"
            r"PRIVILEGED\s*(?:&|AND)\s*CONFIDENTIAL|"
            r"SUBJECT\s+TO\s+(?:FEDERAL\s+RULE\s+OF\s+EVIDENCE|FRE)\s*408|"
            r"COMMON\s+INTEREST\s+PRIVILEGE|"
            r"JOINT\s+DEFENSE\s+PRIVILEGED"
            r")\b",
            re.IGNORECASE,
        ),
        confidence=0.95,
        risk_level=RiskLevel.HIGH,
        rationale="Explicit legal privilege or Rule 408 settlement confidentiality marker.",
    ),
    _RegexRule(
        name="regex_deal_dollar_amount",
        category=EntityCategory.DEAL_DOLLAR_AMOUNT,
        pattern=re.compile(
            r"(?<!\w)(?:\$[\d,]+(?:\.\d{1,2})?(?:\s*(?:million|billion|thousand|M|B))?|"
            r"USD\s*[\d,]+(?:\.\d{1,2})?(?:\s*(?:million|billion|thousand|M|B))?)\b"
        ),
        confidence=0.86,
        risk_level=RiskLevel.HIGH,
        rationale="Monetary figure requiring human verification for deal sensitivity vs. statutory/boilerplate fee.",
    ),
    _RegexRule(
        name="regex_date_long",
        category=EntityCategory.DATE,
        pattern=re.compile(
            r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b"
        ),
        confidence=0.85,
        risk_level=RiskLevel.LOW,
        rationale="Calendar date (Month DD, YYYY).",
    ),
    _RegexRule(
        name="regex_date_iso",
        category=EntityCategory.DATE,
        pattern=re.compile(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b"),
        confidence=0.85,
        risk_level=RiskLevel.LOW,
        rationale="ISO-8601 calendar date (YYYY-MM-DD).",
    ),
    _RegexRule(
        name="regex_date_us",
        category=EntityCategory.DATE,
        pattern=re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b"),
        confidence=0.84,
        risk_level=RiskLevel.LOW,
        rationale="US calendar date (MM/DD/YYYY).",
    ),
    _RegexRule(
        name="regex_street_address",
        category=EntityCategory.STREET_ADDRESS,
        pattern=re.compile(
            r"\b\d{1,6}\s+(?:[A-Z][a-zA-Z0-9.'-]+\s+){1,4}"
            r"(?:Street|St\.?|Avenue|Ave\.?|Boulevard|Blvd\.?|Road|Rd\.?|Drive|Dr\.?|Lane|Ln\.?|Plaza|Parkway|Pkwy\.?|Way|Court|Ct\.?|Mall|Circle|Cir\.?|Terrace|Ter\.?)"
            r"(?:,\s*(?:Suite|Ste\.?|Floor|Fl\.?|Unit)\s*[A-Z0-9-]+)?\b"
        ),
        confidence=0.82,
        risk_level=RiskLevel.MEDIUM,
        rationale="Physical street address requiring context check before redaction.",
    ),
)

_PRESIDIO_ENTITY_MAP: dict[str, tuple[EntityCategory, RiskLevel]] = {
    "US_SSN": (EntityCategory.SSN, RiskLevel.CRITICAL),
    "EMAIL_ADDRESS": (EntityCategory.EMAIL, RiskLevel.HIGH),
    "PHONE_NUMBER": (EntityCategory.PHONE, RiskLevel.HIGH),
    "PERSON": (EntityCategory.PERSON, RiskLevel.MEDIUM),
    "LOCATION": (EntityCategory.STREET_ADDRESS, RiskLevel.MEDIUM),
    "US_BANK_NUMBER": (EntityCategory.BANK_ACCOUNT, RiskLevel.CRITICAL),
    "CREDIT_CARD": (EntityCategory.CREDIT_CARD, RiskLevel.CRITICAL),
    "DATE_TIME": (EntityCategory.DATE, RiskLevel.LOW),
}


def _make_span_id(prefix: str, start: int, end: int, category: EntityCategory) -> str:
    digest = hashlib.sha256(f"{prefix}:{category.value}:{start}:{end}".encode("utf-8")).hexdigest()
    return f"sp_{digest[:12]}"


def _deduplicate_overlaps(spans: list[DetectedSpan]) -> list[DetectedSpan]:
    """Resolve overlapping detections within Layer 1 by keeping higher confidence / longer spans."""
    if not spans:
        return []
    ordered = sorted(
        spans,
        key=lambda s: (-s.confidence, -(s.end - s.start), s.start),
    )
    accepted: list[DetectedSpan] = []
    for candidate in ordered:
        overlaps = any(
            not (candidate.end <= existing.start or candidate.start >= existing.end)
            for existing in accepted
        )
        if not overlaps:
            accepted.append(candidate)
    return sorted(accepted, key=lambda s: (s.start, s.end))


class DeterministicDetector:
    """Layer 1 detector combining curated legal/PII regex rules and optional Microsoft Presidio."""

    def __init__(
        self,
        use_presidio: bool = True,
        min_confidence: float = 0.5,
        presidio_engine: Any | None = None,
    ) -> None:
        self.min_confidence = min_confidence
        self._presidio_engine = presidio_engine
        self.presidio_available = presidio_engine is not None

        if use_presidio and self._presidio_engine is None:
            self._presidio_engine = self._init_presidio_engine()
            self.presidio_available = self._presidio_engine is not None

    @staticmethod
    def _init_presidio_engine() -> Any | None:
        """Lazily initialize Presidio AnalyzerEngine using locally installed spaCy models only."""
        try:
            import spacy  # type: ignore[import-not-found]
            from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]
            from presidio_analyzer.nlp_engine import NlpEngineProvider  # type: ignore[import-not-found]
        except Exception:
            return None

        # Silence harmless non-English CreditCardRecognizer warnings when running English-only
        logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)

        selected_model: str | None = None
        for candidate in ("en_core_web_lg", "en_core_web_md", "en_core_web_sm"):
            try:
                if spacy.util.is_package(candidate):
                    selected_model = candidate
                    break
            except Exception:
                continue

        if selected_model is None:
            return None

        try:
            nlp_engine = NlpEngineProvider(
                nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "en", "model_name": selected_model}],
                }
            ).create_engine()
            return AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
        except Exception:
            return None

    def detect(self, doc: IngestedDocument) -> list[DetectedSpan]:
        """Detect deterministic PII, financial IDs, dates, addresses, and privilege markers."""
        text = doc.full_text
        if not text:
            return []

        raw_hits: list[DetectedSpan] = []

        for rule in _DEFAULT_RULES:
            if rule.confidence < self.min_confidence:
                continue
            for match in rule.pattern.finditer(text):
                start, end = match.span(rule.group)
                if start < 0 or end <= start:
                    continue
                matched_text = text[start:end]
                if rule.requires_luhn and not _passes_luhn(matched_text):
                    continue
                if rule.min_digits and sum(ch.isdigit() for ch in matched_text) < rule.min_digits:
                    continue
                page, line = locate_span(doc, start, end)
                raw_hits.append(
                    DetectedSpan(
                        span_id=_make_span_id("det", start, end, rule.category),
                        category=rule.category,
                        text=matched_text,
                        start=start,
                        end=end,
                        page=page,
                        line=line,
                        confidence=rule.confidence,
                        source=DetectionSource.DETERMINISTIC,
                        risk_level=rule.risk_level,
                        detector_rule=rule.name,
                        rationale=rule.rationale,
                    )
                )

        if self._presidio_engine is not None:
            raw_hits.extend(self._run_presidio(doc))

        return _deduplicate_overlaps(raw_hits)

    def _run_presidio(self, doc: IngestedDocument) -> list[DetectedSpan]:
        """Execute Presidio NER over full_text and map recognized entities to DetectedSpan."""
        entities = list(_PRESIDIO_ENTITY_MAP.keys())
        results = self._presidio_engine.analyze(
            text=doc.full_text,
            entities=entities,
            language="en",
        )
        hits: list[DetectedSpan] = []
        for res in results:
            score = float(getattr(res, "score", 0.0))
            if score < self.min_confidence:
                continue
            entity_type = str(getattr(res, "entity_type", ""))
            if entity_type not in _PRESIDIO_ENTITY_MAP:
                continue
            start = int(res.start)
            end = int(res.end)
            if start < 0 or end <= start or end > len(doc.full_text):
                continue
            category, risk_level = _PRESIDIO_ENTITY_MAP[entity_type]
            page, line = locate_span(doc, start, end)
            hits.append(
                DetectedSpan(
                    span_id=_make_span_id("presidio", start, end, category),
                    category=category,
                    text=doc.full_text[start:end],
                    start=start,
                    end=end,
                    page=page,
                    line=line,
                    confidence=round(min(1.0, max(0.0, score)), 4),
                    source=DetectionSource.PRESIDIO,
                    risk_level=risk_level,
                    detector_rule=f"presidio_{entity_type.lower()}",
                    rationale=f"Microsoft Presidio/spaCy NER detected {entity_type}.",
                )
            )
        return hits
