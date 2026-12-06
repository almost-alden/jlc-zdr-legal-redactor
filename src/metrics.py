"""Benchmarking, GPU telemetry, Precision/Recall evaluation, and commercial API cost comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.models import DetectedSpan, EntityCategory

_DETERMINISTIC_PII_CATEGORIES: set[str] = {
    EntityCategory.SSN.value,
    EntityCategory.EIN.value,
    EntityCategory.EMAIL.value,
    EntityCategory.PHONE.value,
    EntityCategory.BANK_ACCOUNT.value,
    EntityCategory.ROUTING_NUMBER.value,
    EntityCategory.CREDIT_CARD.value,
    EntityCategory.DATE.value,
    EntityCategory.STREET_ADDRESS.value,
    EntityCategory.MATTER_ID.value,
}

_CONTEXTUAL_LEGAL_CATEGORIES: set[str] = {
    EntityCategory.CLIENT_IDENTITY.value,
    EntityCategory.DEAL_DOLLAR_AMOUNT.value,
    EntityCategory.PRIVILEGE_MARKER.value,
    EntityCategory.OCG_EXCEPTION.value,
    EntityCategory.CONTEXTUAL_SECRET.value,
    EntityCategory.PERSON.value,
    EntityCategory.ORGANIZATION.value,
}


@dataclass(frozen=True)
class CommercialPricingConfig:
    """Reference pricing ($ USD) per 1M tokens and Colab Ultra GPU compute rates ($/hr)."""

    api_rates_per_1m: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "gpt-4o": (2.50, 10.00),
            "claude-sonnet-4": (3.00, 15.00),
            "claude-opus-4": (15.00, 75.00),
        }
    )
    colab_hourly_usd: dict[str, float] = field(
        default_factory=lambda: {
            "A100": 1.10,
            "L4": 0.25,
            "T4": 0.15,
            "CPU": 0.00,
        }
    )


def infer_gpu_tier(gpu_name: str) -> str:
    """Map CUDA device name string to a standard Colab hardware tier key."""
    upper = gpu_name.upper()
    if "A100" in upper:
        return "A100"
    if "L4" in upper:
        return "L4"
    if "T4" in upper:
        return "T4"
    return "CPU"


def get_gpu_stats() -> dict[str, Any]:
    """Return CUDA GPU telemetry if torch+CUDA are available, else graceful CPU fallback."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return {
            "device_type": "cpu",
            "gpu_name": "CPU",
            "gpu_tier": "CPU",
            "vram_allocated_mb": 0.0,
            "vram_peak_mb": 0.0,
            "vram_total_mb": 0.0,
        }

    if not torch.cuda.is_available():
        return {
            "device_type": "cpu",
            "gpu_name": "CPU",
            "gpu_tier": "CPU",
            "vram_allocated_mb": 0.0,
            "vram_peak_mb": 0.0,
            "vram_total_mb": 0.0,
        }

    idx = torch.cuda.current_device()
    name = str(torch.cuda.get_device_name(idx))
    alloc_mb = round(torch.cuda.memory_allocated(idx) / (1024**2), 2)
    peak_mb = round(torch.cuda.max_memory_allocated(idx) / (1024**2), 2)
    total_mb = round(torch.cuda.get_device_properties(idx).total_memory / (1024**2), 2)
    return {
        "device_type": "cuda",
        "gpu_name": name,
        "gpu_tier": infer_gpu_tier(name),
        "vram_allocated_mb": alloc_mb,
        "vram_peak_mb": peak_mb,
        "vram_total_mb": total_mb,
    }


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * prec * rec, prec + rec)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def _span_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter == 0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def evaluate_spans_against_ground_truth(
    predicted: list[DetectedSpan],
    ground_truth: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Score predicted DetectedSpans against ground-truth spans using 1-to-1 IoU matching."""
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()

    # Score candidate pairs descending by IoU, enforcing matching category
    candidates: list[tuple[float, int, int]] = []
    for p_idx, pred in enumerate(predicted):
        for g_idx, gt in enumerate(ground_truth):
            if pred.category.value != gt["category"]:
                continue
            iou = _span_iou(pred.start, pred.end, int(gt["start"]), int(gt["end"]))
            if iou >= iou_threshold:
                candidates.append((iou, p_idx, g_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, p_idx, g_idx in candidates:
        if p_idx in matched_pred or g_idx in matched_gt:
            continue
        matched_pred.add(p_idx)
        matched_gt.add(g_idx)

    tp = len(matched_pred)
    fp = len(predicted) - tp
    fn = len(ground_truth) - len(matched_gt)
    overall = _prf(tp, fp, fn)

    # Category & group breakdown
    all_cats = sorted(
        {p.category.value for p in predicted} | {str(g["category"]) for g in ground_truth}
    )
    per_category: dict[str, dict[str, Any]] = {}
    for cat in all_cats:
        c_tp = sum(1 for p_idx in matched_pred if predicted[p_idx].category.value == cat)
        c_fp = sum(
            1
            for p_idx, p in enumerate(predicted)
            if p_idx not in matched_pred and p.category.value == cat
        )
        c_fn = sum(
            1
            for g_idx, g in enumerate(ground_truth)
            if g_idx not in matched_gt and str(g["category"]) == cat
        )
        per_category[cat] = _prf(c_tp, c_fp, c_fn)

    def _group_stats(cat_set: set[str]) -> dict[str, Any]:
        g_tp = sum(1 for p_idx in matched_pred if predicted[p_idx].category.value in cat_set)
        g_fp = sum(
            1
            for p_idx, p in enumerate(predicted)
            if p_idx not in matched_pred and p.category.value in cat_set
        )
        g_fn = sum(
            1
            for g_idx, g in enumerate(ground_truth)
            if g_idx not in matched_gt and str(g["category"]) in cat_set
        )
        return _prf(g_tp, g_fp, g_fn)

    return {
        **overall,
        "per_category": per_category,
        "by_group": {
            "deterministic_pii": _group_stats(_DETERMINISTIC_PII_CATEGORIES),
            "contextual_legal": _group_stats(_CONTEXTUAL_LEGAL_CATEGORIES),
        },
    }


class BenchmarkTracker:
    """Accumulates latency, VRAM, token cost comparisons, and accuracy across a run."""

    def __init__(self, pricing: CommercialPricingConfig | None = None) -> None:
        self.pricing = pricing or CommercialPricingConfig()
        self.records: list[dict[str, Any]] = []

    def estimate_api_costs(self, input_tokens: int, output_tokens: int) -> dict[str, float]:
        """Estimate hypothetical commercial frontier API cost for equivalent token volume."""
        costs: dict[str, float] = {}
        for provider, (in_rate, out_rate) in self.pricing.api_rates_per_1m.items():
            cost = (input_tokens / 1_000_000.0) * in_rate + (
                output_tokens / 1_000_000.0
            ) * out_rate
            costs[provider] = round(cost, 6)
        return costs

    def estimate_local_compute_cost(self, elapsed_sec: float, gpu_tier: str) -> float:
        """Estimate local GPU runtime cost from Colab Ultra hourly rate."""
        hourly = self.pricing.colab_hourly_usd.get(gpu_tier, 0.0)
        return round((elapsed_sec / 3600.0) * hourly, 6)

    def record_document(
        self,
        document_id: str,
        source_filename: str,
        page_count: int,
        ingest_sec: float,
        deterministic_sec: float,
        llm_sec: float,
        gate_sec: float,
        input_tokens: int,
        output_tokens: int,
        detected_count: int,
        redacted_count: int,
        gpu_stats: dict[str, Any] | None = None,
        evaluation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record metrics for a single document and compute derived throughput & cost ratios."""
        stats = gpu_stats or get_gpu_stats()
        total_sec = round(ingest_sec + deterministic_sec + llm_sec + gate_sec, 4)
        pages_per_min = round((page_count / total_sec) * 60.0, 2) if total_sec > 0 else 0.0
        local_cost_usd = self.estimate_local_compute_cost(total_sec, str(stats.get("gpu_tier", "CPU")))
        commercial_costs = self.estimate_api_costs(input_tokens, output_tokens)

        rec: dict[str, Any] = {
            "document_id": document_id,
            "source_filename": source_filename,
            "page_count": page_count,
            "ingest_sec": round(ingest_sec, 4),
            "deterministic_sec": round(deterministic_sec, 4),
            "llm_sec": round(llm_sec, 4),
            "gate_sec": round(gate_sec, 4),
            "total_sec": total_sec,
            "pages_per_min": pages_per_min,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "detected_count": detected_count,
            "redacted_count": redacted_count,
            "gpu_tier": stats.get("gpu_tier", "CPU"),
            "gpu_name": stats.get("gpu_name", "CPU"),
            "vram_peak_mb": stats.get("vram_peak_mb", 0.0),
            "local_compute_usd": local_cost_usd,
            "commercial_costs_usd": commercial_costs,
            "evaluation": evaluation or {},
        }
        self.records.append(rec)
        return rec

    def aggregate(self) -> dict[str, Any]:
        """Compute portfolio/matter-level summary metrics and 10,000-page cost projections."""
        if not self.records:
            return {
                "documents": 0,
                "pages": 0,
                "total_sec": 0.0,
                "pages_per_min": 0.0,
                "peak_vram_mb": 0.0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "local_compute_usd": 0.0,
                "commercial_costs_usd": {k: 0.0 for k in self.pricing.api_rates_per_1m},
                "savings_vs_claude_opus_pct": 0.0,
                "evaluation": {"tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
                "projection_10k_pages": {},
            }

        total_pages = sum(int(r["page_count"]) for r in self.records)
        total_sec = round(sum(float(r["total_sec"]) for r in self.records), 4)
        pages_per_min = round((total_pages / total_sec) * 60.0, 2) if total_sec > 0 else 0.0
        peak_vram = max(float(r["vram_peak_mb"]) for r in self.records)
        total_in = sum(int(r["input_tokens"]) for r in self.records)
        total_out = sum(int(r["output_tokens"]) for r in self.records)
        local_usd = round(sum(float(r["local_compute_usd"]) for r in self.records), 6)

        comm_totals = {
            provider: round(
                sum(float(r["commercial_costs_usd"].get(provider, 0.0)) for r in self.records), 6
            )
            for provider in self.pricing.api_rates_per_1m
        }
        opus_total = comm_totals.get("claude-opus-4", 0.0)
        savings_pct = (
            round(((opus_total - local_usd) / opus_total) * 100.0, 2) if opus_total > 0 else 100.0
        )

        # Aggregate micro-averaged P/R/F1 across evaluated docs
        tp_sum = sum(int(r["evaluation"].get("tp", 0)) for r in self.records)
        fp_sum = sum(int(r["evaluation"].get("fp", 0)) for r in self.records)
        fn_sum = sum(int(r["evaluation"].get("fn", 0)) for r in self.records)
        eval_agg = _prf(tp_sum, fp_sum, fn_sum)

        # 10,000-page linear matter projection
        scale = 10_000.0 / total_pages if total_pages > 0 else 0.0
        proj_hours = round((total_sec * scale) / 3600.0, 2)
        proj_local = round(local_usd * scale, 2)
        proj_comm = {k: round(v * scale, 2) for k, v in comm_totals.items()}

        return {
            "documents": len(self.records),
            "pages": total_pages,
            "total_sec": total_sec,
            "pages_per_min": pages_per_min,
            "peak_vram_mb": peak_vram,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "local_compute_usd": local_usd,
            "commercial_costs_usd": comm_totals,
            "savings_vs_claude_opus_pct": savings_pct,
            "evaluation": eval_agg,
            "projection_10k_pages": {
                "estimated_hours": proj_hours,
                "local_colab_usd": proj_local,
                "commercial_usd": proj_comm,
            },
        }


def format_benchmark_markdown(doc_results: list[dict[str, Any]], aggregate: dict[str, Any]) -> str:
    """Render per-document and aggregate benchmark results as clean Markdown tables."""
    lines: list[str] = [
        "### Per-Document Benchmark Results",
        "",
        "| Document | Pages | Latency (s) | Throughput (pg/m) | Detected | Redacted | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in doc_results:
        ev = r.get("evaluation") or {}
        prec = f"{ev['precision']:.3f}" if "precision" in ev else "n/a"
        rec = f"{ev['recall']:.3f}" if "recall" in ev else "n/a"
        f1 = f"{ev['f1']:.3f}" if "f1" in ev else "n/a"
        lines.append(
            f"| `{r['source_filename']}` | {r['page_count']} | {r['total_sec']:.3f} | "
            f"{r['pages_per_min']:.1f} | {r['detected_count']} | {r['redacted_count']} | "
            f"{prec} | {rec} | {f1} |"
        )

    ev_all = aggregate.get("evaluation", {})
    proj = aggregate.get("projection_10k_pages", {})
    proj_comm = proj.get("commercial_usd", {})
    lines.extend(
        [
            "",
            "### Aggregate Summary & 10,000-Page Matter Projection",
            "",
            f"- **Documents / Pages**: {aggregate['documents']} docs / {aggregate['pages']} pages",
            f"- **Total Wall-Clock Time**: {aggregate['total_sec']:.3f} s ({aggregate['pages_per_min']:.1f} pages/min)",
            f"- **Peak GPU VRAM**: {aggregate['peak_vram_mb']:.1f} MB",
            f"- **Micro Accuracy**: Precision={ev_all.get('precision', 0.0):.3f}, "
            f"Recall={ev_all.get('recall', 0.0):.3f}, F1={ev_all.get('f1', 0.0):.3f}",
            f"- **10,000-Page Projected Cost (Local ZDR)**: ${proj.get('local_colab_usd', 0.0):.2f} "
            f"(vs. Claude Sonnet 4: ${proj_comm.get('claude-sonnet-4', 0.0):.2f}, "
            f"Claude Opus 4: ${proj_comm.get('claude-opus-4', 0.0):.2f}, "
            f"GPT-4o: ${proj_comm.get('gpt-4o', 0.0):.2f})",
        ]
    )
    return "\n".join(lines)
