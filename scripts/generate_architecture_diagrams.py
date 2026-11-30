"""Generate publication-grade architecture and dataset workflow diagrams for ClaimPreserve.

Creates two high-resolution (300 DPI) PNG diagrams in `results/phase4/figures/`:
1. `system_architecture_pipeline.png`: Four-stage end-to-end architecture (Stage 0 -> A -> B -> C).
2. `dataset_deduplication_workflow.png`: Zero-leakage OpenI/IU X-Ray curation and cluster splitting workflow.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent.parent / "results" / "phase4" / ".mplcache"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


FIGURES_DIR = Path(__file__).resolve().parent.parent / "results" / "phase4" / "figures"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body_lines: list[tuple[str, bool]] | list[str],
    edge_color: str = "#1e293b",
    face_color: str = "#ffffff",
    header_color: str = "#f1f5f9",
    title_color: str = "#0f172a",
    lw: float = 1.2,
    header_h: float = 0.34,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=lw,
        edgecolor=edge_color,
        facecolor=face_color,
        zorder=2,
    )
    ax.add_patch(box)

    if header_h > 0 and title:
        hdr = FancyBboxPatch(
            (x, y + h - header_h),
            w,
            header_h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=0.9,
            edgecolor=edge_color,
            facecolor=header_color,
            zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2,
            y + h - header_h / 2,
            title,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            fontfamily="DejaVu Serif",
            color=title_color,
            zorder=4,
        )
        text_top = y + h - header_h - 0.10
        avail_h = h - header_h - 0.18
    else:
        text_top = y + h - 0.12
        avail_h = h - 0.24

    n = max(1, len(body_lines))
    step = avail_h / n
    for i, item in enumerate(body_lines):
        if isinstance(item, tuple):
            line, is_bold = item
        else:
            line, is_bold = item, False
        cy = text_top - (i + 0.45) * step
        ax.text(
            x + w / 2,
            cy,
            line,
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold" if is_bold else "normal",
            fontfamily="DejaVu Serif",
            color="#1e293b",
            zorder=4,
        )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    lx_off: float = 0.0,
    ly_off: float = 0.16,
    color: str = "#334155",
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.25,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.4,
            fontstyle="italic",
            fontfamily="DejaVu Serif",
            color="#1e293b",
            bbox=dict(
                boxstyle="round,pad=0.14",
                facecolor="#ffffff",
                edgecolor="#e2e8f0",
                linewidth=0.5,
                alpha=0.96,
            ),
            zorder=6,
        )


def generate_system_architecture_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(12.8, 7.0), dpi=300)
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(
        6.4,
        6.72,
        "ClaimPreserve Four-Stage Pipeline: Ingestion, Claim Conditioning, Domain Guarding & NLI Verification",
        ha="center",
        va="center",
        fontsize=11.4,
        fontweight="bold",
        fontfamily="DejaVu Serif",
        color="#0f172a",
    )

    # Row 1: y = 4.45 .. 6.20 (h = 1.75)
    _draw_box(
        ax, 0.30, 4.45, 2.55, 1.75,
        "1. Input & Validation",
        [
            "PDF / PNG / JPEG / TXT",
            "Max Upload: 15 MB (Doc API)",
            "Magic-Byte Verification",
            "Page Router: NeedsOCR(p)",
            "(C_sub, R_img, CID noise)",
        ],
        edge_color="#1e3a8a", header_color="#eff6ff",
    )

    _draw_box(
        ax, 3.35, 4.45, 2.75, 1.75,
        "Stage 0: Hybrid Extraction",
        [
            "Native: PyMuPDF / pdfplumber",
            "Scan: 300/400 DPI Render",
            "OpenCV Deskew (2.2-15 deg)",
            "RapidOCR PP-OCRv3 ONNX",
            "Word-Gap Line Chunking (8px)",
        ],
        edge_color="#0f766e", header_color="#f0fdfa",
    )

    _draw_box(
        ax, 6.60, 4.45, 2.75, 1.75,
        "Section Parse & QA Gate",
        [
            "Section & PHI Isolation",
            "page_char_ranges Mapping",
            ("Quality: HIGH / MED / LOW", True),
            ("LOW -> HTTP 409 Block", True),
            "Ephemeral RAM Store (max 50)",
        ],
        edge_color="#b45309", header_color="#fffbeb",
    )

    _draw_box(
        ax, 9.95, 4.45, 2.55, 1.75,
        "Stage A: Claim Extractor",
        [
            "52-Concept Clinical Ontology",
            "Excl. Non-Finding Headers",
            "Pseudo-Negation Masking",
            "Local Modifier Window",
            "6-Field JSON + Page/Char Span",
        ],
        edge_color="#1d4ed8", header_color="#eff6ff",
    )

    _arrow(ax, 2.87, 5.32, 3.33, 5.32)
    _arrow(ax, 6.12, 5.32, 6.58, 5.32)
    _arrow(ax, 9.37, 5.32, 9.93, 5.32, "Pass", ly_off=0.22)

    # Row 2 Right: Domain Router (Stage B) & Dual Simplification Paths
    _draw_box(
        ax, 9.95, 1.93, 2.55, 1.55,
        "Stage B: Domain Router",
        [
            "detect_clinical_domain()",
            "Modality Classification:",
            "chest_xray vs. sinus_ent,",
            "neuro, abdomen, msk, gen.",
        ],
        edge_color="#0f766e", header_color="#f0fdfa",
    )

    _draw_box(
        ax, 6.60, 2.24, 2.75, 1.30,
        "Chest X-Ray Generator",
        [
            ("flan-t5-small (77M, FP32)", True),
            "Report-First Prompting",
            "Beam=4 + Hallucination Check",
            "Plain-English Post-Polisher",
        ],
        edge_color="#0369a1", header_color="#f0f9ff",
    )

    _draw_box(
        ax, 6.60, 0.72, 2.75, 1.28,
        "Cross-Organ Domain Guard",
        [
            ("Bypass Chest-Only Weights", True),
            "Filter Scanner Boilerplate",
            "RadLex Multi-Organ Lexicon",
            "Zero Thoracic Hallucinations",
        ],
        edge_color="#475569", header_color="#f8fafc",
    )

    _arrow(ax, 11.22, 4.43, 11.22, 3.50, "Report + Claims", lx_off=0.74, ly_off=0.0)
    _arrow(ax, 9.93, 2.90, 9.37, 2.90, "chest", ly_off=0.20)
    _arrow(ax, 9.93, 2.45, 9.37, 1.36, "non-chest", lx_off=0.14, ly_off=-0.24)

    # Row 2 Left: Stage C Verifier & Abstention Output
    _draw_box(
        ax, 3.35, 1.05, 2.75, 2.25,
        "Stage C: NLI Verifier",
        [
            "Re-Extract Output Claims",
            ("nli-deberta-v3-small (142M)", True),
            "Dynamic id2label Resolution",
            "Dual Clinical/Plain Hypotheses",
            "Clause-Scoped NLI + Neg-List",
            "6-State Triage Classification",
        ],
        edge_color="#7c2d12", header_color="#fff7ed",
    )

    _draw_box(
        ax, 0.30, 1.05, 2.55, 2.25,
        "Abstention & UI Output",
        [
            "preserved / missing",
            "polarity / certainty_changed",
            "unsupported / inconclusive",
            ("needs_human_review Gate", True),
            "Click-to-Highlight Page N",
            "Zero DB (RAM Session Only)",
        ],
        edge_color="#0f172a", header_color="#f1f5f9",
    )

    _arrow(ax, 6.58, 2.88, 6.12, 2.38)
    _arrow(ax, 6.58, 1.36, 6.12, 1.90)
    # Direct source claims feed cleanly across open corridor (y = 3.56..4.43) from Stage A bottom to Stage C top
    _arrow(
        ax,
        10.50,
        4.43,
        4.72,
        3.32,
        "Source Claims (Stage A -> Stage C)",
        lx_off=-0.10,
        ly_off=0.18,
        rad=0.04,
        ls="--",
    )
    _arrow(ax, 3.33, 2.18, 2.87, 2.18)

    ax.text(
        6.4,
        0.34,
        "Execution Invariants: All models execute 100% locally (HF_HUB_OFFLINE=1); FP32 enforced on GTX 1650 GPU under threading.Lock;\n"
        "High surface lexical similarity alone never auto-certifies clinical safety when Stage C NLI entailment < 0.55.",
        ha="center",
        va="center",
        fontsize=8.0,
        fontstyle="italic",
        fontfamily="DejaVu Serif",
        color="#334155",
    )

    out_path = FIGURES_DIR / "system_architecture_pipeline.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def generate_dataset_workflow_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(12.8, 6.0), dpi=300)
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(
        6.4,
        5.72,
        "Indiana University Chest X-Ray (OpenI) Curation, Two-Stage Deduplication & Zero-Leakage Split Workflow",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        fontfamily="DejaVu Serif",
        color="#0f172a",
    )

    # Top row (y = 3.55 .. 5.20, h = 1.65)
    _draw_box(
        ax, 0.30, 3.55, 2.60, 1.65,
        "1. Raw XML Acquisition",
        [
            "NLMCXR_reports.tgz",
            "Archive Size: 1,112,632 bytes",
            ("3,955 Raw XML Reports", True),
            "Safe defusedxml Parsing",
            "(0 XML Parse Errors)",
        ],
        edge_color="#1e3a8a", header_color="#eff6ff",
    )

    _draw_box(
        ax, 3.45, 3.55, 2.70, 1.65,
        "2. Content Filtering",
        [
            "Remove XXXX Placeholders",
            "Drop <15 chars or <3 words",
            "(28 Empty Reports Excluded)",
            ("3,927 Usable Reports", True),
            "3,425 Findings | 3,921 Impr.",
        ],
        edge_color="#0f766e", header_color="#f0fdfa",
    )

    _draw_box(
        ax, 6.70, 3.55, 2.70, 1.65,
        "3. Exact Deduplication",
        [
            "Lowercase + Strip Punctuation",
            "SHA-256 Digest Indexing",
            "799 Template Duplicates Merged",
            ("3,128 Unique Reports", True),
            "Provenance IDs Preserved",
        ],
        edge_color="#b45309", header_color="#fffbeb",
    )

    _draw_box(
        ax, 9.95, 3.55, 2.55, 1.65,
        "4. Cluster Union-Find",
        [
            "Word 3-Gram Shingle Index",
            "Jaccard >= 0.90 & Len >= 0.90",
            "+ Shared patient_uid Graph",
            "17 Edges / 13 Multi-Clusters",
            ("3,112 Indep. Clusters", True),
        ],
        edge_color="#1d4ed8", header_color="#eff6ff",
    )

    _arrow(ax, 2.92, 4.38, 3.43, 4.38)
    _arrow(ax, 6.17, 4.38, 6.68, 4.38)
    _arrow(ax, 9.42, 4.38, 9.93, 4.38)

    # Bottom row (y = 1.15 .. 2.95, h = 1.80)
    _draw_box(
        ax, 8.85, 1.15, 3.65, 1.80,
        "5. Cluster-Stratified Split (seed=42)",
        [
            ("Train (80%): 2,502 Rpts (2,490 Clust.)", True),
            ("Val (10%): 313 Rpts (312 Clust.)", True),
            ("Test (10%): 313 Rpts (310 Clust.)", True),
            "verify_no_leakage(): 0 Overlaps Across",
            "report_id, patient_uid, hash, cluster_id",
        ],
        edge_color="#0f172a", header_color="#f1f5f9",
    )

    _draw_box(
        ax, 4.65, 1.15, 3.60, 1.80,
        "6. Non-Circular Weak Supervision",
        [
            "UMLS/RadLex Lexicon Substitution",
            ("AST Guard: Zero Imports of src.claims", True),
            "Train: 12,113 Claims (FRE 24.3 -> 68.6)",
            "Val: 1,561 Claims (FRE 22.9 -> 67.5)",
            "Test: 1,504 Claims (FRE 24.1 -> 67.5)",
        ],
        edge_color="#0369a1", header_color="#f0f9ff",
    )

    _draw_box(
        ax, 0.30, 1.15, 3.75, 1.80,
        "7. Researcher-Audited Subset (n=50)",
        [
            "Sampled Strictly From Test Split (0 Leak)",
            "5 Clinical Strata (10 Reports Each):",
            "uncertain, chronic/dev, severity, pos, norm",
            ("256 Claims (5.12/Rpt) | FRE 19.3 -> 65.9", True),
            "Fluent Patient-Ready Reference Targets",
        ],
        edge_color="#7c2d12", header_color="#fff7ed",
    )

    _arrow(ax, 11.22, 3.53, 10.68, 2.97)
    _arrow(ax, 8.83, 2.05, 8.27, 2.05)
    # Route Test Split -> Audited 50 cleanly BELOW all bottom boxes (y=1.15 -> curves down through y=0.68)
    _arrow(
        ax,
        10.68,
        1.13,
        2.18,
        1.13,
        "50 Stratified Held-Out Test Reports (Zero Train/Val Overlap)",
        lx_off=0.0,
        ly_off=-0.32,
        rad=-0.08,
        ls="--",
    )

    ax.text(
        6.4,
        0.22,
        "Invariant Verification: Automated AST and split-overlap suites confirm zero cross-split leakage and strict separation between weak targets and Stage A claims.",
        ha="center",
        va="center",
        fontsize=8.0,
        fontstyle="italic",
        fontfamily="DejaVu Serif",
        color="#334155",
    )

    out_path = FIGURES_DIR / "dataset_deduplication_workflow.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p1 = generate_system_architecture_diagram()
    p2 = generate_dataset_workflow_diagram()
    print(f"Generated: {p1} ({p1.stat().st_size} bytes)")
    print(f"Generated: {p2} ({p2.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
