"""OpenI / IU X-Ray XML loader, cleaner, and optional MIMIC-CXR adapter."""

from __future__ import annotations

import csv
import hashlib
import re
import tarfile
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel, Field

try:
    import defusedxml.ElementTree as ET
except ImportError:  # pragma: no cover - fallback when defusedxml is unavailable
    import xml.etree.ElementTree as ET


DEFAULT_OPENI_URL = "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz"

_DEID_PHRASE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:dated|on|from|since|compared\s+(?:with|to)|prior\s+(?:exam|study|radiograph|chest\s+x-?ray)(?:\s+(?:of|from|dated))?)\s+X{2,}(?:\s+and\s+X{2,})*",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{1,2}/\d{1,2}/X{2,}\b", re.IGNORECASE),
    re.compile(r"\bX{2,}-\d{1,2}-X{2,}\b", re.IGNORECASE),
    re.compile(r"\bX{2,}\b"),
]


class RadiologyReportRecord(BaseModel):
    """Normalized representation of a single radiology report."""

    report_id: str
    patient_uid: str
    source_dataset: str = "openi_iu_xray"
    indication: str = ""
    comparison: str = ""
    raw_findings: str = ""
    raw_impression: str = ""
    clean_findings: str = ""
    clean_impression: str = ""
    source_report: str
    mesh_tags: list[str] = Field(default_factory=list)
    image_count: int = 0


def clean_radiology_text(text: str | None) -> str:
    """Normalize whitespace, de-identification artifacts, and stray punctuation."""
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    for pattern in _DEID_PHRASE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])\s*([.;:])", r"\2", cleaned)
    cleaned = re.sub(r"\.\s*\.+", ".", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Remove trailing orphan connectors caused by stripped de-id dates (e.g. "status post XXXX.")
    cleaned = re.sub(r"\s+\b(?:on|at|from|dated|of|in)\s*\.$", ".", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _safe_extract_tar_gz(archive_path: Path, extract_root: Path) -> None:
    """Safely extract .tgz archive preventing path traversal."""
    resolved_root = extract_root.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (resolved_root / member.name).resolve()
            if not str(member_path).startswith(str(resolved_root)):
                raise ValueError(f"Unsafe tar member path detected: {member.name}")
        tar.extractall(path=resolved_root)


def download_openi_reports(
    raw_dir: Path,
    url: str = DEFAULT_OPENI_URL,
    timeout: int = 60,
) -> Path:
    """Download and extract NLMCXR_reports.tgz, returning the directory containing XMLs."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / "NLMCXR_reports.tgz"

    need_download = True
    if archive_path.is_file() and archive_path.stat().st_size > 100_000:
        try:
            with tarfile.open(archive_path, "r:gz") as tar:
                if any(m.name.lower().endswith(".xml") for m in tar.getmembers()):
                    need_download = False
        except (tarfile.TarError, OSError):
            need_download = True

    if need_download:
        tmp_path = archive_path.with_suffix(".tgz.tmp")
        resp = requests.get(
            url,
            stream=True,
            timeout=timeout,
            headers={"User-Agent": "ClaimPreserve-DataPipeline/0.2"},
        )
        resp.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    handle.write(chunk)
        tmp_path.replace(archive_path)

    existing_xmls = list(raw_dir.rglob("*.xml"))
    if not existing_xmls:
        _safe_extract_tar_gz(archive_path, raw_dir)
        existing_xmls = list(raw_dir.rglob("*.xml"))

    if not existing_xmls:
        raise RuntimeError(f"No XML files found after extracting {archive_path}")

    # Return top directory under raw_dir containing the XMLs
    return existing_xmls[0].parent


def parse_openi_xml_file(xml_path: Path) -> RadiologyReportRecord | None:
    """Parse one OpenI XML file into a RadiologyReportRecord or None if unusable."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    report_id = xml_path.stem
    uid_el = root.find(".//uId")
    patient_uid = (
        uid_el.attrib.get("id", "").strip() if uid_el is not None else ""
    ) or report_id

    sections: dict[str, list[str]] = {
        "INDICATION": [],
        "COMPARISON": [],
        "FINDINGS": [],
        "IMPRESSION": [],
    }
    for abstract_el in root.findall(".//AbstractText"):
        label = (abstract_el.attrib.get("Label") or "").strip().upper()
        text = "".join(abstract_el.itertext()).strip()
        if label in sections and text:
            sections[label].append(text)

    raw_indication = " ".join(sections["INDICATION"]).strip()
    raw_comparison = " ".join(sections["COMPARISON"]).strip()
    raw_findings = " ".join(sections["FINDINGS"]).strip()
    raw_impression = " ".join(sections["IMPRESSION"]).strip()

    clean_indication = clean_radiology_text(raw_indication)
    clean_comparison = clean_radiology_text(raw_comparison)
    clean_findings = clean_radiology_text(raw_findings)
    clean_impression = clean_radiology_text(raw_impression)

    combined_clinical = f"{clean_findings} {clean_impression}".strip()
    alpha_tokens = re.findall(r"[A-Za-z]{2,}", combined_clinical)
    if len(combined_clinical) < 15 or len(alpha_tokens) < 3:
        return None

    if clean_findings and clean_impression:
        source_report = f"FINDINGS: {clean_findings}\nIMPRESSION: {clean_impression}"
    elif clean_findings:
        source_report = f"FINDINGS: {clean_findings}"
    else:
        source_report = f"IMPRESSION: {clean_impression}"

    mesh_tags: list[str] = []
    for major_el in root.findall(".//MeSH/major"):
        tag_text = "".join(major_el.itertext()).strip()
        if tag_text:
            mesh_tags.append(tag_text)

    image_count = len(root.findall(".//parentImage"))

    return RadiologyReportRecord(
        report_id=report_id,
        patient_uid=patient_uid,
        source_dataset="openi_iu_xray",
        indication=clean_indication,
        comparison=clean_comparison,
        raw_findings=raw_findings,
        raw_impression=raw_impression,
        clean_findings=clean_findings,
        clean_impression=clean_impression,
        source_report=source_report,
        mesh_tags=mesh_tags,
        image_count=image_count,
    )


def parse_openi_xml_dir(
    xml_dir: Path,
) -> tuple[list[RadiologyReportRecord], dict[str, Any]]:
    """Parse all XML files in xml_dir and return usable records plus detailed stats."""
    xml_files = sorted(xml_dir.rglob("*.xml"))
    records: list[RadiologyReportRecord] = []
    parse_errors = 0
    excluded_empty_or_short = 0
    has_findings_count = 0
    has_impression_count = 0
    has_both_count = 0

    for xml_path in xml_files:
        try:
            rec = parse_openi_xml_file(xml_path)
        except Exception:  # noqa: BLE001 - capture malformed XML counts accurately
            parse_errors += 1
            continue
        if rec is None:
            excluded_empty_or_short += 1
            continue
        if rec.clean_findings:
            has_findings_count += 1
        if rec.clean_impression:
            has_impression_count += 1
        if rec.clean_findings and rec.clean_impression:
            has_both_count += 1
        records.append(rec)

    stats = {
        "total_xml_files": len(xml_files),
        "parse_errors": parse_errors,
        "excluded_empty_or_short": excluded_empty_or_short,
        "usable_reports": len(records),
        "has_findings_count": has_findings_count,
        "has_impression_count": has_impression_count,
        "has_both_count": has_both_count,
    }
    return records, stats


class MIMICCXRAdapter:
    """Optional adapter for credentialed PhysioNet MIMIC-CXR CSV exports.

    MIMIC-CXR is not bundled or downloaded automatically because PhysioNet
    credentialed access and a Data Use Agreement are required. Users with a
    local preprocessed CSV containing `study_id`, `subject_id`, `findings`,
    and `impression` columns can load records in the same schema.
    """

    REQUIRED_COLUMNS = {"study_id", "subject_id", "findings", "impression"}

    @classmethod
    def load_from_csv(cls, csv_path: Path) -> list[RadiologyReportRecord]:
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"MIMIC-CXR export not found at {csv_path}. "
                "Obtain credentialed access via PhysioNet first."
            )
        records: list[RadiologyReportRecord] = []
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = set(reader.fieldnames or [])
            missing = cls.REQUIRED_COLUMNS - headers
            if missing:
                raise ValueError(
                    f"MIMIC-CXR CSV missing required columns: {sorted(missing)}"
                )
            for row in reader:
                raw_f = (row.get("findings") or "").strip()
                raw_i = (row.get("impression") or "").strip()
                clean_f = clean_radiology_text(raw_f)
                clean_i = clean_radiology_text(raw_i)
                if len(f"{clean_f} {clean_i}".strip()) < 15:
                    continue
                if clean_f and clean_i:
                    src = f"FINDINGS: {clean_f}\nIMPRESSION: {clean_i}"
                elif clean_f:
                    src = f"FINDINGS: {clean_f}"
                else:
                    src = f"IMPRESSION: {clean_i}"
                study_id = str(row["study_id"]).strip()
                subject_id = str(row["subject_id"]).strip()
                digest = hashlib.sha1(study_id.encode("utf-8")).hexdigest()[:8]
                records.append(
                    RadiologyReportRecord(
                        report_id=f"mimic_{study_id}_{digest}",
                        patient_uid=f"mimic_subj_{subject_id}",
                        source_dataset="mimic_cxr",
                        indication=clean_radiology_text(row.get("indication")),
                        comparison=clean_radiology_text(row.get("comparison")),
                        raw_findings=raw_f,
                        raw_impression=raw_i,
                        clean_findings=clean_f,
                        clean_impression=clean_i,
                        source_report=src,
                    )
                )
        return records
