"""Local OCR engine wrapper (RapidOCR PP-OCRv4 primary + optional Tesseract fallback)."""

from __future__ import annotations

import re
import shutil
import statistics
import threading
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.documents.preprocessing import estimate_image_quality, preprocess_for_ocr
from src.documents.schemas import PreprocessingProfile


@dataclass
class OCROutput:
    """Structured single-page OCR prediction with verified line-confidence provenance."""

    text: str
    confidence: float | None
    confidence_source: str
    engine: str
    warnings: list[str] = field(default_factory=list)
    image_quality: dict[str, float] = field(default_factory=dict)
    line_count: int = 0


def _reconstruct_reading_order(ocr_items: list[Any]) -> tuple[str, float | None, list[tuple[str, float]]]:
    """Reconstruct paragraph breaks and multi-column lines from RapidOCR bounding polygons."""
    if not ocr_items:
        return "", None, []

    boxes: list[tuple[float, float, float, float, str, float]] = []
    for entry in ocr_items:
        if not entry or len(entry) < 3:
            continue
        poly, txt, raw_score = entry[0], str(entry[1]).strip(), float(entry[2])
        if not txt or len(poly) < 4:
            continue
        xs = [float(pt[0]) for pt in poly]
        ys = [float(pt[1]) for pt in poly]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        cy = 0.5 * (y0 + y1)
        h = max(1.0, y1 - y0)
        boxes.append((cy, x0, x1, h, txt, max(0.0, min(1.0, raw_score))))

    if not boxes:
        return "", None, []

    median_h = statistics.median([b[3] for b in boxes])
    boxes.sort(key=lambda b: (b[0], b[1]))

    # Group boxes sharing nearly identical vertical center into logical horizontal lines
    lines: list[list[tuple[float, float, float, float, str, float]]] = []
    line_cys: list[float] = []
    for box in boxes:
        cy = box[0]
        if lines and abs(cy - line_cys[-1]) <= max(6.0, 0.55 * median_h):
            lines[-1].append(box)
            line_cys[-1] = sum(b[0] for b in lines[-1]) / len(lines[-1])
        else:
            lines.append([box])
            line_cys.append(cy)

    output_lines: list[str] = []
    scored_lines: list[tuple[str, float]] = []

    prev_cy: float | None = None
    for idx, line_boxes in enumerate(lines):
        line_boxes.sort(key=lambda b: b[1])
        if prev_cy is not None and (line_cys[idx] - prev_cy) > 1.55 * median_h:
            output_lines.append("")

        parts: list[str] = []
        for j, b in enumerate(line_boxes):
            if j > 0:
                gap = b[1] - line_boxes[j - 1][2]
                parts.append("   " if gap > 2.2 * median_h else " ")
            parts.append(b[4])
        line_str = "".join(parts).strip()
        line_str = re.sub(r"(?<=[a-z]{2})\.(?=[A-Z][a-z])", ". ", line_str)

        line_weight = sum(max(1, len(b[4])) for b in line_boxes)
        line_conf = sum(b[5] * max(1, len(b[4])) for b in line_boxes) / max(1, line_weight)

        output_lines.append(line_str)
        scored_lines.append((line_str, line_conf))
        prev_cy = line_cys[idx]

    total_chars = sum(max(1, len(t)) for t, _ in scored_lines)
    weighted_conf = sum(c * max(1, len(t)) for t, c in scored_lines) / max(1, total_chars)
    text = "\n".join(output_lines).strip()
    return text, round(float(weighted_conf), 4), scored_lines


class OCREngineManager:
    """Thread-safe local OCR manager using RapidOCR (PP-OCRv4 ONNX) + optional Tesseract."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rapid_ocr: Any = None

    def _get_rapid_ocr(self) -> Any:
        with self._lock:
            if self._rapid_ocr is None:
                from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

                self._rapid_ocr = RapidOCR()
            return self._rapid_ocr

    @staticmethod
    def has_tesseract_binary() -> bool:
        return shutil.which("tesseract") is not None

    def _recognize_box_chunked(
        self,
        engine: Any,
        img_bgr: np.ndarray,
        poly: np.ndarray,
    ) -> tuple[str, float]:
        """Recognize one detected text region, splitting wide lines cleanly along word gaps."""
        xs = poly[:, 0]
        ys = poly[:, 1]
        img_h, img_w = img_bgr.shape[:2]
        x0 = max(0, int(np.floor(xs.min())) - 4)
        x1 = min(img_w, int(np.ceil(xs.max())) + 4)
        y0 = max(0, int(np.floor(ys.min())) - 3)
        y1 = min(img_h, int(np.ceil(ys.max())) + 3)
        crop = img_bgr[y0:y1, x0:x1]
        if crop.size == 0 or (x1 - x0) < 4 or (y1 - y0) < 4:
            return "", 0.0

        cw = x1 - x0
        ch_h = max(12, y1 - y0)
        max_chunk_w = max(280, min(360, int(ch_h * 7.6)))
        if cw <= max_chunk_w:
            padded_crop = cv2.copyMakeBorder(crop, 2, 2, 8, 8, cv2.BORDER_REPLICATE)
            recs, _ = engine.text_recognizer([padded_crop])
            if not recs:
                return "", 0.0
            return str(recs[0][0]).strip(), max(0.0, min(1.0, float(recs[0][1])))

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        bg_thresh = max(120, min(220, int(np.percentile(gray, 95)) - 25))
        col_has_ink = np.any(gray < bg_thresh, axis=0)
        min_word_gap = max(6, int(ch_h * 0.17))

        chunks: list[np.ndarray] = []
        cur = 0
        while cur < cw:
            if cw - cur <= max_chunk_w:
                seg = crop[:, cur:cw]
                chunks.append(cv2.copyMakeBorder(seg, 2, 2, 8, 8, cv2.BORDER_REPLICATE))
                break
            lo = min(cw - 1, cur + max(60, int(max_chunk_w * 0.25)))
            hi = min(cw - 1, cur + max_chunk_w)

            # Collect contiguous whitespace column runs inside [lo, hi)
            gaps: list[tuple[int, int, int]] = []  # (len, center, run_end)
            in_gap = False
            gap_start = lo
            for col in range(lo, hi):
                if not col_has_ink[col]:
                    if not in_gap:
                        in_gap = True
                        gap_start = col
                elif in_gap:
                    gaps.append((col - gap_start, (gap_start + col) // 2, col))
                    in_gap = False
            if in_gap:
                gaps.append((hi - gap_start, (gap_start + hi) // 2, hi))

            qualifying = [g for g in gaps if g[0] >= min_word_gap and g[1] > cur + 20]
            if qualifying:
                # Select the rightmost qualifying word boundary to preserve chunk length cleanly
                best_split = qualifying[-1][1]
            else:
                wider_fallback = [g for g in gaps if g[0] >= 4 and g[1] > cur + 20]
                if wider_fallback:
                    best_split = max(wider_fallback, key=lambda g: (g[0], g[1]))[1]
                else:
                    best_split = min(cw, cur + int(max_chunk_w * 0.90))

            seg = crop[:, cur:best_split]
            chunks.append(cv2.copyMakeBorder(seg, 2, 2, 8, 8, cv2.BORDER_REPLICATE))
            cur = best_split

        recs, _ = engine.text_recognizer(chunks)
        texts: list[str] = []
        weighted_sum = 0.0
        total_chars = 0
        for rec in recs or []:
            t = str(rec[0]).strip()
            s = max(0.0, min(1.0, float(rec[1])))
            if t:
                texts.append(t)
                w = len(t)
                weighted_sum += s * w
                total_chars += w
        if not texts:
            return "", 0.0
        return " ".join(texts), weighted_sum / max(1, total_chars)

    def _run_rapid_once(self, img_bgr: np.ndarray) -> tuple[str, float | None, list[tuple[str, float]]]:
        engine = self._get_rapid_ocr()
        with self._lock:
            dt_boxes, _ = engine.text_detector(img_bgr)
            if dt_boxes is None or len(dt_boxes) == 0:
                return "", None, []
            items: list[Any] = []
            for poly in dt_boxes:
                txt, score = self._recognize_box_chunked(engine, img_bgr, poly)
                if txt and re.search(r"[A-Za-z0-9]", txt):
                    items.append([poly.tolist(), txt, score])
        if not items:
            return "", None, []
        return _reconstruct_reading_order(items)

    def _run_tesseract_once(self, img_bgr: np.ndarray) -> tuple[str, float | None]:
        if not self.has_tesseract_binary():
            return "", None
        try:
            import pytesseract  # noqa: PLC0415
            from PIL import Image  # noqa: PLC0415

            rgb = img_bgr[:, :, ::-1]
            pil_img = Image.fromarray(rgb)
            data = pytesseract.image_to_data(
                pil_img, output_type=pytesseract.Output.DICT, config="--psm 6"
            )
            words: list[str] = []
            confs: list[float] = []
            prev_block_par_line: tuple[int, int, int] | None = None
            lines_out: list[str] = []
            curr_line: list[str] = []

            n = len(data.get("text", []))
            for i in range(n):
                w = str(data["text"][i]).strip()
                c_raw = float(data["conf"][i])
                key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
                if w and c_raw >= 0:
                    if prev_block_par_line is not None and key != prev_block_par_line:
                        lines_out.append(" ".join(curr_line))
                        curr_line = []
                    curr_line.append(w)
                    words.append(w)
                    confs.append(c_raw / 100.0)
                    prev_block_par_line = key
            if curr_line:
                lines_out.append(" ".join(curr_line))

            text = "\n".join(lines_out).strip()
            mean_c = round(sum(confs) / len(confs), 4) if confs else None
            return text, mean_c
        except Exception:  # noqa: BLE001
            return "", None

    def run_ocr(
        self,
        raw_bgr: np.ndarray,
        profile: PreprocessingProfile = "standard",
        allow_fallback: bool = True,
    ) -> OCROutput:
        """Preprocess image, run PP-OCRv4, apply fallback if sparse/low-confidence, and return stats."""
        img_qual = estimate_image_quality(raw_bgr)
        warnings: list[str] = []

        if img_qual["foreground_ratio"] < 0.0015 and img_qual["contrast_std"] < 4.0:
            return OCROutput(
                text="",
                confidence=0.0,
                confidence_source="blank_image_variance_check",
                engine="none",
                warnings=["Page appears blank or lacks visible text contrast."],
                image_quality=img_qual,
                line_count=0,
            )

        if img_qual["blur_laplacian_var"] < 45.0:
            warnings.append(
                f"Low image sharpness detected (Laplacian variance={img_qual['blur_laplacian_var']:.1f})."
            )
        if img_qual["width"] < 900.0:
            warnings.append(
                f"Low source image resolution ({int(img_qual['width'])}x{int(img_qual['height'])} px); upscaled before OCR."
            )

        effective_profile: PreprocessingProfile = (
            "standard" if profile == "high_dpi_400" else profile
        )
        proc_bgr, prep_notes = preprocess_for_ocr(raw_bgr, profile=effective_profile)

        text, conf, scored_lines = self._run_rapid_once(proc_bgr)
        used_engine = "rapidocr_ppocr"
        conf_source = "rapidocr_line_weighted_mean"

        # Automatic fallback to adaptive_threshold (+ optional Tesseract if installed) when confidence or text is weak
        needs_fallback = allow_fallback and (
            conf is None or conf < 0.78 or len(text.strip()) < 80
        )
        if needs_fallback and effective_profile != "adaptive_threshold":
            alt_bgr, _ = preprocess_for_ocr(raw_bgr, profile="adaptive_threshold")
            alt_text, alt_conf, alt_lines = self._run_rapid_once(alt_bgr)
            alt_score = (alt_conf or 0.0) + (0.05 if len(alt_text) > len(text) + 30 else 0.0)
            base_score = (conf or 0.0)
            if len(alt_text.strip()) >= len(text.strip()) and alt_score > base_score:
                text, conf, scored_lines = alt_text, alt_conf, alt_lines
                used_engine = "rapidocr_ppocr_adaptive_fallback"

        if (
            allow_fallback
            and self.has_tesseract_binary()
            and (conf is None or conf < 0.72 or len(text.strip()) < 50)
        ):
            tess_text, tess_conf = self._run_tesseract_once(proc_bgr)
            if tess_text and (
                (tess_conf or 0.0) > (conf or 0.0) + 0.05
                or (len(text.strip()) < 40 and len(tess_text) > len(text))
            ):
                text, conf = tess_text, tess_conf
                used_engine = "tesseract_ocr_fallback"
                conf_source = "tesseract_word_mean"
                scored_lines = [(ln, conf or 0.0) for ln in text.splitlines() if ln.strip()]

        # Inspect line scores for suspected handwritten notes inside body vs signature block
        sig_cues = ("signed", "m.d", "md", "medical director", "signature", "radiologist", "dictated", "d.o")
        low_body_lines = 0
        low_sig_lines = 0
        filtered_scored: list[tuple[str, float]] = []
        keep_lines: list[str] = []
        raw_lines = text.splitlines()
        line_conf_map = {ln_t: lc for ln_t, lc in scored_lines}

        for idx_l, raw_ln in enumerate(raw_lines):
            stripped = raw_ln.strip()
            if not stripped:
                keep_lines.append("")
                continue
            lc = line_conf_map.get(stripped, conf or 1.0)
            next_window = " ".join(raw_lines[idx_l + 1 : idx_l + 3]).lower()
            is_short_scribble_before_sig = (
                lc < 0.50
                and len(stripped.split()) <= 2
                and len(stripped) <= 10
                and any(cue in next_window for cue in sig_cues)
            )
            if is_short_scribble_before_sig:
                low_sig_lines += 1
                continue
            if lc < 0.65:
                low_lower = stripped.lower()
                if any(cue in low_lower for cue in sig_cues) or len(stripped) <= 8:
                    low_sig_lines += 1
                else:
                    low_body_lines += 1
            keep_lines.append(raw_ln)
            filtered_scored.append((stripped, lc))

        text = "\n".join(keep_lines).strip()
        scored_lines = filtered_scored

        if low_body_lines >= 2:
            warnings.append(
                f"Suspected handwritten or severely degraded lines detected ({low_body_lines} line(s) < 0.65 OCR confidence); manual verification required."
            )
        elif low_sig_lines >= 1:
            warnings.append(
                "Detected handwritten signature or short stamp glyph near sign-off; isolated from clinical sections."
            )

        if any("deskewed" in n for n in prep_notes):
            deskew_note = next(n for n in prep_notes if n.startswith("deskewed"))
            warnings.append(f"Applied automatic orientation correction ({deskew_note}).")

        return OCROutput(
            text=text,
            confidence=conf if conf is not None else 0.0,
            confidence_source=conf_source,
            engine=used_engine,
            warnings=warnings,
            image_quality=img_qual,
            line_count=len(scored_lines),
        )
