"""OpenCV image preprocessing and quality diagnostics for medical scans and photos."""

from __future__ import annotations

import cv2
import numpy as np

from src.documents.schemas import PreprocessingProfile


def estimate_image_quality(image: np.ndarray) -> dict[str, float]:
    """Compute resolution, blur variance, contrast, brightness, and ink-density telemetry."""
    if image.ndim == 3:
        if image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    h, w = gray.shape[:2]
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_std = float(np.std(gray))
    brightness_mean = float(np.mean(gray))
    # Fraction of darker pixels relative to page background
    foreground_ratio = float(np.mean(gray < 210))
    return {
        "width": float(w),
        "height": float(h),
        "blur_laplacian_var": round(lap_var, 2),
        "contrast_std": round(contrast_std, 2),
        "brightness_mean": round(brightness_mean, 2),
        "foreground_ratio": round(foreground_ratio, 4),
    }


def _to_white_backed_bgr(image: np.ndarray) -> np.ndarray:
    """Ensure image is 3-channel BGR with transparent RGBA pixels composited onto white."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        rgb = image[:, :, :3].astype(np.float32)
        white = np.full_like(rgb, 255.0)
        blended = (rgb * alpha + white * (1.0 - alpha)).astype(np.uint8)
        return blended
    return image


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate document tilt angle in degrees using foreground connected-text pixels."""
    inverted = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 250:
        return 0.0
    # Subsample deterministically on very large pages
    if len(coords) > 25000:
        step = len(coords) // 25000
        coords = coords[::step]
    rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
    angle = float(rect[-1])
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0
    return angle


def _rotate_white_border(image: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    border_val = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(
        image,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def preprocess_for_ocr(
    image: np.ndarray,
    profile: PreprocessingProfile = "standard",
) -> tuple[np.ndarray, list[str]]:
    """Apply grayscale/upscaling/contrast/deskew/threshold preprocessing for OCR."""
    notes: list[str] = []
    bgr = _to_white_backed_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]
    img_stats = estimate_image_quality(gray)

    # Upscale low-resolution photos or thumbnail scans so small medical font heights reach >= 24px
    if w < 1600 and max(h, w) > 0:
        scale = min(3.0, 1800.0 / float(w))
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        notes.append(f"upscaled_{scale:.2f}x")
    elif max(h, w) > 4200:
        scale = 4200.0 / float(max(h, w))
        gray = cv2.resize(
            gray,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        notes.append("downscaled_to_4200px_max")

    # Apply denoising + CLAHE only when image contrast/brightness/blur warrants enhancement
    # so sharp high-resolution black-on-white scans retain crisp inter-word gaps.
    needs_contrast_boost = (
        profile == "adaptive_threshold"
        or img_stats["brightness_mean"] < 215.0
        or img_stats["contrast_std"] < 15.0
        or img_stats["blur_laplacian_var"] < 85.0
    )
    if needs_contrast_boost:
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=28, sigmaSpace=28)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        notes.append("clahe_denoise")
    else:
        enhanced = gray

    # Conservative deskew only when tilt is genuine (>= 2.2 deg), avoiding spurious sub-degree margin blur
    skew = _estimate_skew_angle(enhanced)
    if 2.2 <= abs(skew) <= 15.0:
        enhanced = _rotate_white_border(enhanced, skew)
        notes.append(f"deskewed_{skew:+.2f}deg")

    if profile == "adaptive_threshold":
        binary = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            14,
        )
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        notes.append("adaptive_threshold")
        out_bgr = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)
        return out_bgr, notes

    out_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    return out_bgr, notes
