"""Image OCR extraction with Pillow + NumPy preprocessing and Tesseract."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytesseract
from PIL import Image, ImageOps, ImageSequence

from app.models.schemas import ExtractedSegment, ExtractionResult

logger = logging.getLogger(__name__)


def _otsu_threshold(gray_array: np.ndarray) -> np.ndarray:
    """Compute Otsu binary threshold (0/255 uint8) without requiring OpenCV."""
    hist, _ = np.histogram(gray_array.ravel(), bins=256, range=(0, 256))
    total = gray_array.size
    if total == 0:
        return gray_array
    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0
    max_var = -1.0
    threshold = 127
    for t in range(256):
        w_b += int(hist[t])
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += float(t * hist[t])
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        between_var = float(w_b) * float(w_f) * ((m_b - m_f) ** 2)
        if between_var > max_var:
            max_var = between_var
            threshold = t
    return np.where(gray_array > threshold, 255, 0).astype(np.uint8)


def _estimate_skew_angle(gray_image: Image.Image) -> float:
    """Estimate small skew angle (-15..15 deg) via horizontal projection variance."""
    preview = gray_image.copy()
    preview.thumbnail((600, 600), Image.Resampling.BILINEAR)
    arr = np.asarray(preview, dtype=np.uint8)
    binary = (_otsu_threshold(arr) < 128).astype(np.float32)
    if float(binary.mean()) < 0.005 or float(binary.mean()) > 0.95:
        return 0.0

    best_angle = 0.0
    best_score = -1.0
    for angle in np.linspace(-12.0, 12.0, 49):
        rotated = Image.fromarray((binary * 255).astype(np.uint8)).rotate(
            float(angle),
            resample=Image.Resampling.NEAREST,
            fillcolor=0,
        )
        proj = np.asarray(rotated, dtype=np.float32).sum(axis=1)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return best_angle if abs(best_angle) >= 0.75 else 0.0


def preprocess_image_for_ocr(
    image: Image.Image,
    *,
    apply_threshold: bool = False,
    apply_deskew: bool = True,
) -> Image.Image:
    """Preprocess image for Tesseract OCR: EXIF transpose, grayscale, resize, deskew, threshold."""
    img = ImageOps.exif_transpose(image)
    gray = ImageOps.grayscale(img)

    # Upscale smaller images so Tesseract gets crisp glyph edges
    min_dim = min(gray.width, gray.height)
    if 0 < min_dim < 1000:
        scale = min(2.5, 1200.0 / min_dim)
        new_size = (max(1, int(gray.width * scale)), max(1, int(gray.height * scale)))
        gray = gray.resize(new_size, Image.Resampling.LANCZOS)

    gray = ImageOps.autocontrast(gray, cutoff=1)

    if apply_deskew:
        angle = _estimate_skew_angle(gray)
        if angle != 0.0:
            bg_fill = int(np.median(np.asarray(gray, dtype=np.uint8)))
            gray = gray.rotate(
                angle,
                resample=Image.Resampling.BICUBIC,
                expand=True,
                fillcolor=bg_fill,
            )

    if apply_threshold:
        arr = np.asarray(gray, dtype=np.uint8)
        gray = Image.fromarray(_otsu_threshold(arr), mode="L")

    return gray


def _run_tesseract(image: Image.Image, tesseract_cmd: str = "") -> tuple[str, float | None]:
    """Run Tesseract OCR and compute average word confidence."""
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    config = "--psm 6"
    try:
        data = pytesseract.image_to_data(
            image,
            output_type=pytesseract.Output.DICT,
            config=config,
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR executable was not found. Install Tesseract (e.g. 'brew install tesseract') "
            "or set TESSERACT_CMD in .env."
        ) from exc

    text = pytesseract.image_to_string(image, config=config).strip()
    confs = []
    for raw_conf, raw_word in zip(data.get("conf", []), data.get("text", [])):
        if str(raw_word).strip():
            try:
                val = float(raw_conf)
            except (TypeError, ValueError):
                continue
            if val >= 0:
                confs.append(val)
    avg_conf = round(sum(confs) / len(confs), 2) if confs else None
    return text, avg_conf


def ocr_pil_image(
    image: Image.Image,
    *,
    source_filename: str,
    page_number: int = 1,
    preprocess: bool = True,
    tesseract_cmd: str = "",
) -> ExtractedSegment | None:
    """Extract text from a single PIL Image with optional preprocessing and threshold fallback."""
    if preprocess:
        clean_img = preprocess_image_for_ocr(image, apply_threshold=False, apply_deskew=True)
        text, conf = _run_tesseract(clean_img, tesseract_cmd=tesseract_cmd)

        # Retry with Otsu binarization if initial OCR looks weak (helps low-contrast scans)
        if len(text) < 15 or (conf is not None and conf < 65.0):
            thresh_img = preprocess_image_for_ocr(image, apply_threshold=True, apply_deskew=True)
            t_text, t_conf = _run_tesseract(thresh_img, tesseract_cmd=tesseract_cmd)
            if (t_conf or 0.0) > (conf or 0.0) and len(t_text) >= len(text) * 0.8:
                text, conf = t_text, t_conf
            elif len(t_text) > len(text) * 1.3:
                text, conf = t_text, t_conf
    else:
        text, conf = _run_tesseract(image, tesseract_cmd=tesseract_cmd)

    if not text:
        return None

    return ExtractedSegment(
        text=text,
        content_type="ocr_text",
        extraction_method="tesseract_ocr",
        page_number=page_number,
        ocr_status="success",
        ocr_confidence=conf,
        extra_metadata={"source_filename": source_filename},
    )


def extract_image(
    file_path: Path,
    *,
    source_filename: str,
    preprocess: bool = True,
    tesseract_cmd: str = "",
) -> ExtractionResult:
    """Extract OCR text from PNG, JPG/JPEG, or (multi-page) TIFF image files."""
    segments: list[ExtractedSegment] = []
    warnings: list[str] = []
    confidences: list[float] = []

    try:
        with Image.open(file_path) as img:
            frame_count = getattr(img, "n_frames", 1)
            for idx, frame in enumerate(ImageSequence.Iterator(img), start=1):
                segment = ocr_pil_image(
                    frame.copy(),
                    source_filename=source_filename,
                    page_number=idx,
                    preprocess=preprocess,
                    tesseract_cmd=tesseract_cmd,
                )
                if segment:
                    segments.append(segment)
                    if segment.ocr_confidence is not None:
                        confidences.append(segment.ocr_confidence)
                else:
                    warnings.append(f"No readable OCR text found in image page/frame {idx}.")
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Failed to read image '{source_filename}': {exc}") from exc

    ocr_status = "success" if segments else "empty_text"
    avg_conf = round(sum(confidences) / len(confidences), 2) if confidences else None
    logger.info(
        "Image OCR finished for '%s': pages=%d, segments=%d, ocr_status=%s, avg_conf=%s",
        source_filename,
        frame_count,
        len(segments),
        ocr_status,
        avg_conf,
    )
    return ExtractionResult(
        segments=segments,
        summary={
            "pages_processed": frame_count,
            "ocr_status": ocr_status,
            "avg_ocr_confidence": avg_conf,
            "preprocessed": preprocess,
        },
        warnings=warnings,
    )
