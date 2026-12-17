"""Generate all synthetic test dataset files specified in Section 9 of the project brief."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

SAMPLE_DIR = Path(__file__).resolve().parent

EQUIPMENT_CSV = """Asset,Model,Max_Temperature_C,Operating_Voltage_V,Inspection_Interval_Days,Service_Contact
Detector,DTR-500,65,24,180,service@example.test
Cooling_Fan,CF-12,50,12,90,maintenance@example.test
Xray_Generator,XG-220,70,230,365,service@example.test
"""

MAINTENANCE_TXT = """NORTHSTAR IMAGING — DEMO EQUIPMENT MANUAL
Document ID: NS-MAN-001 | Revision: 1.2

1. Detector DTR-500
The DTR-500 detector must operate below 65 degrees Celsius. Its nominal supply is 24 V.
Inspect the detector cooling path every 180 days. If temperature exceeds the limit, stop scanning,
allow the unit to cool, and inspect the fan and air inlet before restarting.

2. Alarm reference table
Code | Alarm | Likely cause | Recommended action
E104 | Detector temperature high | Air inlet blocked or fan failure | Stop scan; check fan and clear inlet
E205 | Low detector voltage | Supply interruption or loose connector | Check 24 V supply and connector seating
E310 | Image transfer timeout | Network congestion or disconnected cable | Check network link and retry transfer

3. Safety
Only trained staff may open the equipment enclosure. Disconnect power before servicing internal components.
Do not bypass temperature or voltage alarms.

4. Support
For this fictional demo dataset, contact service@example.test. Do not use this address for real support.
"""

OCR_LABEL_LINES = [
    "CALIBRATION LABEL",
    "Unit: NS-CAL-07",
    "Calibration date: 2026-10-15",
    "Next due: 2027-10-15",
    "Reference value: 12.50 mm",
    "Tolerance: +/- 0.05 mm",
    "Status: PASS",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default(size=size)


def create_csv_and_txt() -> None:
    (SAMPLE_DIR / "equipment_specs.csv").write_text(EQUIPMENT_CSV, encoding="utf-8")
    (SAMPLE_DIR / "maintenance_manual.txt").write_text(MAINTENANCE_TXT, encoding="utf-8")


def create_manual_docx() -> None:
    doc = Document()
    doc.add_heading("NORTHSTAR IMAGING — DEMO EQUIPMENT MANUAL", level=1)
    doc.add_paragraph("Document ID: NS-MAN-001 | Revision: 1.2")

    doc.add_heading("1. Detector DTR-500", level=2)
    doc.add_paragraph(
        "The DTR-500 detector must operate below 65 degrees Celsius. Its nominal supply is 24 V. "
        "Inspect the detector cooling path every 180 days. If temperature exceeds the limit, stop scanning, "
        "allow the unit to cool, and inspect the fan and air inlet before restarting."
    )

    doc.add_heading("2. Alarm reference table", level=2)
    rows = [
        ["Code", "Alarm", "Likely cause", "Recommended action"],
        ["E104", "Detector temperature high", "Air inlet blocked or fan failure", "Stop scan; check fan and clear inlet"],
        ["E205", "Low detector voltage", "Supply interruption or loose connector", "Check 24 V supply and connector seating"],
        ["E310", "Image transfer timeout", "Network congestion or disconnected cable", "Check network link and retry transfer"],
    ]
    table = doc.add_table(rows=len(rows), cols=4)
    table.style = "Table Grid"
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            table.cell(r_idx, c_idx).text = val

    doc.add_heading("3. Safety", level=2)
    doc.add_paragraph(
        "Only trained staff may open the equipment enclosure. Disconnect power before servicing internal components. "
        "Do not bypass temperature or voltage alarms."
    )

    doc.add_heading("4. Support", level=2)
    doc.add_paragraph(
        "For this fictional demo dataset, contact service@example.test. Do not use this address for real support."
    )
    doc.save(str(SAMPLE_DIR / "maintenance_manual.docx"))


def _wrap_table_rows(rows: list[list[str]], styles) -> list[list[Paragraph]]:
    header_style = styles["Normal"].clone("TableHeader")
    header_style.fontName = "Helvetica-Bold"
    header_style.fontSize = 9
    header_style.leading = 11

    body_style = styles["Normal"].clone("TableBody")
    body_style.fontName = "Helvetica"
    body_style.fontSize = 9
    body_style.leading = 11

    wrapped: list[list[Paragraph]] = []
    for r_idx, row in enumerate(rows):
        style = header_style if r_idx == 0 else body_style
        wrapped.append([Paragraph(cell, style) for cell in row])
    return wrapped


def create_manual_pdf() -> None:
    doc = SimpleDocTemplate(str(SAMPLE_DIR / "maintenance_manual.pdf"), pagesize=letter)
    styles = getSampleStyleSheet()
    title_style = styles["Title"].clone("ManualTitle")
    title_style.fontSize = 15
    title_style.leading = 19

    story = [
        Paragraph("<b>NORTHSTAR IMAGING — DEMO EQUIPMENT MANUAL</b>", title_style),
        Paragraph("Document ID: NS-MAN-001 | Revision: 1.2", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("<b>1. Detector DTR-500</b>", styles["Heading2"]),
        Paragraph(
            "The DTR-500 detector must operate below 65 degrees Celsius. Its nominal supply is 24 V. "
            "Inspect the detector cooling path every 180 days. If temperature exceeds the limit, stop scanning, "
            "allow the unit to cool, and inspect the fan and air inlet before restarting.",
            styles["Normal"],
        ),
        Spacer(1, 10),
        Paragraph("<b>2. Alarm reference table</b>", styles["Heading2"]),
    ]
    table_data = [
        ["Code", "Alarm", "Likely cause", "Recommended action"],
        ["E104", "Detector temperature high", "Air inlet blocked or fan failure", "Stop scan; check fan and clear inlet"],
        ["E205", "Low detector voltage", "Supply interruption or loose connector", "Check 24 V supply and connector seating"],
        ["E310", "Image transfer timeout", "Network congestion or disconnected cable", "Check network link and retry transfer"],
    ]
    tbl = Table(_wrap_table_rows(table_data, styles), colWidths=[45, 115, 155, 165])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")),
                ("GRID", (0, 0), (-1, -1), 0.75, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend(
        [
            tbl,
            Spacer(1, 12),
            Paragraph("<b>3. Safety</b>", styles["Heading2"]),
            Paragraph(
                "Only trained staff may open the equipment enclosure. Disconnect power before servicing internal components. "
                "Do not bypass temperature or voltage alarms.",
                styles["Normal"],
            ),
            Spacer(1, 10),
            Paragraph("<b>4. Support</b>", styles["Heading2"]),
            Paragraph(
                "For this fictional demo dataset, contact service@example.test. Do not use this address for real support.",
                styles["Normal"],
            ),
        ]
    )
    doc.build(story)


def create_table_test_pdf() -> None:
    """Two-page PDF matching Section 9D specification."""
    from reportlab.platypus import PageBreak

    doc = SimpleDocTemplate(str(SAMPLE_DIR / "table_test.pdf"), pagesize=letter)
    styles = getSampleStyleSheet()
    title_style = styles["Title"].clone("TableTestTitle")
    title_style.fontSize = 15
    title_style.leading = 19

    header_style = styles["Normal"].clone("BlueTableHeader")
    header_style.fontName = "Helvetica-Bold"
    header_style.fontSize = 10
    header_style.leading = 12
    header_style.textColor = colors.white

    body_style = styles["Normal"].clone("BlueTableBody")
    body_style.fontName = "Helvetica"
    body_style.fontSize = 10
    body_style.leading = 12

    table_data = [
        ["Code", "Alarm", "Cause", "Action"],
        ["E104", "Temperature high", "Blocked inlet/fan issue", "Stop scan; check fan and inlet"],
        ["E205", "Low voltage", "Supply/connector issue", "Check 24 V and connector"],
        ["E310", "Transfer timeout", "Network/cable issue", "Check link and retry"],
    ]
    wrapped_rows = [
        [Paragraph(cell, header_style if r_idx == 0 else body_style) for cell in row]
        for r_idx, row in enumerate(table_data)
    ]
    tbl = Table(wrapped_rows, colWidths=[55, 115, 150, 160])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4F81BD")),
                ("GRID", (0, 0), (-1, -1), 0.75, colors.HexColor("#95B3D7")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#DCE6F1"), colors.white]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story = [
        Paragraph("<b>NORTHSTAR IMAGING — DEMO EQUIPMENT MANUAL</b>", title_style),
        Paragraph("Document ID: NS-MAN-001 | Revision: 1.2", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("<b>1. Detector DTR-500</b>", styles["Heading2"]),
        Paragraph(
            "The DTR-500 detector must operate below 65 degrees Celsius. Its nominal supply is 24 V. "
            "Inspect the detector cooling path every 180 days. If temperature exceeds the limit, stop scanning, "
            "allow the unit to cool, and inspect the fan and air inlet before restarting.",
            styles["Normal"],
        ),
        PageBreak(),
        tbl,
    ]
    doc.build(story)


def create_ocr_images() -> None:
    """Create clean image_ocr_test.png and rotated low-contrast variant image_ocr_rotated.png."""
    img = Image.new("RGB", (900, 520), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(34)
    body_font = _load_font(28)

    y = 45
    for idx, line in enumerate(OCR_LABEL_LINES):
        font = title_font if idx == 0 else body_font
        draw.text((55, y), line, fill=(15, 15, 15), font=font)
        y += 62 if idx == 0 else 56

    clean_path = SAMPLE_DIR / "image_ocr_test.png"
    img.save(str(clean_path))

    # Optional rotated / lower-contrast variant to verify OCR preprocessing robustness
    low_contrast = Image.new("RGB", (900, 520), color=(225, 225, 220))
    draw_lc = ImageDraw.Draw(low_contrast)
    y = 45
    for idx, line in enumerate(OCR_LABEL_LINES):
        font = title_font if idx == 0 else body_font
        draw_lc.text((55, y), line, fill=(75, 75, 75), font=font)
        y += 62 if idx == 0 else 56
    rotated = low_contrast.rotate(4.0, expand=True, fillcolor=(225, 225, 220))
    rotated.save(str(SAMPLE_DIR / "image_ocr_rotated.png"))


def generate_all() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    create_csv_and_txt()
    create_manual_docx()
    create_manual_pdf()
    create_table_test_pdf()
    create_ocr_images()
    print(f"Generated sample test dataset in {SAMPLE_DIR}")


if __name__ == "__main__":
    generate_all()
