"""Build submission-ready report, presentation, figures, and a clean ZIP bundle."""

from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "deliverables"
FIGURES = ROOT / "reports" / "figures"


MOJIBAKE = {
    "â€”": "—",
    "â€“": "–",
    "â†’": "→",
    "âœ“": "✓",
    "â€¢": "•",
    "âš ": "⚠",
    "â€¦": "…",
    "Â°": "°",
    "Â±": "±",
    "â‰¥": "≥",
    "â‰¤": "≤",
    "â†“": "↓",
    "â†‘": "↑",
    "ðŸŽ“": "🎓",
    "ðŸŽ¥": "🎥",
}


def clean_text(value: str) -> str:
    for old, new in MOJIBAKE.items():
        value = value.replace(old, new)
    return value


LATEX_COMMANDS = {
    r"\left": "",
    r"\right": "",
    r"\Delta": "Δ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\ge": "≥",
    r"\le": "≤",
    r"\neq": "≠",
    r"\approx": "≈",
    r"\pm": "±",
    r"\times": "×",
    r"\cdot": "·",
    r"\circ": "°",
    r"\infty": "∞",
    r"\sum": "Σ",
    r"\prod": "Π",
    r"\sqrt": "√",
    r"\frac": " / ",
    r"\quad": " ",
    r"\,": " ",
    r"\;": " ",
    r"\!": "",
    r"\|": "‖",
}


def clean_math(value: str) -> str:
    """Turn common Markdown/LaTeX math markup into readable Unicode text."""
    value = clean_text(value)
    value = value.replace("$$", "").replace("$", "")

    def replace_grouped_command(text: str, command: str, formatter) -> str:
        marker = f"\\{command}"
        result: list[str] = []
        cursor = 0
        while True:
            position = text.find(marker, cursor)
            if position < 0:
                result.append(text[cursor:])
                return "".join(result)
            result.append(text[cursor:position])
            group_start = position + len(marker)
            while group_start < len(text) and text[group_start].isspace():
                group_start += 1
            if group_start >= len(text) or text[group_start] != "{":
                result.append(marker)
                cursor = group_start
                continue

            def read_group(start: int) -> tuple[str, int] | None:
                depth = 0
                for end in range(start, len(text)):
                    if text[end] == "{":
                        depth += 1
                    elif text[end] == "}":
                        depth -= 1
                        if depth == 0:
                            return text[start + 1 : end], end + 1
                return None

            first = read_group(group_start)
            if first is None:
                result.append(marker)
                cursor = group_start
                continue
            second_start = first[1]
            while second_start < len(text) and text[second_start].isspace():
                second_start += 1
            second = read_group(second_start) if second_start < len(text) and text[second_start] == "{" else None
            if command == "frac" and second is not None:
                result.append(formatter(first[0], second[0]))
                cursor = second[1]
            else:
                result.append(formatter(first[0]))
                cursor = first[1]

    # Formatting commands wrap their contents in braces; the visual result only
    # needs the contents when the DOCX is not being rendered by a TeX engine.
    for command in ("mathbf", "mathrm", "mathit", "operatorname", "text", "textbf"):
        pattern = rf"\\{command}\{{([^{{}}]*)\}}"
        value = re.sub(pattern, r"\1", value)

    value = replace_grouped_command(value, "frac", lambda numerator, denominator: f"({numerator})/({denominator})")
    value = replace_grouped_command(value, "sqrt", lambda radicand: f"√({radicand})")

    value = re.sub(r"\\begin\{[^}]+\}|\\end\{[^}]+\}", "", value)
    value = value.replace(r"\\", "; ")
    for command, replacement in LATEX_COMMANDS.items():
        value = value.replace(command, replacement)

    # Make grouped subscripts/superscripts readable without leaving TeX syntax.
    value = re.sub(r"([A-Za-z0-9)])_\{([^{}]+)\}", r"\1_(\2)", value)
    value = re.sub(r"([A-Za-z0-9)])\^\{([^{}]+)\}", r"\1^(\2)", value)
    value = re.sub(r"\\([{}%_#&])", r"\1", value)
    value = value.replace("&", " ")
    value = re.sub(r"[{}]", "", value)
    value = value.replace("\\", "")
    return re.sub(r"\s{2,}", " ", value).strip()


def clean_docx_text(value: str) -> str:
    """Remove Markdown markers and expose math as normal document text."""
    value = re.sub(r"\*\*(.*?)\*\*", r"\1", value)
    value = re.sub(r"(?<!\*)\*(?!\s)(.*?)(?<!\s)\*(?!\*)", r"\1", value)
    return clean_math(value)


def inline_html(value: str) -> str:
    value = clean_text(value)
    value = html.escape(value, quote=False)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    value = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", value)
    value = re.sub(r"\*(.+?)\*", r"<i>\1</i>", value)
    return value


def is_table_separator(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    index = start
    while index < len(lines) and lines[index].strip().startswith("|"):
        line = lines[index].strip()
        if not is_table_separator(line):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
        index += 1
    return rows, index


def report_story() -> list[object]:
    source = (ROOT / "docs" / "Project_Report.md").read_text(encoding="utf-8")
    lines = source.splitlines()
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=23,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17324D"),
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportH1",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#17324D"),
            spaceBefore=12,
            spaceAfter=7,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportH2",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#245C7A"),
            spaceBefore=9,
            spaceAfter=5,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportH3",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            textColor=colors.HexColor("#245C7A"),
            spaceBefore=7,
            spaceAfter=4,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=12.3,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBullet",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.1,
            leading=12,
            leftIndent=15,
            firstLineIndent=-9,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportCaption",
            parent=styles["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8.2,
            leading=10,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#536274"),
            spaceAfter=8,
        )
    )

    story: list[object] = []
    title_done = False
    in_code = False
    code_lines: list[str] = []
    index = 0
    while index < len(lines):
        raw = lines[index]
        line = raw.strip()
        if line.startswith("```"):
            if in_code:
                story.append(Preformatted(clean_text("\n".join(code_lines)), styles["Code"]))
                story.append(Spacer(1, 5))
                in_code = False
                code_lines = []
            else:
                in_code = True
            index += 1
            continue
        if in_code:
            code_lines.append(raw)
            index += 1
            continue
        if not line or line == "---":
            index += 1
            continue
        if line.startswith("|"):
            rows, index = parse_table(lines, index)
            if rows:
                data = [[Paragraph(inline_html(cell), styles["ReportBody"]) for cell in row] for row in rows]
                table = Table(data, repeatRows=1, hAlign="LEFT")
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCEAF2")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#17324D")),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C7D1")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 5),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.extend([Spacer(1, 3), table, Spacer(1, 7)])
            continue
        heading = re.match(r"^(#{1,4})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            heading_text = clean_text(heading.group(2))
            if level == 1 and not title_done:
                story.append(Paragraph(inline_html(heading_text), styles["ReportTitle"]))
                title_done = True
            else:
                style_name = {2: "ReportH1", 3: "ReportH2", 4: "ReportH3"}.get(level, "ReportH3")
                story.append(Paragraph(inline_html(heading_text), styles[style_name]))
            index += 1
            continue
        if re.match(r"^\d+\.\s+", line):
            text = re.sub(r"^\d+\.\s+", "", line)
            story.append(Paragraph(f"<b>{line.split('.', 1)[0]}.</b> {inline_html(text)}", styles["ReportBullet"]))
            index += 1
            continue
        if line.startswith("-") or line.startswith("*"):
            text = re.sub(r"^[-*]\s+", "", line)
            story.append(Paragraph(f"- {inline_html(text)}", styles["ReportBullet"]))
            index += 1
            continue
        story.append(Paragraph(inline_html(line), styles["ReportBody"]))
        index += 1

    figure_titles = [
        ("confusion_matrix.png", "Confusion matrix heatmap"),
        ("roc_pr_curve.png", "ROC and precision-recall curves"),
        ("feature_importance.png", "Feature importance ranking"),
        ("model_comparison.png", "Candidate model comparison"),
    ]
    story.append(PageBreak())
    story.append(Paragraph("Evaluation figures", styles["ReportH1"]))
    for filename, caption in figure_titles:
        path = FIGURES / filename
        if path.exists():
            image = Image(str(path), width=6.7 * inch, height=4.25 * inch)
            image.hAlign = "CENTER"
            story.extend([image, Paragraph(caption, styles["ReportCaption"])])
    return story


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    run._r.addnext(field)


def add_docx_table(document: Document, rows: list[list[str]]) -> None:
    table = document.add_table(rows=len(rows), cols=max(len(row) for row in rows))
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = clean_docx_text(value)
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(8.5)
            if r == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "DCEAF2")
                cell._tc.get_or_add_tcPr().append(shading)
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.bold = True


def build_docx(path: Path) -> None:
    source = (ROOT / "docs" / "Project_Report.md").read_text(encoding="utf-8")
    lines = source.splitlines()
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    for style_name in ["Normal", "Body Text"]:
        style = document.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(10.5)
    for style_name, size, color in [("Title", 19, "17324D"), ("Heading 1", 15, "17324D"), ("Heading 2", 12, "245C7A"), ("Heading 3", 10.5, "245C7A")]:
        style = document.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = True
    code_style = document.styles.add_style("CodeBlock", WD_STYLE_TYPE.PARAGRAPH)
    code_style.font.name = "Courier New"
    code_style.font.size = Pt(8)
    code_style.paragraph_format.left_indent = Inches(0.25)
    code_style.paragraph_format.space_after = Pt(5)
    footer = section.footer.paragraphs[0]
    footer.text = "AI2002 | AI-Based Student Attentiveness Detection System | Fall 2026"
    add_page_number(footer)

    in_code = False
    code_lines: list[str] = []
    title_done = False
    index = 0
    while index < len(lines):
        raw = lines[index]
        line = raw.strip()
        if line.startswith("```"):
            if in_code:
                paragraph = document.add_paragraph(style="CodeBlock")
                paragraph.add_run(clean_text("\n".join(code_lines)))
                in_code = False
                code_lines = []
            else:
                in_code = True
            index += 1
            continue
        if in_code:
            code_lines.append(raw)
            index += 1
            continue
        if not line or line == "---":
            index += 1
            continue
        if line.startswith("|"):
            rows, index = parse_table(lines, index)
            if rows:
                add_docx_table(document, rows)
                document.add_paragraph()
            continue
        heading = re.match(r"^(#{1,4})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            text = clean_docx_text(heading.group(2))
            if level == 1 and not title_done:
                document.add_heading(text, level=0)
                title_done = True
            else:
                document.add_heading(text, level=min(3, max(1, level - 1)))
            index += 1
            continue
        standalone_bold_heading = re.fullmatch(r"\*\*(.+?)\*\*", line)
        if standalone_bold_heading:
            document.add_heading(clean_docx_text(standalone_bold_heading.group(1)), level=2)
            index += 1
            continue
        if line.startswith("-") or line.startswith("*"):
            text = re.sub(r"^[-*]\s+", "", line)
            document.add_paragraph(clean_docx_text(text), style="List Bullet")
            index += 1
            continue
        if re.match(r"^\d+\.\s+", line):
            text = re.sub(r"^\d+\.\s+", "", line)
            document.add_paragraph(clean_docx_text(text), style="List Number")
            index += 1
            continue
        document.add_paragraph(clean_docx_text(line))
        index += 1

    document.add_heading("Evaluation figures", level=1)
    for filename, caption in [
        ("confusion_matrix.png", "Confusion matrix heatmap"),
        ("roc_pr_curve.png", "ROC and precision-recall curves"),
        ("feature_importance.png", "Feature importance ranking"),
        ("model_comparison.png", "Candidate model comparison"),
    ]:
        figure = FIGURES / filename
        if figure.exists():
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.add_run().add_picture(str(figure), width=Inches(6.4))
            caption_paragraph = document.add_paragraph(clean_text(caption))
            caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.save(path)


def parse_slides() -> list[tuple[str, list[str]]]:
    source = (ROOT / "docs" / "Presentation_Slides.md").read_text(encoding="utf-8")
    slides: list[tuple[str, list[str]]] = []
    current_title: str | None = None
    current_lines: list[str] = []
    for raw in source.splitlines():
        line = raw.strip()
        match = re.match(r"^###\s+Slide\s+(\d+):\s*(.*)$", line)
        if match:
            if current_title is not None:
                slides.append((current_title, current_lines))
            current_title = clean_text(match.group(2))
            current_lines = []
            continue
        if current_title is None or not line or line == "---":
            continue
        if line.startswith("**") and line.endswith("**"):
            line = line[2:-2]
        current_lines.append(clean_text(line))
    if current_title is not None:
        slides.append((current_title, current_lines))
    return slides


def draw_wrapped(c: canvas.Canvas, text: str, x: float, y: float, width: float, style: ParagraphStyle) -> float:
    paragraph = Paragraph(inline_html(text), style)
    _, height = paragraph.wrap(width, 1000)
    paragraph.drawOn(c, x, y - height)
    return y - height


def build_slides_pdf(path: Path) -> None:
    slides = parse_slides()
    page_w, page_h = 960, 540
    c = canvas.Canvas(str(path), pagesize=(page_w, page_h))
    title_style = ParagraphStyle("slide_title", fontName="Helvetica-Bold", fontSize=27, leading=31, textColor=colors.white)
    body_style = ParagraphStyle("slide_body", fontName="Helvetica", fontSize=15, leading=20, textColor=colors.HexColor("#E7F2F7"), spaceAfter=6)
    cover_style = ParagraphStyle("cover", fontName="Helvetica-Bold", fontSize=36, leading=42, textColor=colors.white, alignment=TA_LEFT)
    for slide_number, (title, lines) in enumerate(slides, start=1):
        c.setFillColor(colors.HexColor("#0B1F33"))
        c.rect(0, 0, page_w, page_h, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#27B4D6"))
        c.rect(0, page_h - 8, page_w, 8, fill=1, stroke=0)
        if slide_number == 1:
            logo = ROOT / "cm-logo.png"
            if logo.exists():
                c.drawImage(str(logo), 690, 300, width=180, height=180, preserveAspectRatio=True, mask="auto")
            y = 380
            y = draw_wrapped(c, "AI-Based Student Attentiveness Detection System", 60, y, 580, cover_style)
            c.setFillColor(colors.HexColor("#8ED6E6"))
            c.setFont("Helvetica", 15)
            c.drawString(64, y - 30, "AI2002 Artificial Intelligence | Fall 2026")
            c.drawString(64, y - 54, "Path A - Software-Based Project")
        else:
            c.setFillColor(colors.HexColor("#8ED6E6"))
            c.setFont("Helvetica-Bold", 10)
            c.drawString(58, 494, f"AI2002 / PATH A / {slide_number:02d}")
            draw_wrapped(c, title, 58, 463, 820, title_style)
            y = 405
            chart = None
            if slide_number == 8:
                chart = FIGURES / "model_comparison.png"
            elif slide_number == 11:
                chart = FIGURES / "confusion_matrix.png"
            if chart and chart.exists():
                c.drawImage(str(chart), 565, 95, width=330, height=245, preserveAspectRatio=True, mask="auto")
                text_width = 470
            else:
                text_width = 830
            bullet_count = 0
            for line in lines:
                if line.startswith("- "):
                    line = "• " + line[2:]
                    bullet_count += 1
                if line.startswith("####"):
                    continue
                y = draw_wrapped(c, line, 72, y, text_width, body_style)
                y -= 2
                if y < 72 or bullet_count >= 9:
                    break
            c.setFillColor(colors.HexColor("#7E99A8"))
            c.setFont("Helvetica", 9)
            c.drawString(58, 28, "Observable visual-behavior proxy; not proof of internal attention.")
            c.drawRightString(902, 28, str(slide_number))
        c.showPage()
    c.save()


def collect_bundle_files() -> list[Path]:
    include_roots = [
        "AI_Project_Statement.md",
        "Rubrics_SoftwareCategory.md",
        "README.md",
        "implementation.md",
        "MVP_Agentic_Development_Plan.md",
        "decision or assumption.md",
        "TASK_LEDGER.md",
        "agentic.md",
        ".gitignore",
        "pyproject.toml",
        "requirements.txt",
        "run_project.bat",
        ".streamlit/config.toml",
        "app.py",
        "cm-logo.png",
        "theme.py",
        "workspace_navigation.py",
        "pages",
        "src",
        "scripts",
        "tests",
        "config",
        "data/manifests",
        "data/external/attention_detection_dataset_v3.csv",
        "models/model_metadata.json",
        "models/attentiveness_pipeline.joblib",
        "models/face_landmarker.task",
        "models/hand_landmarker.task",
        "models/efficientdet_lite0.tflite",
        "reports/data_audit.md",
        "reports/metrics/internal_metrics.json",
        "reports/figures",
        "reports/runs/sample_video/manifest.json",
        "reports/runs/sample_video/summary.json",
        "reports/runs/sample_video/predictions.csv",
        "reports/runs/sample_video/window_summary.csv",
        "reports/runs/sample_video/face_summary.csv",
        "docs",
        "deliverables/AI-Based_Student_Attentiveness_Project_Report.pdf",
        "deliverables/AI-Based_Student_Attentiveness_Project_Report.docx",
        "deliverables/AI-Based_Student_Attentiveness_Presentation.pdf",
    ]
    files: list[Path] = []
    for relative in include_roots:
        candidate = ROOT / relative
        if candidate.is_file():
            if candidate.suffix != ".pyc":
                files.append(candidate)
        elif candidate.is_dir():
            files.extend(
                path
                for path in candidate.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix != ".pyc"
            )
    return sorted(set(files))


def build_zip(path: Path) -> None:
    files = collect_bundle_files()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for file in files:
            relative = file.relative_to(ROOT).as_posix()
            archive.write(file, f"Classroom_Attentiveness_AI/{relative}")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report_pdf = OUTPUT / "AI-Based_Student_Attentiveness_Project_Report.pdf"
    report_docx = OUTPUT / "AI-Based_Student_Attentiveness_Project_Report.docx"
    slides_pdf = OUTPUT / "AI-Based_Student_Attentiveness_Presentation.pdf"
    bundle_zip = OUTPUT / "Classroom_Attentiveness_AI_Submission.zip"
    SimpleDocTemplate(
        str(report_pdf),
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="AI-Based Student Attentiveness Detection System",
        author="AI2002 Project Group",
    ).build(report_story())
    build_docx(report_docx)
    build_slides_pdf(slides_pdf)
    build_zip(bundle_zip)
    print(report_pdf)
    print(report_docx)
    print(slides_pdf)
    print(bundle_zip)


if __name__ == "__main__":
    main()
