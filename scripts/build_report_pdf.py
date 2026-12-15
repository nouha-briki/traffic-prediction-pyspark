"""Génère le PDF de remise à partir de reports/rapport.md."""
from __future__ import annotations

import re
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "rapport.md"
OUTPUT = ROOT / "reports" / "rapport.pdf"


def inline(text: str) -> str:
    """Convertit le gras et le code Markdown en balises ReportLab sûres."""
    value = escape(text)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    return re.sub(r"`(.+?)`", r'<font name="Courier">\1</font>', value)


def table_from(lines: list[str], style: ParagraphStyle) -> Table:
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        rows.append([Paragraph(inline(cell), style) for cell in cells])
    widths = [16.5 * cm / len(rows[0])] * len(rows[0])
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B7C9D6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F6F9FB")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


class NumberedCanvas(canvas.Canvas):
    """Ajoute un pied de page discret à toutes les pages du rapport."""
    def __init__(self, *args, **kwargs):
        canvas.Canvas.__init__(self, *args, **kwargs)
        self.pages = []

    def showPage(self):
        self.pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        page_count = len(self.pages)
        for state in self.pages:
            self.__dict__.update(state)
            if self._pageNumber > 1:
                self.setStrokeColor(colors.HexColor("#B7C9D6"))
                self.line(2 * cm, 1.25 * cm, 19 * cm, 1.25 * cm)
                self.setFillColor(colors.HexColor("#566573"))
                self.setFont("Helvetica", 8)
                self.drawString(2 * cm, 0.85 * cm, "Projet Big Data — Prédiction du trafic urbain")
                self.drawRightString(19 * cm, 0.85 * cm, f"Page {self._pageNumber} / {page_count}")
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)


def read_source() -> tuple[dict[str, str], list[str]]:
    """Lit un en-tête YAML minimal, utilisé pour la page de garde."""
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    metadata: dict[str, str] = {}
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                for item in lines[1:index]:
                    if ":" in item:
                        key, value = item.split(":", 1)
                        metadata[key.strip()] = value.strip()
                return metadata, lines[index + 1:]
    return metadata, lines


def build() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Rapport Markdown introuvable : {SOURCE}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    font_path = Path(r"C:\Windows\Fonts\arial.ttf")
    bold_font_path = Path(r"C:\Windows\Fonts\arialbd.ttf")
    if font_path.exists() and bold_font_path.exists():
        pdfmetrics.registerFont(TTFont("ReportArial", str(font_path)))
        pdfmetrics.registerFont(TTFont("ReportArial-Bold", str(bold_font_path)))
        pdfmetrics.registerFontFamily("ReportArial", normal="ReportArial", bold="ReportArial-Bold")
        font_name = "ReportArial"
    else:
        font_name = "Helvetica"
    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], fontName=font_name, alignment=TA_CENTER, textColor=colors.HexColor("#1F4E78"), spaceAfter=18)
    h1 = ParagraphStyle("ReportH1", parent=styles["Heading1"], fontName=font_name, textColor=colors.HexColor("#1F4E78"), spaceBefore=14, spaceAfter=8)
    h2 = ParagraphStyle("ReportH2", parent=styles["Heading2"], fontName=font_name, textColor=colors.HexColor("#2F75B5"), spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("ReportBody", parent=styles["BodyText"], fontName=font_name, fontSize=9.2, leading=13, spaceAfter=6)
    cell = ParagraphStyle("ReportCell", parent=body, fontSize=7.3, leading=9)
    code = ParagraphStyle("ReportCode", parent=styles["Code"], fontSize=7.2, leading=9)

    metadata, source_lines = read_source()
    cover_subtitle = ParagraphStyle("CoverSubtitle", parent=body, fontName=font_name, alignment=TA_CENTER, fontSize=14, leading=20, textColor=colors.HexColor("#2F75B5"))
    cover_text = ParagraphStyle("CoverText", parent=body, fontName=font_name, alignment=TA_CENTER, fontSize=11, leading=18)
    story = [
        Spacer(1, 4.2 * cm),
        Paragraph(inline(metadata.get("institution", "Projet académique")), cover_text),
        Spacer(1, 0.9 * cm),
        Paragraph(inline(metadata.get("course", "Matière : Big Data")), cover_subtitle),
        Spacer(1, 1.7 * cm),
        Paragraph(inline(metadata.get("title", "Prédiction du trafic urbain avec PySpark")), title),
        Spacer(1, 0.5 * cm),
        Paragraph(inline(metadata.get("subtitle", "Traitement batch, apprentissage automatique et streaming")), cover_subtitle),
        Spacer(1, 2.4 * cm),
        Paragraph(inline(metadata.get("authors", "Réalisé par : Nouha Briki et Nouha Benkhelil")), cover_text),
        Spacer(1, 0.25 * cm),
        Paragraph(inline(metadata.get("academic_year", "Année universitaire 2026–2027")), cover_text),
        Spacer(1, 0.25 * cm),
        Paragraph(inline(metadata.get("date", "Date de remise : 16 décembre 2026")), cover_text),
        PageBreak(),
    ]
    paragraph, table_lines, code_lines = [], [], []
    in_code = False

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            story.append(Paragraph(inline(" ".join(paragraph)), body))
            paragraph = []

    def flush_table() -> None:
        nonlocal table_lines
        if table_lines:
            story.extend([table_from(table_lines, cell), Spacer(1, 7)])
            table_lines = []

    for raw in source_lines:
        line = raw.strip()
        if line.startswith("```"):
            flush_paragraph(); flush_table()
            if in_code:
                story.extend([Preformatted("\n".join(code_lines), code), Spacer(1, 7)])
                code_lines = []
            in_code = not in_code
            continue
        if in_code:
            code_lines.append(raw)
            continue
        if line.startswith("|"):
            flush_paragraph(); table_lines.append(line)
            continue
        flush_table()
        if not line:
            flush_paragraph()
            continue
        if line.startswith("# "):
            flush_paragraph(); story.append(Paragraph(inline(line[2:]), title))
        elif line.startswith("## "):
            flush_paragraph(); story.append(Paragraph(inline(line[3:]), h1))
        elif line.startswith("### "):
            flush_paragraph(); story.append(Paragraph(inline(line[4:]), h2))
        elif line.startswith("- "):
            flush_paragraph(); story.append(Paragraph("• " + inline(line[2:]), body))
        else:
            paragraph.append(line.replace("  ", " "))
    flush_paragraph(); flush_table()
    SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                      title="Prédiction du trafic urbain avec PySpark").build(story, canvasmaker=NumberedCanvas)


if __name__ == "__main__":
    build()
