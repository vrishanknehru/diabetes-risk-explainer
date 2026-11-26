"""Build deliverables/Diabetes_Risk_Report.docx from docs/02_report.md.

Run from the project root:  python scripts/build_docx.py

Only the markdown that the report uses is understood: headings, paragraphs, lists, pipe tables with
an italic caption line, images with a width, fenced blocks, inline bold/italic/code and
`<!-- pagebreak -->`. The first page (before the first page break) becomes the title page.
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Mm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "docs" / "02_report.md"
TARGET = ROOT / "deliverables" / "Diabetes_Risk_Report.docx"

BODY_FONT = "Times New Roman"
CODE_FONT = "Courier New"
INK = RGBColor(0x00, 0x00, 0x00)
HEADING_INK = RGBColor(0x0F, 0x3D, 0x3E)
HEADER_FILL = "DCE9E7"
CODE_FILL = "F2F2F2"
TEXT_WIDTH = Mm(210) - 2 * Inches(1)
MAX_FIGURE_HEIGHT = Inches(8.2)

INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|(?<![\w*])\*[^*\n]+?\*(?![\w*])|https?://\S+)")
IMAGE = re.compile(r"^!\[(?P<caption>.*)\]\((?P<path>[^)]+)\)(\{width=(?P<width>[\d.]+)\})?$")


# ---------------------------------------------------------------- low-level helpers
def set_font(style, name, size, color=INK, bold=None, italic=None):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.color.rgb = color
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for key in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(key), None)
    for key in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(key), name)


def spacing(style, before, after, line=None, keep_next=None):
    fmt = style.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    if line is not None:
        fmt.line_spacing = line
    if keep_next is not None:
        fmt.keep_with_next = keep_next


def shade(properties, fill):
    element = OxmlElement("w:shd")
    element.set(qn("w:val"), "clear")
    element.set(qn("w:color"), "auto")
    element.set(qn("w:fill"), fill)
    properties.append(element)


def field_char(kind):
    element = OxmlElement("w:fldChar")
    element.set(qn("w:fldCharType"), kind)
    return element


def instruction(text):
    element = OxmlElement("w:instrText")
    element.set(qn("xml:space"), "preserve")
    element.text = text
    return element


def add_field(paragraph, code, shown):
    paragraph.add_run()._r.append(field_char("begin"))
    paragraph.add_run()._r.append(instruction(code))
    paragraph.add_run()._r.append(field_char("separate"))
    paragraph.add_run(shown)
    paragraph.add_run()._r.append(field_char("end"))


def add_hyperlink(paragraph, url):
    relation = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relation)
    run = paragraph.add_run(url)
    run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x9C)
    run.underline = True
    link.append(run._r)
    paragraph._p.append(link)


def add_inline(paragraph, text, bold=False, italic=False):
    """Add text to a paragraph, turning markdown emphasis, code and links into formatting."""
    for piece in INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            add_inline(paragraph, piece[2:-2], True, italic)
        elif piece.startswith("`") and piece.endswith("`"):
            run = paragraph.add_run(piece[1:-1])
            run.font.name = CODE_FONT
            run.font.size = Pt(10)
            run.bold, run.italic = bold, italic
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            add_inline(paragraph, piece[1:-1], bold, True)
        elif piece.startswith("http"):
            url = piece.rstrip(".,;)")
            add_hyperlink(paragraph, url)
            if piece[len(url):]:
                paragraph.add_run(piece[len(url):])
        else:
            run = paragraph.add_run(piece)
            run.bold, run.italic = bold, italic


# ---------------------------------------------------------------- document setup
def new_document():
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Inches(1))

    styles = document.styles
    set_font(styles["Normal"], BODY_FONT, 12)
    spacing(styles["Normal"], 0, 8, line=1.2)
    for name, size, before, after in (("Heading 1", 18, 0, 14), ("Heading 2", 14, 14, 6),
                                      ("Heading 3", 12, 10, 4)):
        set_font(styles[name], BODY_FONT, size, HEADING_INK, bold=True, italic=False)
        spacing(styles[name], before, after, line=1.1, keep_next=True)
    set_font(styles["Caption"], BODY_FONT, 10.5, INK, bold=True, italic=False)
    spacing(styles["Caption"], 6, 6, line=1.0)
    for name in ("List Bullet", "List Number"):
        set_font(styles[name], BODY_FONT, 12)
        spacing(styles[name], 0, 4, line=1.15)

    for name, size, bold in (("Table Text", 10, False), ("Code Block", 9.5, False),
                             ("Reference", 11, False)):
        style = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = styles["Normal"]
        set_font(style, CODE_FONT if name == "Code Block" else BODY_FONT, size, bold=bold)
        spacing(style, 0, 0 if name != "Reference" else 6, line=1.0)
    reference = styles["Reference"].paragraph_format
    reference.left_indent, reference.first_line_indent = Inches(0.45), Inches(-0.45)

    for level, indent in (("TOC 1", 0), ("TOC 2", 0.3)):
        style = styles.add_style(level, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = styles["Normal"]
        set_font(style, BODY_FONT, 12 if indent == 0 else 11, bold=indent == 0)
        spacing(style, 4 if indent == 0 else 0, 1, line=1.0)
        style.paragraph_format.left_indent = Inches(indent)
        style.paragraph_format.tab_stops.add_tab_stop(Emu(TEXT_WIDTH), alignment=2, leader=1)

    section.different_first_page_header_footer = True
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(footer, " PAGE ", "1")

    # The default python-docx template omits this attribute, which the file format requires.
    zoom = document.settings.element.find(qn("w:zoom"))
    if zoom is not None:
        zoom.set(qn("w:percent"), "100")

    properties = document.core_properties
    properties.title = "Plain-English Diabetes Risk Explainer"
    properties.author = ""
    properties.comments = ""
    return document


def new_numbering(document):
    """Give each numbered list its own counter so that it starts again at 1."""
    numbering = document.part.numbering_part.element
    base = document.styles["List Number"].element.pPr.numPr.numId.val
    abstract = numbering.num_having_numId(base).abstractNumId.val
    number = numbering.add_num(abstract)
    number.add_lvlOverride(ilvl=0).add_startOverride(1)
    return number.numId


# ---------------------------------------------------------------- blocks
def title_page(document, lines):
    texts = [line.strip() for line in lines if line.strip()]
    for index, text in enumerate(texts):
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if text.startswith("# "):
            paragraph.paragraph_format.space_before = Pt(120)
            paragraph.paragraph_format.space_after = Pt(18)
            run = paragraph.add_run(text[2:])
            run.bold, run.font.size, run.font.color.rgb = True, Pt(26), HEADING_INK
        else:
            paragraph.paragraph_format.space_after = Pt(140 if index == 1 else 14)
            add_inline(paragraph, text)
            if index == 1:
                for run in paragraph.runs:
                    run.font.size = Pt(14)


def contents_page(document, headings):
    """A real Word table of contents, pre-filled with headings. Word adds page numbers on update."""
    title = document.add_paragraph()
    title.paragraph_format.page_break_before = True
    run = title.add_run("Contents")
    run.bold, run.font.size, run.font.color.rgb = True, Pt(18), HEADING_INK
    entries = [document.add_paragraph(text, style=f"TOC {level}") for level, text in headings]
    first, last = entries[0]._p, entries[-1]
    opening = []
    for content in (field_char("begin"), instruction(' TOC \\o "1-2" \\h \\z \\u '),
                    field_char("separate")):
        run = OxmlElement("w:r")
        run.append(content)
        opening.append(run)
    for offset, run in enumerate(opening):
        first.insert(1 + offset, run)  # position 0 holds the paragraph properties
    last.add_run()._r.append(field_char("end"))


def column_widths(rows):
    """Share the text width between columns according to how much each one has to hold."""
    columns = len(rows[0])
    longest_word = [max(len(word) for row in rows for word in (row[i].split() or [""]))
                    for i in range(columns)]
    weight = [max(sum(len(row[i]) for row in rows) / len(rows), 4) ** 0.7 for i in range(columns)]
    character = Inches(0.085)
    floor = [min(word + 2, 18) * character for word in longest_word]
    spare = TEXT_WIDTH - sum(floor)
    if spare < 0:
        return [int(TEXT_WIDTH * f / sum(floor)) for f in floor]
    return [int(floor[i] + spare * weight[i] / sum(weight)) for i in range(columns)]


def add_table(document, lines):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    rows = [row for row in rows if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in row)]
    widths = column_widths(rows)
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for column, width in zip(table.columns, widths):
        column.width = Emu(width)
    keep_together = len(rows) <= 16
    for r, (row, values) in enumerate(zip(table.rows, rows)):
        properties = row._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if r == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for c, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Emu(widths[c])
            paragraph = cell.paragraphs[0]
            paragraph.style = document.styles["Table Text"]
            paragraph.paragraph_format.space_before = Pt(2)
            paragraph.paragraph_format.space_after = Pt(2)
            if r < len(rows) - 1 and (keep_together or r == 0):
                paragraph.paragraph_format.keep_with_next = True
            add_inline(paragraph, value, bold=r == 0)
            if len(values) >= 8:  # smaller type, so that long words fit narrow columns
                for run in paragraph.runs:
                    run.font.size = Pt(9)
            if r == 0:
                shade(cell._tc.get_or_add_tcPr(), HEADER_FILL)
    gap = document.add_paragraph(style="Table Text")
    gap.paragraph_format.space_after = Pt(6)


def add_figure(document, match):
    path = (SOURCE.parent / match["path"]).resolve()
    with Image.open(path) as picture:
        ratio = picture.height / picture.width
    width = min(Inches(float(match["width"] or 5.5)), TEXT_WIDTH)
    width = min(width, int(MAX_FIGURE_HEIGHT / ratio))
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.space_after = Pt(0)
    shape = paragraph.add_run().add_picture(str(path), width=Emu(int(width)))
    shape._inline.docPr.set("descr", match["caption"])
    caption = document.add_paragraph(style="Caption")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_inline(caption, match["caption"])


def add_code(document, lines):
    for index, line in enumerate(lines):
        paragraph = document.add_paragraph(style="Code Block")
        shade(paragraph._p.get_or_add_pPr(), CODE_FILL)
        paragraph.paragraph_format.left_indent = Inches(0.15)
        paragraph.paragraph_format.keep_with_next = index < len(lines) - 1
        if index == len(lines) - 1:
            paragraph.paragraph_format.space_after = Pt(8)
        paragraph.add_run(line)


# ---------------------------------------------------------------- parser
def starts_block(line):
    return (not line.strip() or line.startswith(("#", "|", "```", "![", "- ", "<!--", "*Table "))
            or bool(re.match(r"\d+\. ", line)))


def build():
    lines = SOURCE.read_text(encoding="utf-8").split("\n")
    first_break = lines.index("<!-- pagebreak -->")
    document = new_document()
    title_page(document, lines[:first_break])

    body = lines[first_break + 1:]
    headings = [(len(m[1]) - 1, m[2]) for m in (re.match(r"^(###?) (.*)", l) for l in body) if m]
    contents_page(document, headings)

    # A break goes on the heading that follows it. A separate break paragraph can spill
    # onto a page of its own when the page before it is full, leaving that page blank.
    new_page = True  # the text starts on the page after the contents
    in_references = False
    i = 0
    while i < len(body):
        line = body[i]
        heading = re.match(r"^(#{2,4}) (.*)", line)
        if not line.strip():
            i += 1
        elif line.strip() == "<!-- pagebreak -->":
            new_page = True
            i += 1
        elif heading:
            added = document.add_heading(heading[2], level=len(heading[1]) - 1)
            if new_page:
                added.paragraph_format.page_break_before = True
                new_page = False
            in_references = heading[2] == "References"
            i += 1
        elif line.startswith("```"):
            end = next(j for j in range(i + 1, len(body)) if body[j].startswith("```"))
            add_code(document, body[i + 1:end])
            i = end + 1
        elif line.startswith("|"):
            end = i
            while end < len(body) and body[end].startswith("|"):
                end += 1
            add_table(document, body[i:end])
            i = end
        elif line.startswith("*Table "):
            caption = document.add_paragraph(style="Caption")
            caption.paragraph_format.keep_with_next = True
            add_inline(caption, line.strip().strip("*"))
            i += 1
        elif IMAGE.match(line):
            add_figure(document, IMAGE.match(line))
            i += 1
        elif line.startswith("- ") or re.match(r"\d+\. ", line):
            numbered = not line.startswith("- ")
            marker = r"^\d+\. " if numbered else r"^- "
            number_id = new_numbering(document) if numbered else None
            while i < len(body) and re.match(marker, body[i]):
                text = re.sub(marker, "", body[i])
                i += 1
                while i < len(body) and body[i].startswith("  ") and body[i].strip():
                    text += " " + body[i].strip()
                    i += 1
                paragraph = document.add_paragraph(
                    style="List Number" if numbered else "List Bullet")
                if numbered:
                    properties = paragraph._p.get_or_add_pPr().get_or_add_numPr()
                    properties.get_or_add_ilvl().val = 0
                    properties.get_or_add_numId().val = number_id
                add_inline(paragraph, text)
        else:
            text = [line.strip()]
            i += 1
            while i < len(body) and not starts_block(body[i]):
                text.append(body[i].strip())
                i += 1
            text = " ".join(text)
            if in_references:
                add_inline(document.add_paragraph(style="Reference"), text)
            else:
                paragraph = document.add_paragraph()
                paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                add_inline(paragraph, text)

    TARGET.parent.mkdir(exist_ok=True)
    document.save(TARGET)
    print(f"wrote {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
