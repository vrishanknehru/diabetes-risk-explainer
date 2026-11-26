"""Build deliverables/Diabetes_Risk_PPT.pptx from docs/01_ppt_content.md.

Run from the project root:  python scripts/build_pptx.py

One `## Slide N: Title` section becomes one slide. The layout is chosen from what the section holds
(bullets, numbered steps, table, images, a `>` takeaway); text after `Notes:` goes into the speaker
notes. Font sizes are reduced to fit, and the build stops if something cannot fit.
"""
import re
from pathlib import Path

from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_THEME_COLOR as THEME
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "docs" / "01_ppt_content.md"
TARGET = ROOT / "deliverables" / "Diabetes_Risk_PPT.pptx"

# Theme colours: deep teal leads, orange is the single sharp accent (it matches the figures).
COLOURS = {"dk1": "1F1F1C", "lt1": "FFFFFF", "dk2": "0F3D3E", "lt2": "EEF5F3",
           "accent1": "1B6B68", "accent2": "EB6834", "accent3": "2A78D6", "accent4": "8A8984",
           "accent5": "DCE9E7", "accent6": "FCE5DA", "hlink": "2A78D6", "folHlink": "6B4C9A"}
HEAD_FONT, BODY_FONT = "Cambria", "Calibri"
FONT_DIR = Path("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts")

SLIDE_W, SLIDE_H = 13.333, 7.5
LEFT, WIDTH = 0.6, SLIDE_W - 1.2
TOP, BOTTOM, BOTTOM_WITH_TAKEAWAY = 1.45, 6.95, 6.05
GAP = 0.35
MIN_BODY = 14


# ---------------------------------------------------------------- markdown
def parse():
    slides = []
    chunks = re.split(r"^## Slide \d+: (.*)$", SOURCE.read_text(encoding="utf-8"), flags=re.M)
    for title, body in zip(chunks[1::2], chunks[2::2]):
        content, _, notes = body.partition("\nNotes:\n")
        slide = {"title": title.strip(), "notes": notes.strip(), "kind": "content", "bullets": [],
                 "steps": [], "table": [], "images": [], "takeaway": "", "text": []}
        for line in content.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            marker = re.fullmatch(r"<!-- (\w+) -->", stripped)
            image = re.fullmatch(r"!\[(.*)\]\((.+)\)", stripped)
            if marker:
                slide["kind"] = marker[1]
            elif image:
                slide["images"].append((image[1], (SOURCE.parent / image[2]).resolve()))
            elif stripped.startswith("|"):
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    slide["table"].append(cells)
            elif stripped.startswith("> "):
                slide["takeaway"] = (slide["takeaway"] + " " + stripped[2:]).strip()
            elif stripped.startswith("- "):
                slide["bullets"].append((1 if line.startswith("    ") else 0, stripped[2:]))
            elif re.match(r"\d+\. ", stripped):
                slide["steps"].append(re.sub(r"^\d+\. ", "", stripped))
            else:
                slide["text"].append(stripped)
        slides.append(slide)
    return slides


# ---------------------------------------------------------------- text measurement
_fonts = {}


def text_width(text, size, bold=False, family=BODY_FONT):
    """Width of one line in points, measured with the real Office font when it is installed."""
    file = FONT_DIR / {("Calibri", False): "Calibri.ttf", ("Calibri", True): "Calibrib.ttf",
                       ("Cambria", False): "Cambria.ttc", ("Cambria", True): "Cambriab.ttf"}[
                           (family, bold)]
    if not file.exists():
        return len(text) * size * (0.55 if bold else 0.51)
    if file not in _fonts:
        _fonts[file] = ImageFont.truetype(str(file), 200)
    return _fonts[file].getlength(text) * size / 200


def line_count(text, size, width_in, bold=False, family=BODY_FONT):
    room = width_in * 72 * 0.97
    lines, current = 1, ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if text_width(candidate, size, bold, family) <= room or not current:
            current = candidate
        else:
            lines, current = lines + 1, word
    return lines


def text_height(text, size, width_in, bold=False):
    return line_count(text, size, width_in, bold) * size * 1.2 / 72


def fit(texts_and_boxes, largest, smallest, what, bold=False):
    """Largest size at which every (text, width, height) fits."""
    for size in range(largest, smallest - 1, -1):
        if all(text_height(t, size, w, bold) <= h for t, w, h in texts_and_boxes):
            return size
    raise SystemExit(f"text does not fit: {what}")


# ---------------------------------------------------------------- drawing helpers
def colour(target, theme_colour):
    target.theme_color = theme_colour


def box(slide, x, y, w, h):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.word_wrap = True
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, side, 0)
    return frame


def write(paragraph, text, size, theme_colour=THEME.TEXT_1, bold=False, font=None):
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    if font:
        run.font.name = font
    colour(run.font.color, theme_colour)
    return run


def card(slide, x, y, w, h, fill=THEME.BACKGROUND_2, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE):
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape_type == MSO_SHAPE.ROUNDED_RECTANGLE:
        shape.adjustments[0] = min(0.12 / min(w, h), 0.5)
    shape.fill.solid()
    colour(shape.fill.fore_color, fill)
    shape.line.fill.background()
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)  # drops the default shadow and white text
    return shape


def label(shape, text, size, theme_colour=THEME.TEXT_1, bold=False, align=PP_ALIGN.LEFT,
          margin=0.12):
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = frame.margin_right = Inches(margin)
    frame.margin_top = frame.margin_bottom = Inches(0.03)
    frame.paragraphs[0].alignment = align
    write(frame.paragraphs[0], text, size, theme_colour, bold)


def set_bullet(paragraph, level, size):
    indent = Pt(size * 0.95)
    properties = paragraph._p.get_or_add_pPr()
    properties.set("marL", str(int(indent * (level + 1))))
    properties.set("indent", str(-int(indent)))
    shade = etree.SubElement(properties, qn("a:buClr"))
    etree.SubElement(shade, qn("a:schemeClr")).set("val", "accent2" if level == 0 else "accent1")
    etree.SubElement(properties, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(properties, qn("a:buChar")).set("char", "•" if level == 0 else "–")


def bullet_height(bullets, size, width):
    return sum(text_height(text, size - 2 * level, width - (level + 1) * size * 0.95 / 72)
               + size * 0.55 / 72 for level, text in bullets)


def bullet_list(slide, bullets, x, y, w, h, largest=22, centre=True):
    for size in range(largest, MIN_BODY + 1, -1):
        if bullet_height(bullets, size, w) <= h:
            break
    else:
        raise SystemExit(f"bullets do not fit: {bullets[0][1]}")
    frame = box(slide, x, y, w, h)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE if centre else MSO_ANCHOR.TOP
    for index, (level, text) in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(size * 0.55)
        set_bullet(paragraph, level, size)
        write(paragraph, text, size - 2 * level)


def picture(slide, image, x, y, w, h, border=False):
    """Place a picture centred inside the box, keeping its proportions."""
    description, path = image
    with Image.open(path) as opened:
        ratio = opened.width / opened.height
    width, height = (w, w / ratio) if w / ratio <= h else (h * ratio, h)
    shape = slide.shapes.add_picture(str(path), Inches(x + (w - width) / 2),
                                     Inches(y + (h - height) / 2), Inches(width), Inches(height))
    shape._element.nvPicPr.cNvPr.set("descr", description)
    if border:
        shape.line.width = Pt(0.75)
        colour(shape.line.color, THEME.ACCENT_4)


NUMERIC = re.compile(r"^[\d.,%]+$")


def column_widths(rows, size, width):
    padding = 0.24
    natural = [max(text_width(r[i], size, True) for r in rows) / 72 + padding + 0.05
               for i in range(len(rows[0]))]
    minimum = [max(text_width(word, size, True) for r in rows for word in r[i].split()) / 72
               + padding + 0.05 for i in range(len(rows[0]))]
    if sum(natural) <= width:
        return [n * width / sum(natural) for n in natural]
    spare = width - sum(minimum)
    if spare < 0:
        return None
    wanted = [n - m for n, m in zip(natural, minimum)]
    return [m + spare * s / sum(wanted) for m, s in zip(minimum, wanted)]


def plan_table(rows, width, height, largest=18):
    for size in range(largest, 11, -1):
        widths = column_widths(rows, size, width)
        if not widths:
            continue
        heights = [max(text_height(c, size, widths[i] - 0.24, r == 0) for i, c in enumerate(row))
                   + max(0.1, size * 0.5 / 72) for r, row in enumerate(rows)]
        if sum(heights) <= height:
            extra = min((height - sum(heights)) / len(rows), 0.18)
            return size, widths, [h + extra for h in heights]
    raise SystemExit(f"table does not fit: {rows[0]}")


def table(slide, rows, x, y, w, h, largest=18, centre=True):
    size, widths, heights = plan_table(rows, w, h, largest)
    top = y + (h - sum(heights)) / 2 if centre else y
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(top), Inches(w),
                                   Inches(sum(heights)))
    grid = shape.table
    grid.first_row, grid.horz_banding = True, False
    for column, value in zip(grid.columns, widths):
        column.width = Inches(value)
    numeric = [all(NUMERIC.match(row[i]) for row in rows[1:]) for i in range(len(rows[0]))]
    for r, row in enumerate(rows):
        grid.rows[r].height = Inches(heights[r])
        chosen = r > 0 and (row[0] == "Logistic Regression" or "(chosen)" in row[0])
        for c, value in enumerate(row):
            cell = grid.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.12)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            fill = (THEME.TEXT_2 if r == 0 else THEME.ACCENT_6 if chosen
                    else THEME.BACKGROUND_2 if r % 2 == 0 else THEME.BACKGROUND_1)
            colour(cell.fill.fore_color, fill)
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.CENTER if numeric[c] else PP_ALIGN.LEFT
            write(paragraph, value, size, THEME.BACKGROUND_1 if r == 0 else THEME.TEXT_1,
                  bold=r == 0 or chosen)


def takeaway(slide, text):
    x, y, w, h = LEFT, 6.2, WIDTH, 0.76
    size = fit([(text, w - 0.5, h - 0.1)], 20, MIN_BODY, text, bold=True)
    label(card(slide, x, y, w, h, THEME.ACCENT_5), text, size, THEME.TEXT_2, bold=True,
          align=PP_ALIGN.CENTER, margin=0.25)


def slide_number(slide, number):
    frame = box(slide, SLIDE_W - 1.1, 7.07, 0.5, 0.25)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.RIGHT
    field = etree.SubElement(paragraph._p, qn("a:fld"))
    field.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}")
    field.set("type", "slidenum")
    properties = etree.SubElement(field, qn("a:rPr"))
    properties.set("lang", "en-US")
    properties.set("sz", "1100")
    fill = etree.SubElement(properties, qn("a:solidFill"))
    etree.SubElement(fill, qn("a:schemeClr")).set("val", "accent4")
    etree.SubElement(field, qn("a:t")).text = str(number)


# ---------------------------------------------------------------- slide types
def dot_grid(slide, x, y, step, highlighted=35):
    """The "N in 100" motif: 100 dots with the Pima share of positive cases highlighted."""
    for index in range(100):
        row, column = divmod(index, 10)
        lit = index >= 100 - highlighted
        card(slide, x + column * step, y + row * step, step * 0.66, step * 0.66,
             THEME.ACCENT_2 if lit else THEME.ACCENT_1, MSO_SHAPE.OVAL)


def title_slide(slide, data):
    slide.shapes.title.text = data["title"]
    subtitle = slide.placeholders[1]
    frame = subtitle.text_frame
    frame.text = ""
    for index, line in enumerate(data["text"]):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(26 if index == 0 else 6)
        write(paragraph, line, 22 if index == 0 else 18,
              THEME.ACCENT_5 if index == 0 else THEME.BACKGROUND_1)
    dot_grid(slide, 9.15, 2.0, 0.36)


def card_rows(slide, bullets, bottom):
    groups = []
    for level, text in bullets:
        if level == 0:
            groups.append((text, []))
        else:
            groups[-1][1].append(text)
    subs = [s for _, children in groups for s in children]
    grid_rows = (len(subs) + 1) // 2
    gap = 0.14
    units = len(groups) + grid_rows * 0.85
    height = min((bottom - TOP - gap * (len(groups) + grid_rows - 1)) / units, 1.0)
    used = height * units + gap * (len(groups) + grid_rows - 1)
    y = TOP + (bottom - TOP - used) / 2
    size = fit([(t, WIDTH - 1.1, height - 0.08) for t, _ in groups], 22, MIN_BODY, "card rows")
    for text, children in groups:
        card(slide, LEFT, y, WIDTH, height)
        card(slide, LEFT + 0.28, y + height / 2 - 0.1, 0.2, 0.2, THEME.ACCENT_2, MSO_SHAPE.OVAL)
        frame = box(slide, LEFT + 0.75, y, WIDTH - 1.0, height)
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        write(frame.paragraphs[0], text, size)
        y += height + gap
        if children:
            inner, cell = height * 0.85, (WIDTH - 0.75 - gap) / 2
            for index, child in enumerate(children):
                row, column = divmod(index, 2)
                label(card(slide, LEFT + 0.75 + column * (cell + gap), y + row * (inner + gap),
                           cell, inner, THEME.ACCENT_5), child, size - 2, THEME.TEXT_2,
                      align=PP_ALIGN.CENTER)
            y += grid_rows * (inner + gap)


def step_grid(slide, steps, bottom):
    columns, gap = 3, 0.22
    rows = -(-len(steps) // columns)
    width = (WIDTH - gap * (columns - 1)) / columns
    height = (bottom - TOP - gap * (rows - 1)) / rows
    size = fit([(s, width - 1.2, height - 0.2) for s in steps], 20, MIN_BODY, "steps")
    for index, step in enumerate(steps):
        row, column = divmod(index, columns)
        x, y = LEFT + column * (width + gap), TOP + row * (height + gap)
        card(slide, x, y, width, height)
        circle = card(slide, x + 0.18, y + height / 2 - 0.29, 0.58, 0.58, THEME.ACCENT_1,
                      MSO_SHAPE.OVAL)
        label(circle, str(index + 1), 18, THEME.BACKGROUND_1, True, PP_ALIGN.CENTER, 0)
        frame = box(slide, x + 0.95, y + 0.1, width - 1.1, height - 0.2)
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        write(frame.paragraphs[0], step, size)


def content_slide(slide, data):
    slide.shapes.title.text = data["title"]
    bottom = BOTTOM_WITH_TAKEAWAY if data["takeaway"] else BOTTOM
    height = bottom - TOP
    bullets, rows, images = data["bullets"], data["table"], data["images"]

    if data["kind"] == "references":
        half = (len(bullets) + 1) // 2
        column = (WIDTH - GAP) / 2
        for index, part in enumerate((bullets[:half], bullets[half:])):
            bullet_list(slide, part, LEFT + index * (column + GAP), TOP, column, height, 16, False)
    elif data["steps"]:
        step_grid(slide, data["steps"], bottom)
    elif len(images) == 2:
        ratios = []
        for _, path in images:
            with Image.open(path) as opened:
                ratios.append(opened.width / opened.height)
        tall = min(height, (WIDTH - GAP) / sum(ratios))
        x = LEFT + (WIDTH - GAP - tall * sum(ratios)) / 2
        for image, ratio in zip(images, ratios):
            picture(slide, image, x, TOP + (height - tall) / 2, tall * ratio, tall, border=True)
            x += tall * ratio + GAP
    elif images and rows:
        picture(slide, images[0], LEFT, TOP, 5.4, height)
        table(slide, rows, LEFT + 5.4 + GAP, TOP, WIDTH - 5.4 - GAP, height, 20)
    elif images and bullets:
        with Image.open(images[0][1]) as opened:
            wide = opened.width / opened.height > 1.6
        left = 4.9 if wide else 6.1
        bullet_list(slide, bullets, LEFT, TOP, left, height)
        picture(slide, images[0], LEFT + left + GAP, TOP, WIDTH - left - GAP, height)
    elif images:
        picture(slide, images[0], LEFT, TOP, WIDTH, height)
    elif rows and bullets:
        top_part = bullet_height(bullets, 22, WIDTH) + 0.15
        bullet_list(slide, bullets, LEFT, TOP, WIDTH, top_part, 22, False)
        table(slide, rows, LEFT + 1.0, TOP + top_part + 0.25, WIDTH - 2.0,
              height - top_part - 0.25, 20)
    elif rows:
        table(slide, rows, LEFT, TOP, WIDTH, height, 20)
    else:
        card_rows(slide, bullets, bottom)

    if data["takeaway"]:
        takeaway(slide, data["takeaway"])


# ---------------------------------------------------------------- deck setup
def apply_theme(presentation):
    master = presentation.slide_master.part
    part = master.part_related_by(RELATIONSHIP_TYPE.THEME)
    root = etree.fromstring(part.blob)
    scheme = root.find(f".//{qn('a:clrScheme')}")
    scheme.set("name", "Diabetes explainer")
    for name, value in COLOURS.items():
        slot = scheme.find(qn(f"a:{name}"))
        for child in list(slot):
            slot.remove(child)
        etree.SubElement(slot, qn("a:srgbClr")).set("val", value)
    fonts = root.find(f".//{qn('a:fontScheme')}")
    fonts.set("name", "Diabetes explainer")
    for slot, face in (("a:majorFont", HEAD_FONT), ("a:minorFont", BODY_FONT)):
        fonts.find(qn(slot)).find(qn("a:latin")).set("typeface", face)
    part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def place(shape, x, y, w, h):
    shape.left, shape.top = Inches(x), Inches(y)
    shape.width, shape.height = Inches(w), Inches(h)


def style_placeholder(shape, size, theme_colour, bold, anchor, major):
    """Set a layout placeholder's look, so that slides inherit it."""
    body = shape.text_frame._txBody
    frame = shape.text_frame
    frame.vertical_anchor = anchor
    frame.word_wrap = True
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, side, 0)
    styles = body.find(qn("a:lstStyle"))
    for child in list(styles):
        styles.remove(child)
    level = etree.SubElement(styles, qn("a:lvl1pPr"))
    level.set("algn", "l")
    level.set("marL", "0")
    level.set("indent", "0")
    etree.SubElement(level, qn("a:buNone"))
    run = etree.SubElement(level, qn("a:defRPr"))
    run.set("sz", str(size * 100))
    run.set("b", "1" if bold else "0")
    fill = etree.SubElement(run, qn("a:solidFill"))
    etree.SubElement(fill, qn("a:schemeClr")).set("val", theme_colour)
    etree.SubElement(run, qn("a:latin")).set("typeface", "+mj-lt" if major else "+mn-lt")


def set_background(layout, theme_colour):
    fill = layout.background.fill
    fill.solid()
    colour(fill.fore_color, theme_colour)


def new_presentation():
    presentation = Presentation()
    old_width = presentation.slide_width
    presentation.slide_width, presentation.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    stretch = presentation.slide_width / old_width
    for owner in [presentation.slide_master, *presentation.slide_layouts]:
        for shape in owner.placeholders:
            if shape._element.spPr.find(qn("a:xfrm")) is not None:
                left, top, width, height = shape.left, shape.top, shape.width, shape.height
                shape.left, shape.top = int(left * stretch), top
                shape.width, shape.height = int(width * stretch), height
    apply_theme(presentation)

    title_layout, content_layout = presentation.slide_layouts[0], presentation.slide_layouts[5]
    set_background(title_layout, THEME.TEXT_2)
    set_background(content_layout, THEME.BACKGROUND_1)
    heading, subtitle = title_layout.placeholders[0], title_layout.placeholders[1]
    place(heading, 0.9, 1.1, 7.6, 2.4)
    style_placeholder(heading, 44, "bg1", True, MSO_ANCHOR.BOTTOM, True)
    place(subtitle, 0.9, 3.9, 7.6, 2.7)
    style_placeholder(subtitle, 20, "bg1", False, MSO_ANCHOR.TOP, False)
    heading = content_layout.placeholders[0]
    place(heading, LEFT, 0.35, WIDTH, 0.8)
    style_placeholder(heading, 36, "tx2", True, MSO_ANCHOR.MIDDLE, True)

    properties = presentation.core_properties
    properties.title = "Plain-English Diabetes Risk Explainer"
    properties.author = properties.last_modified_by = ""
    properties.subject = properties.comments = ""
    return presentation


def build():
    presentation = new_presentation()
    for number, data in enumerate(parse(), start=1):
        is_title = data["kind"] == "title"
        slide = presentation.slides.add_slide(presentation.slide_layouts[0 if is_title else 5])
        if is_title:
            title_slide(slide, data)
        else:
            content_slide(slide, data)
            slide_number(slide, number)
        slide.notes_slide.notes_text_frame.text = data["notes"]
    TARGET.parent.mkdir(exist_ok=True)
    presentation.save(TARGET)
    print(f"wrote {TARGET.relative_to(ROOT)} ({len(presentation.slides)} slides)")


if __name__ == "__main__":
    build()
