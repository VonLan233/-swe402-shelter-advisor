"""Rebuild the standalone Task 1 report from report.md using the existing report as its style reference.

Usage: python build_report.py [path/to/previous/report.docx]
Requires python-docx, pypdf and LibreOffice. The cover and marking rubric
are a separate submission and are never overwritten by this script.
"""
import copy, os, re, subprocess, sys
from pathlib import Path

import docx
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt
from docx.enum.style import WD_STYLE_TYPE
from docx.shared import RGBColor
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

HERE = Path(__file__).parent
SID = "SWE2309518"
TOTAL_W = 10200  # table width in twips, as in the template


def runs(par, text, bold=False):
    """**bold**, *italic* and bare URLs."""
    for tok in re.split(r"(\*\*.+?\*\*|\*[^*]+?\*|https?://[^\s)]+)", text):
        if not tok: continue
        if tok.startswith("http"):
            end = len(tok) - len(tok.rstrip(".,;"))
            url, tail = (tok[:-end], tok[-end:]) if end else (tok, "")
            h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), par.part.relate_to(url, RT.HYPERLINK, is_external=True))
            r = par.add_run(url); h.append(r._r); par._p.append(h)
            if tail: par.add_run(tail)
        elif tok.startswith("**"): par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("*"): par.add_run(tok[1:-1]).italic = True
        else:
            r = par.add_run(tok)
            if bold: r.bold = True


def build(pages):
    d = docx.Document(template)
    body = d.element.body
    els = list(body)
    contents = next(i for i, el in enumerate(els) if "".join(t.text or "" for t in el.iter(qn("w:t"))) == "Contents")
    heading_block = copy.deepcopy(els[contents])
    items = []
    for e in els[contents+1:]:
        if e.find(qn("w:hyperlink")) is None:
            break
        items.append(e)
    toc1, toc2 = copy.deepcopy(items[4]), copy.deepcopy(items[1])
    field_start = [copy.deepcopy(r) for r in items[0].findall(qn("w:r"))[:3]]
    field_end = copy.deepcopy(items[-1].findall(qn("w:r"))[-1])
    for e in els[:-1]:
        body.remove(e)
    if "Title" not in d.styles:
        d.styles.add_style("Title", WD_STYLE_TYPE.PARAGRAPH).base_style = d.styles["Report Body"]
    for name in ("Report Body", "标题 11", "标题 21"):  # Times New Roman, 1.5 lines; body 12 pt justified, headings 14 pt
        st = d.styles[name]; st.font.name = "Times New Roman"; st.paragraph_format.line_spacing = 1.5
        st.font.size = Pt(12 if name == "Report Body" else 14)
    d.styles["Report Body"].paragraph_format.alignment = 3
    title = d.add_paragraph(style="Title")
    title.alignment = 1
    title.paragraph_format.space_before, title.paragraph_format.space_after = Pt(240), Pt(12)
    r = title.add_run("Shelter Adoption Advisor")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(26), RGBColor(0,0,0)
    sub = d.add_paragraph(style="Report Body")
    sub.alignment = 1
    sub.add_run("Lan Yichen").font.size = Pt(14)
    sub._p.addnext(heading_block)
    Paragraph(heading_block, sub._parent).paragraph_format.page_break_before = True  # title has its own page
    section = d.sections[-1]
    section.different_first_page_header_footer = True  # no footer on the title page
    section.footer_distance = Cm(0.8)
    footer = section.footer.paragraphs[0]
    footer.clear()
    footer.alignment = 2
    r = footer.add_run("SWE402    /    Shelter Adoption Advisor                        ")
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(82, 88, 94)
    footer._p.append(parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>'))
    cp = d.core_properties
    cp.title, cp.subject, cp.keywords, cp.comments = "Shelter Adoption Advisor", "SWE402 Data Mining", "", ""
    # drop the template report's pictures and links
    used = set(re.findall(r'r:(?:embed|id|link)="(rId\d+)"', body.xml))
    for rid, rel in list(d.part.rels.items()):
        if rid not in used and rel.reltype in (RT.IMAGE, RT.HYPERLINK): del d.part.rels[rid]

    heads, seq = [], {"Table": 0, "Figure": 0}

    def para(style, text="", before=None, after=None, keep=False, bold=False):
        p = d.add_paragraph(style=style); f = p.paragraph_format
        if before is not None: f.space_before = Pt(before)
        if after is not None: f.space_after = Pt(after)
        if keep: f.keep_with_next = True
        runs(p, text, bold); return p

    def heading(level, text):
        p = para("标题 11" if level == 1 else "标题 21", text, before=7 if level == 1 else 5)
        n = len(heads); heads.append((level, text))
        s, e = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
        for x in (s, e): x.set(qn("w:id"), str(1000 + n))
        s.set(qn("w:name"), f"_TocLQ{1000 + n}"); p._p.insert(1, s); p._p.append(e)
        if level == 1 and re.match(r"[1-6]\.|References", text): p.paragraph_format.page_break_before = True
        if text == "References": p.alignment = 1
        return p

    def table(rows, widths):
        widths = [round(TOTAL_W * w / sum(widths)) for w in widths]
        border = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="9F9F9F"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
        t = d.add_table(len(rows), len(widths)); pr = t._tbl.tblPr
        for c in list(pr): pr.remove(c)
        for x in (f'<w:tblW {nsdecls("w")} w:w="{TOTAL_W}" w:type="dxa"/>', f'<w:jc {nsdecls("w")} w:val="center"/>',
                  f'<w:tblBorders {nsdecls("w")}>{border}</w:tblBorders>', f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>',
                  f'<w:tblCellMar {nsdecls("w")}><w:top w:w="58" w:type="dxa"/><w:left w:w="80" w:type="dxa"/><w:bottom w:w="58" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'):
            pr.append(parse_xml(x))
        for g, w in zip(t._tbl.tblGrid, widths): g.set(qn("w:w"), str(w))
        numeric = [all(re.fullmatch(r"[\d.*,%\- ]+", r[c]) for r in rows[1:]) for c in range(len(widths))]
        for i, row in enumerate(rows):
            trpr = t.rows[i]._tr.get_or_add_trPr(); trpr.append(OxmlElement("w:cantSplit"))
            if i == 0: trpr.append(OxmlElement("w:tblHeader"))
            for c, text in enumerate(row):
                cell = t.cell(i, c); tc = cell._tc.get_or_add_tcPr()
                for x in list(tc): tc.remove(x)
                fill = "E6E8EA" if i == 0 else "FFFFFF" if i % 2 else "F4F5F5"
                for x in (f'<w:tcW {nsdecls("w")} w:w="{widths[c]}" w:type="dxa"/>', f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill}"/>',
                          f'<w:vAlign {nsdecls("w")} w:val="center"/>'): tc.append(parse_xml(x))
                p = cell.paragraphs[0]; p.style = d.styles["Table Body"]; runs(p, text, bold=i == 0)
                p.paragraph_format.keep_with_next = i == 0 or (len(rows) <= 9 and i < len(rows) - 1)
                if numeric[c]: p.alignment = 1

    after_table = False
    lines = (HERE / "report.md").read_text().splitlines(); i = 0; pending = None; refs = False
    while i < len(lines):
        l = lines[i].strip(); i += 1
        if not l: continue
        if m := re.match(r"(#{1,3}) (.+)", l):
            if len(m[1]) == 3:
                p = para("Report Body", "", before=6, after=4, keep=True); p.alignment = 0
                r = p.add_run(m[2]); r.bold = True; r.font.size = Pt(13)
            else: heading(len(m[1]), m[2]); refs = m[2] == "References"
        elif m := re.match(r"Table: (.+?) \| ([\d,]+)$", l):
            seq["Table"] += 1; pending = [int(x) for x in m[2].split(",")]
            para("Report Caption", f"Table {seq['Table']}. {m[1]}", 3, 5, keep=True)
        elif l.startswith("|"):
            rows = [l]
            while i < len(lines) and lines[i].startswith("|"): rows.append(lines[i]); i += 1
            table([[c.strip() for c in r.strip("|").split("|")] for r in rows if not re.fullmatch(r"[|\- ]+", r)], pending); after_table = True; continue
        elif m := re.match(r"Figure: (.+?) \| (\S+) \| ([\d.]+)$", l):
            seq["Figure"] += 1; p = para("Report Image", before=4, keep=True)
            pic = p.add_run().add_picture(str(HERE / m[2]), width=Cm(float(m[3])))
            pic._inline.docPr.set("descr", m[1])
            para("Report Caption", f"Figure {seq['Figure']}. {m[1]}", 3, 5)
        elif l.startswith("- "): para("Screen Text", l[2:], after=5)
        elif refs:
            p = para("Report Body", l, after=0); p.alignment = 0; f = p.paragraph_format
            f.left_indent, f.first_line_indent = Cm(1.27), Cm(-1.27)
        else: para("Report Body", l, before=6 if after_table else None)
        after_table = False

    anchor = heading_block  # "Contents"
    for n, (level, text) in enumerate(heads):
        e = copy.deepcopy(toc1 if level == 1 else toc2); name = f"_TocLQ{1000 + n}"
        e.find(qn("w:hyperlink")).set(qn("w:anchor"), name)
        ts = list(e.iter(qn("w:t"))); ts[0].text = text
        for x in ts[1:-1]: x.text = ""
        ts[-1].text = str(pages.get(text, "?"))
        for x in e.iter(qn("w:instrText")): x.text = f" PAGEREF {name} \\h "
        for x in list(e.iter(qn("w:webHidden"))): x.getparent().remove(x)  # LibreOffice would drop the page numbers
        if n == 0:
            for r in field_start: e.find(qn("w:hyperlink")).addprevious(r)
        if n == len(heads) - 1: e.append(field_end)
        anchor.addnext(e); anchor = e
    return d, [h[1] for h in heads]


def to_pdf(path):
    subprocess.run([os.environ.get("SOFFICE", "soffice"), "--headless", "--convert-to", "pdf", "--outdir", str(path.parent), str(path)], check=True, capture_output=True)
    return path.with_suffix(".pdf")


out = HERE / f"{SID}_SWE402_Report.docx"
template = Path(sys.argv[1]) if len(sys.argv) > 1 else out
pages = {}
for _ in range(2):  # second pass fills in the contents page numbers
    d, heads = build(pages); d.save(out); pdf = to_pdf(out)
    texts = [re.sub(r"\s+", " ", p.extract_text()) for p in PdfReader(pdf).pages]
    start = next(n for n, t in enumerate(texts) if n > 1 and heads[0] in t)  # skip title and contents
    pages, at = {}, start
    for h in heads:
        at = next(n for n in range(at, len(texts)) if h in texts[n]); pages[h] = at + 1

print("pages", len(texts), pages)
