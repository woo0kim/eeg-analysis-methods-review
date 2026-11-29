"""The dDTF-GL per-dataset feature-search deck (docs/reports/ddtf-gl/<date>_ddtf-gl_weekly-slides.pptx), built on the
2026-11-29 dDTF-GL deck as the formatting template. Every number comes from ../../results (report.json, baselines.json,
ranking_perds.json, perds_<target>.json), the figures from ../../results/figures (fs_figs.py).
  usage: python make_deck_perds.py docs/reports/ddtf-gl/2026-11-29_ddtf-gl_weekly-slides.pptx <out.pptx>
"""
import copy, json, os, sys
from xml.sax.saxutils import escape
from lxml import etree
from pptx import Presentation
from pptx.util import Emu, Inches

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, '../../results'))
TEMPLATE, OUT = sys.argv[1], sys.argv[2]
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
NS = {'a': A, 'p': P, 'r': R}
EMU = 914400

rep = json.load(open(f'{RES}/report.json'))
base = json.load(open(f'{RES}/baselines.json'))
RK = json.load(open(f'{RES}/ranking_perds.json'))
PD = {t: json.load(open(f'{RES}/perds_{t}.json')) for t in ('BCIC-IV-2a', 'PhysioNet-MI', 'Mumtaz2016', 'MentalArithmetic',
                                                             'STEW-rest', 'SleepEDF', 'SEED')}


def m(label, t): return rep[label]['targets'][t]


prs = Presentation(TEMPLATE)
S = list(prs.slides)  # the 2026-11-29 deck's 12 slides -> S[0..11]


def shape(slide, name):
    for sh in slide.shapes:
        if sh.name == name: return sh
    raise KeyError(name)


def set_runs(sh, *texts):
    """Keep the shape's first paragraph formatting; put texts into its runs in order (extra runs removed)."""
    p = sh._element.find('.//a:p', NS)
    runs = p.findall('a:r', NS)
    for r, t in zip(runs, texts): r.find('a:t', NS).text = t
    for r in runs[len(texts):]: p.remove(r)


def set_paras(sh, items):
    """items: list of (bold lead, rest) -> one paragraph each, styled as the shape's first paragraph."""
    body = sh._element.find('.//p:txBody', NS)
    ps = body.findall('a:p', NS)
    proto = ps[0]
    for p in ps: body.remove(p)
    for lead, rest in items:
        p = copy.deepcopy(proto)
        runs = p.findall('a:r', NS)
        if len(runs) == 1:  # plain paragraph prototype: clone the run for a bold lead
            r2 = copy.deepcopy(runs[0]); p.append(r2); runs = [runs[0], r2]
        for r in runs[2:]: p.remove(r)
        runs[0].find('a:rPr', NS).set('b', '1'); runs[1].find('a:rPr', NS).set('b', '0')
        runs[0].find('a:t', NS).text = lead
        runs[1].find('a:t', NS).text = rest
        if not lead: p.remove(runs[0])
        body.append(p)


def cell_xml(text, header, bold, align, sz):
    fill = '3F3F3F' if header else 'FFFFFF'
    col = 'FFFFFF' if header else '0B0B0B'
    return (f'<a:tc><a:txBody><a:bodyPr wrap="square"/><a:lstStyle/><a:p><a:pPr algn="{align}"/>'
            f'<a:r><a:rPr lang="en-US" sz="{sz}" b="{1 if (header or bold) else 0}" dirty="0"><a:solidFill><a:srgbClr val="{col}"/></a:solidFill>'
            f'<a:latin typeface="Arial"/><a:cs typeface="Arial"/></a:rPr><a:t>{escape(text)}</a:t></a:r></a:p></a:txBody>'
            f'<a:tcPr marL="45720" marR="45720" marT="18288" marB="18288" anchor="ctr"><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill></a:tcPr></a:tc>')


def set_table(sh, x, y, widths, rows, row_h, sz=900, bold_cells=(), align=None):
    """rows[0] = header. widths in inches. bold_cells: set of (r, c); column 0 is bold in the body like the template."""
    ws = [int(w * EMU) for w in widths]
    align = align or ['l'] + ['ctr'] * (len(widths) - 1)
    trs = []
    for i, row in enumerate(rows):
        cells = ''.join(cell_xml(txt, i == 0, (c == 0) or ((i, c) in bold_cells), 'ctr' if i == 0 else align[c], sz) for c, txt in enumerate(row))
        trs.append(f'<a:tr h="{int(row_h * EMU)}">{cells}</a:tr>')
    grid = ''.join('<a:gridCol w="%d"/>' % w for w in ws)
    tbl = (f'<a:tbl xmlns:a="{A}"><a:tblPr firstRow="1" bandRow="1"><a:tableStyleId>{{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}}</a:tableStyleId></a:tblPr>'
           f'<a:tblGrid>{grid}</a:tblGrid>{"".join(trs)}</a:tbl>')
    gd = sh._element.find('.//a:graphicData', NS)
    gd.remove(gd.find('a:tbl', NS)); gd.append(etree.fromstring(tbl))
    sh.left, sh.top, sh.width, sh.height = Inches(x), Inches(y), Emu(sum(ws)), Inches(row_h * len(rows))


def place_box(sh, x, y, w, h):
    sh.left, sh.top, sh.width, sh.height = Inches(x), Inches(y), Inches(w), Inches(h)


def content(slide, title, subtitle, header, findings, takeaway, hname='Header 4', fname='Findings 5', tname='Takeaway 6'):
    set_runs(shape(slide, 'Title 1'), title)
    set_runs(shape(slide, 'Subtitle 2'), subtitle)
    set_runs(shape(slide, hname), header)
    set_paras(shape(slide, fname), findings)
    set_runs(shape(slide, tname), 'Takeaway: ', takeaway)


def swap_picture(slide, pic_name, path, descr):
    pic = shape(slide, pic_name)
    _, rId = slide.part.get_or_add_image_part(path)
    pic._element.find('.//a:blip', NS).set(f'{{{R}}}embed', rId)
    pic._element.find('.//p:cNvPr', NS).set('descr', descr)
    return pic


def fit_picture(pic, frame, path, x, y, w, h, pad=0.1):
    """Frame at (x, y, w, h) inches; picture inside it, aspect kept, centred."""
    from PIL import Image
    iw, ih = Image.open(path).size
    place_box(frame, x, y, w, h)
    aw, ah = w - 2 * pad, h - 2 * pad
    s = min(aw / iw, ah / ih)
    pw, ph = iw * s, ih * s
    place_box(pic, x + pad + (aw - pw) / 2, y + pad + (ah - ph) / 2, pw, ph)


def clone_slide(src):
    new = prs.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes): shp._element.getparent().remove(shp._element)
    tree = new.shapes._spTree
    for el in src.shapes._spTree:
        if etree.QName(el).localname in ('sp', 'pic', 'graphicFrame', 'grpSp', 'cxnSp'): tree.append(copy.deepcopy(el))
    return new


def f3(v): return f'{v:.3f}'



# ---------------------------------------------------------------- the content is written once the per-dataset search has its final runs
