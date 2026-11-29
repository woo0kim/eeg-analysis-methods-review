"""The dDTF-GL per-dataset feature-search report (docs/reports/ddtf-gl/<date>_ddtf-gl_weekly-report.docx), built on the
2026-11-29 dDTF-GL report as the formatting template. Every number comes from ../../results (report.json, baselines.json,
ranking_perds.json, perds_<target>.json), the figures from ../../results/figures (fs_figs.py).
  usage: python make_report_perds.py docs/reports/ddtf-gl/2026-11-29_ddtf-gl_weekly-report.docx <out.docx>
"""
import copy, json, os, sys
from xml.sax.saxutils import escape
import docx
import numpy as np
from scipy.stats import ttest_ind
from docx.shared import Inches
from docx.text.paragraph import Paragraph
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, '../../results'))
TEMPLATE, OUT = sys.argv[1], sys.argv[2]
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
q = lambda t: f'{{{W}}}{t}'

rep = json.load(open(f'{RES}/report.json'))
base = json.load(open(f'{RES}/baselines.json'))
RK = json.load(open(f'{RES}/ranking_perds.json'))
PD = {t: json.load(open(f'{RES}/perds_{t}.json')) for t in ('BCIC-IV-2a', 'PhysioNet-MI', 'Mumtaz2016', 'MentalArithmetic',
                                                             'STEW-rest', 'SleepEDF', 'SEED')}
doc = docx.Document(TEMPLATE)
body = doc.element.body
els = list(body.iterchildren())
T = {k: els[i] for k, i in dict(blank=0, header=1, rule=3, sec=4, bullet=6, kuo=13, fb_blank=14, labmates=15, fb_blank2=17,
                                    h=21, body=22, tcap=26, tbl=27, after_tbl=28, img=47, fcap=48, plan=80).items()}
assert 'Prof. Kuo' in Paragraph(T['kuo'], doc).text and 'Labmates' in Paragraph(T['labmates'], doc).text
assert Paragraph(T['tcap'], doc).text.startswith('Table 1.') and Paragraph(T['fcap'], doc).text.startswith('Figure A.')
assert Paragraph(T['plan'], doc).text.startswith('Leave-one-subject-out')
sect = body.find(q('sectPr'))
for e in els:
    if e is not sect: body.remove(e)
out = []


def add(e): out.append(e); return e


def para(proto, lead='', rest=''):
    p = copy.deepcopy(T[proto])
    runs = p.findall(q('r'))
    if len(runs) >= 2:
        for r in runs[2:]: p.remove(r)
        runs[0].find(q('t')).text = lead
        runs[1].find(q('t')).text = rest
        for r in runs[:2]: r.find(q('t')).set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        if not lead: p.remove(runs[0])
    else:
        runs[0].find(q('t')).text = lead + rest
    return add(p)


def blank(proto='blank'): return add(copy.deepcopy(T[proto]))


def cell(text, w, header, bold, align):
    shd = '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>' if header else ''
    b = '<w:b/><w:bCs/>' if (header or bold) else '<w:bCs/>'
    return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}<w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/><w:jc w:val="{align}"/>'
            f'<w:rPr><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr></w:pPr><w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:eastAsia="Times New Roman" '
            f'w:hAnsi="Times New Roman" w:cs="Times New Roman"/>{b}<w:sz w:val="16"/><w:szCs w:val="16"/><w:lang w:val="en-US"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p></w:tc>')


def table(widths, rows, bold=(), align=None):
    """widths in twips, summing to 8640 (the template's table width); rows[0] = header; column 0 bold like the template."""
    assert sum(widths) == 8640, sum(widths)
    align = align or ['left'] + ['center'] * (len(widths) - 1)
    trs = []
    for i, row in enumerate(rows):
        tr = '<w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>' if i == 0 else '<w:trPr><w:cantSplit/></w:trPr>'
        tr += ''.join(cell(t, w, i == 0, c == 0 or (i, c) in bold, 'center' if i == 0 else align[c]) for c, (t, w) in enumerate(zip(row, widths)))
        trs.append(f'<w:tr>{tr}</w:tr>')
    tblpr = etree.tostring(T['tbl'].find(q('tblPr'))).decode()
    grid = ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    x = f'<w:tbl xmlns:w="{W}">{tblpr}<w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>'
    add(etree.fromstring(x))
    blank('after_tbl')


def figure(path, caption):
    p = add(copy.deepcopy(T['img']))
    for r in p.findall(q('r')): p.remove(r)
    Paragraph(p, doc).add_run().add_picture(path, width=Inches(6.0))
    para('fcap', '', caption)


def pv(p): return '< 0.001' if p < 0.001 else f'= {p:.3f}' if p < 0.01 else f'= {p:.2f}'


def m(label, t): return rep[label]['targets'][t]




def welch(a, b): return float(ttest_ind(a, b, equal_var=False).pvalue)


# ---------------------------------------------------------------- the content is written once the per-dataset search has its final runs
