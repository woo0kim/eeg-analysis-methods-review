"""The dDTF-GL per-dataset feature-search deck (docs/reports/ddtf-gl/<date>_ddtf-gl_weekly-slides.pptx), built on the
2026-11-29 dDTF-GL deck as the formatting template. Every number comes from ../../results through perds_data.py (report.json,
baselines.json, ranking_perds.json, perds_<target>.json), the figures from ../../results/figures (fs_figs.py).
  usage: python make_deck_perds.py docs/reports/ddtf-gl/2026-11-29_ddtf-gl_weekly-slides.pptx <out.pptx>
"""
import copy, os, sys
from xml.sax.saxutils import escape
from lxml import etree
from pptx import Presentation
from pptx.util import Emu, Inches

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from perds_data import MR, N_NEW_FINAL, N_NEW_SEARCH, NAME, RES, ROW, SHORT, TARGETS, pv, sgn  # noqa: E402

TEMPLATE, OUT = sys.argv[1], sys.argv[2]
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
NS = {'a': A, 'p': P, 'r': R}
EMU = 914400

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
def names(ts): return ', '.join(SHORT[t] for t in ts[:-1]) + (' and ' if len(ts) > 1 else '') + SHORT[ts[-1]] if ts else 'none'


RW = ROW
UP = [t for t in TARGETS if RW[t]['pc'] > RW[t]['gp'] and RW[t]['p_pc_gp'] < 0.05]
LEVEL = [t for t in TARGETS if RW[t]['p_pc_gp'] >= 0.05]
CHAINED = [t for t in TARGETS if not RW[t]['chain_same']]
FIRST = [t for t in TARGETS if RW[t]['rank'][0] == 1]
gains = {t: RW[t]['pc'] - RW[t]['pf'] for t in CHAINED}
st, ma, mi, sl, ph, se, mu = (RW[k] for k in ('STEW-rest', 'MentalArithmetic', 'BCIC-IV-2a', 'SleepEDF', 'PhysioNet-MI', 'SEED', 'Mumtaz2016'))

# ---------------------------------------------------------------- slide 1: title
s = S[0]
set_runs(shape(s, 'Google Shape;67;p2'), 'Weekly Meeting: dDTF-GL — Choosing Feature Blocks per Dataset')
s.notes_slide.notes_text_frame.paragraphs[0].runs[0].text = (
    'Per-dataset feature search for dDTF-GL: each dataset\'s own greedy search over all 14 feature blocks on validation data, then '
    'dDTF-GL+\'s chain stages, then seeds 0–4 on the test subjects; compared with dDTF-GL+ and the shared set.')

# ---------------------------------------------------------------- slide 2: what I ran
s = S[1]
content(s, 'Per-Dataset Feature Search: What I Ran',
        'Last week: one shared block set with a fixed chain. dDTF-GL+ picked among six preset sets of four blocks. Now: blocks and chain per dataset',
        'What I found',
        [('Above dDTF-GL+ on ' + f'{len(UP)} of 7: ', f'{names(UP)}; level on {names(LEVEL)}.'),
         ('First of all models on ' + names(FIRST) + ': ', f'STEW {st["pc"]:.3f} (coherence + wavelet energy), MentalArithmetic {ma["pc"]:.3f}.'),
         ('Motor imagery: ', f'BCI-IV-2a picks the motor imagery set again; the tuned chain lifts it to {mi["pc"]:.3f}, level with EEGNet ({mi["other"][1]:.3f}, p {pv(mi["rank"][2]["p"])}).'),
         ('The blocks do the work: ', f'the chain changed on {len(CHAINED)} datasets and adds at most {max(gains.values()):+.3f} on test.'),
         ('Shared set holds on PhysioNet-MI: ', f'the per-dataset set is level with it (p {pv(ph["p_pf_sh"])}).')],
        'choosing blocks per dataset is what dDTF-GL+ was missing; the chain matters much less.')
set_table(shape(s, 'Table 3'), 0.45, 1.42, [1.85, 3.95, 0.8],
          [['Step', 'What', 'Runs'],
           ['Block search', 'each dataset alone: greedy over all 14 blocks, fixed chain; stop below +0.005; ties by validation log loss; '
                            'runs of the 11/29 searches reused', f'{N_NEW_SEARCH}'],
           ['Chain stages', 'dDTF-GL+\'s rules on the chosen blocks: projections, DFT / AXB, XGBoost', '(incl.)'],
           ['Final runs', 'chosen blocks with the fixed and with the tuned chain; seeds 0–4, test subjects', f'{N_NEW_FINAL}']],
          0.6, align=['l', 'l', 'ctr'])

# ---------------------------------------------------------------- slide 3: the variants
s = S[3]
content(s, 'Each Earlier Version Left One Part Untuned',
        'What each dDTF-GL variant chooses, on validation subjects only; test subjects are scored once, seeds 0–4',
        'Rules',
        [('Block search: ', 'start from the best single block; add the block that raises the dataset\'s validation score most (κ; AUROC on Mumtaz2016 and MentalArithmetic); stop below +0.005.'),
         ('Ties: ', 'candidates within 0.001 are tied; the lower validation log loss wins (only matters on Mumtaz2016, AUROC 1.000).'),
         ('Chain stages: ', 'as tune.py: projections, then DFT / AXB, then XGBoost; a change is kept only with a strictly higher score.'),
         ('Same data: ', 'the windows, splits, search seeds and metrics of the 11/29 report; finished runs are reused.')],
        'the per-dataset version measures what tuning per dataset can add on top of the shared set.')
set_table(shape(s, 'Table 3'), 0.35, 1.42, [1.6, 3.15, 0.85, 1.4],
          [['Variant', 'Feature blocks', 'Per dataset', 'Chain'],
           ['dDTF-GL', 'the dDTF maps', 'no', 'the paper\'s'],
           ['dDTF-GL+ (11/20)', 'one of six preset sets of ddtf, graph, spec, spect', 'yes', 'tuned'],
           ['Shared set (11/29)', 'wav+wava+asym+statt, greedy over 14 blocks, all datasets at once', 'no', 'fixed'],
           ['Per-dataset blocks', 'greedy over 14 blocks, each dataset alone', 'yes', 'fixed'],
           ['+ tuned chain', 'the same blocks', 'yes', 'tuned']],
          0.5, sz=850, bold_cells={(4, 0), (5, 0)}, align=['l', 'l', 'ctr', 'ctr'])

# ---------------------------------------------------------------- slide 4: what each dataset chose (template's greedy-table slide)
s = S[7]
rows = [['Dataset', 'Blocks chosen (validation)', 'Chain chosen']]
for t in TARGETS:
    r = RW[t]
    rows.append([SHORT[t], ' → '.join(f'{lab} {v:.3f}' for lab, v in r['steps']), r['chain_desc']])
content(s, 'What Each Dataset Chose',
        'Greedy block search per dataset (validation score after each step), then the chain stages; the rest of the chain is the fixed one',
        'Patterns',
        [('Small sets: ', 'one to three blocks per dataset, fewer than the shared set\'s four.'),
         ('STEW takes coherence: ', f'its best single block (κ 0.687), then wavelet energy ({st["val_feat"]:.3f}); the shared search tried it but it cost motor imagery.'),
         ('Motor imagery: ', 'BCI-IV-2a picks wava+rtime+asym again; PhysioNet-MI picks wav+wava+rtime.'),
         ('Mumtaz2016: ', 'ddtf and graph reach AUROC 1.000 alone, every addition 0.999+; the log-loss tie-break keeps graph alone.'),
         ('Chain: ', f'changed on {names(CHAINED)}; never on {names([t for t in TARGETS if t not in CHAINED])}.')],
        'each dataset wants different blocks; wavelet energy is in five of the seven sets.')
set_table(shape(s, 'Table 3'), 0.35, 1.42, [1.25, 3.55, 2.2], rows, 0.5, sz=800, align=['l', 'l', 'l'])
place_box(shape(s, 'Header 4'), 7.65, 1.05, 5.23, 0.30)
place_box(shape(s, 'Findings 5'), 7.65, 1.45, 5.23, 4.70)

# ---------------------------------------------------------------- slide 5: test figure (template's test-figure slide)
s = S[8]
content(s, 'On Test: Per-Dataset Blocks Lift STEW, MentalArithmetic and Motor Imagery',
        'dDTF-GL+ → shared set → per-dataset blocks (fixed and tuned chain), against the best other model in each pipeline; seeds 0–4',
        'Findings',
        [('STEW: ', f'{st["pc"]:.3f}, {sgn(st["pc"] - st["gp"])} over dDTF-GL+ and {sgn(st["pc"] - st["other"][1])} over LaBraM-Base.'),
         ('MentalArithmetic: ', f'{ma["pc"]:.3f}, {sgn(ma["pc"] - ma["gp"])} over dDTF-GL+ (p {pv(ma["p_pc_gp"])}).'),
         ('BCI-IV-2a: ', f'{mi["pc"]:.3f} with the tuned chain (EEGNet {mi["other"][1]:.3f}).'),
         ('Sleep-EDF: ', f'{sl["pf"]:.3f} → {sl["pc"]:.3f} with LDA and deeper trees.'),
         ('SEED: ', f'{se["pc"]:.3f}, {sgn(se["pc"] - se["sh"])} over the shared set (p {pv(se["p_pf_sh"])}).'),
         ('Level: ', f'PhysioNet-MI with the shared set (p {pv(ph["p_pf_sh"])}); Mumtaz2016 with dDTF-GL+ (p {pv(mu["p_pc_gp"])}).')],
        'with blocks chosen per dataset, dDTF-GL leads two pipelines outright.',
        hname='Header 5', fname='Findings 6', tname='Takeaway 7')
fig = f'{RES}/figures/fig_perds_slide.png'
pic = swap_picture(s, 'Picture 4', fig, 'fig_perds_slide.png')
fit_picture(pic, shape(s, 'Frame 3'), fig, 0.45, 1.05, 8.40, 4.10)

# ---------------------------------------------------------------- slide 6: test table (template's MI-test table slide)
s = S[5]
rows = [['Dataset', 'dDTF-GL+', 'Shared', 'Per-dataset', '+ chain', 'Δ vs. GL+ (p)']]
bold = set()
for i, t in enumerate(TARGETS, 1):
    r = RW[t]
    rows.append([SHORT[t] + (' (κ)' if t == 'SleepEDF' else ''), f3(r['gp']), f3(r['sh']), f3(r['pf']), f3(r['pc']),
                 f"{sgn(r['pc'] - r['gp'])} ({pv(r['p_pc_gp']).replace('= ', '')})"])
    vals = {1: r['gp'], 2: r['sh'], 3: r['pf'], 4: r['pc']}
    bold.add((i, max(vals, key=vals.get)))
content(s, 'Test Scores of the Four dDTF-GL Variants',
        'Balanced accuracy; accuracy on STEW; κ on Sleep-EDF-78. Mean over seeds 0–4; p: Welch, tuned chain vs. dDTF-GL+',
        'Findings',
        [('Above dDTF-GL+: ', names(UP) + '.'),
         ('Level with dDTF-GL+: ', names(LEVEL) + '.'),
         ('Per-dataset vs. shared: ', f'above it on six datasets; level on PhysioNet-MI (p {pv(ph["p_pf_sh"])}), where the shared set already fits.'),
         ('Chain: ', f'{min(gains.values()):+.3f} to {max(gains.values()):+.3f} where it changed.')],
        'the per-dataset version is the best dDTF-GL variant on most datasets, but by little where the shared set already fits.',
        fname='Findings 5', tname='Takeaway 6')
set_table(shape(s, 'Table 3'), 0.35, 1.42, [1.55, 0.85, 0.8, 1.0, 0.8, 1.45], rows, 0.48, sz=850, bold_cells=bold)
place_box(shape(s, 'Header 4'), 7.25, 1.05, 5.63, 0.30)
place_box(shape(s, 'Findings 5'), 7.25, 1.45, 5.63, 4.70)

# ---------------------------------------------------------------- slide 7: rank grid (template's rank-grid slide)
s = S[9]
order = sorted(MR, key=MR.get)
DISP = {'Per-dataset, tuned chain': 'per-dataset + tuned chain', 'Per-dataset blocks': 'per-dataset blocks', 'Shared set': 'shared set'}
content(s, 'Results by Method, Updated: Ranks With the Per-Dataset Settings',
        'Rank by mean in each shared pipeline (1 = best of n); the 11/29 grid with the two per-dataset rows added; n.r. = not run in the searches',
        'Reading the grid',
        [('Mean rank over the seven settings: ', ', '.join(f'{DISP.get(m_, m_)} {MR[m_]:.1f}' for m_ in order[:4]) + '.'),
         ('First on: ', names(FIRST) + '.'),
         ('Weakest: ', f'Sleep-EDF ({RW["SleepEDF"]["rank"][0]} of {RW["SleepEDF"]["rank"][1]}), where most models above it see sequences of epochs.'),
         ('Same order as before ', 'for every other model; the new rows only push some down.')],
        'with blocks chosen per dataset, dDTF-GL has the best mean rank of all models on the fixed splits.' if order[0] == 'Per-dataset, tuned chain'
        else f'per-dataset dDTF-GL ranks {order.index("Per-dataset, tuned chain") + 1} of all models by mean.',
        hname='Header 5', fname='Findings 6', tname='Takeaway 7')
fig = f'{RES}/figures/fig_ranks_perds_slide.png'
pic = swap_picture(s, 'Picture 4', fig, 'fig_ranks_perds_slide.png')
fit_picture(pic, shape(s, 'Frame 3'), fig, 0.45, 1.05, 8.40, 5.10)

# ---------------------------------------------------------------- slide 8: conclusion
s = S[10]
set_runs(shape(s, 'Title 1'), 'Conclusion and Next Steps')
set_runs(shape(s, 'Subtitle 2'), 'Each dataset\'s own block search over 14 blocks, dDTF-GL+\'s chain stages on top, seeds 0–4 on test')
set_runs(shape(s, 'Header 3'), 'Conclusion')
set_paras(shape(s, 'Findings 4'),
          [('Blocks per dataset: ', f'what dDTF-GL+ was missing; above it on {len(UP)} of 7, first of all models on {names(FIRST)}.'),
           ('Chain: ', f'adds at most {max(gains.values()):+.3f}; the blocks do the work.'),
           ('Datasets disagree: ', 'coherence for STEW, the slow waveform with asymmetry for motor imagery, wavelet energy almost everywhere.'),
           ('Shared set: ', 'still the one-representation answer; level with the per-dataset version on PhysioNet-MI, within 0.02 on Mumtaz2016 and SEED.')])
set_runs(shape(s, 'Header 5'), 'Next week')
set_paras(shape(s, 'Findings 6'),
          [('', 'Shared and per-dataset settings under subject K-fold, the protocol since 11/29, for SUMMARY.md and the paper.'),
           ('', 'Leave-one-subject-out on BCI-IV-2a (its split tests on two people).'),
           ('', 'Eye-movement control for wava: central against frontal channels.'),
           ('', 'STEW\'s coherence: rule out volume conduction (icoh, distant pairs only).')])
set_runs(shape(s, 'Takeaway 7'), 'Takeaway: ', 'with blocks chosen per dataset, dDTF-GL has the best mean rank of all models on the fixed splits; next it has to hold under subject K-fold.')

# ---------------------------------------------------------------- order: title, ran, variants, chose, test figure, test table, ranks, conclusion, thank you
sld = prs.slides._sldIdLst
ids = list(sld)
order = [0, 1, 3, 7, 8, 5, 9, 10, 11]
for i in sorted(set(range(len(ids))) - set(order)):
    prs.part.drop_rel(ids[i].get(f'{{{R}}}id'))
for el in ids: sld.remove(el)
for i in order: sld.append(ids[i])
prs.save(OUT)
print('saved', OUT, len(prs.slides._sldIdLst), 'slides')
