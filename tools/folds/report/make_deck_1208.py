"""The 2026-12-08 deck: the work since the 2026-12-03 meeting on the dDTF-GL variants (the per-dataset set extended, XGBoost tuning,
compute per sample, the best setting per dataset with every method, the feature pool) and the status of the nested search and LOSO.

Base: first made from the 2026-12-03 deck (docs/reports/subject-cv/2026-12-03_subject-cv_weekly-slides.pptx, 18 slides, left as it
is) with the pptx skill's add_slide.py (slide 9 duplicated after itself for the XGBoost slide) and its fixed-split slide (7) removed from
<p:sldIdLst> (clean.py); since then this script's own earlier output. Its shapes are found by name and every text, table and picture is
rewritten. Numbers from tools/folds/results through summary_tables.Tables, as make_report_1208.py.
usage: python make_deck_1208.py <repo> <figures dir (make_figs.py)> <base.pptx> <out.pptx>"""
import copy
import glob
import json
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

REPO, FIGS, BASE, OUT = sys.argv[1:5]
sys.path.insert(0, os.path.join(REPO, 'tools/folds'))
from summary_tables import (CAND, DATASETS, HERE as FOLDS, MLABEL, MODELS, PDX, SHORT, SHORTDEF, Tables,  # noqa: E402
                            FEATURES, best_setting, cheapest_same_rank, feature_use, flops_grid, fmt_mflops, fmt_p, head,
                            load_flops, na, p_value, ranked)

t = Tables(os.path.join(REPO, 'tools/folds/results'))
FS = os.path.join(REPO, 'methods/ddtf-gl/experiments/feature-search')
prs = Presentation(BASE)
S = list(prs.slides)
assert len(S) == 18, 'the base deck has 18 slides (the 12/3 deck without its fixed-split slide, with an XGBoost slide after slide 8)'


def kf(ds, m, nd=3):
    r = t.res.get((ds, 'kfold', m))
    return f'{r["pooled"][head(ds)][0]:.{nd}f}' if r and r.get('pooled') else '–'


def rank(ds, m):
    rk = t.rank.get((ds, 'kfold', m))
    return f'{rk[0]} / {rk[1]}' if rk else '–'


def pbest(ds, m):
    rows = ranked(ds, 'kfold', t.res)
    r = t.res.get((ds, 'kfold', m))
    return 'best' if r is rows[0] else fmt_p(p_value(ds, 'kfold', rows[0], r, t.per_run))


def shape(slide, name):
    return next(sh for sh in slide.shapes if sh.name.startswith(name))


def set_text(sh, text):
    r = sh.text_frame.paragraphs[0].runs
    r[0].text = text
    for x in r[1:]:
        x.text = ''
    for p in sh.text_frame.paragraphs[1:]:
        p._p.getparent().remove(p._p)


def set_lead(sh, items):
    """items: list of (bold lead, rest). Clones the first paragraph (bold run + plain run) for each item."""
    tf = sh.text_frame
    proto = copy.deepcopy(tf.paragraphs[0]._p)
    for p in list(tf.paragraphs):
        p._p.getparent().remove(p._p)
    for _ in items:
        tf._txBody.append(copy.deepcopy(proto))
    for para, (bold, rest) in zip(tf.paragraphs, items):
        runs = para.runs
        runs[0].text = bold + ' '
        runs[1].text = rest
        for x in runs[2:]:
            x.text = ''


def takeaway(slide, text):
    runs = shape(slide, 'Takeaway').text_frame.paragraphs[0].runs
    runs[0].text = 'Takeaway: '
    runs[1].text = text
    for x in runs[2:]:
        x.text = ''


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def drop(slide, *names):
    """Remove shapes by name prefix (idempotent: absent when the base is this script's own earlier output)."""
    for nm in names:
        for sh in [x for x in slide.shapes if x.name.startswith(nm)]:
            sh._element.getparent().remove(sh._element)


def table(slide, header, rows, widths, x=0.45, y=1.30, size=8.5, first_bold=True):
    for sh in [sh for sh in slide.shapes if sh.has_table]:
        sh._element.getparent().remove(sh._element)
    gf = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(sum(widths)), Inches(0.27 * (len(rows) + 1)))
    tb = gf.table
    for k in ('bandRow', 'firstRow'):
        tb._tbl.tblPr.set(k, '0')
    for j, w in enumerate(widths):
        tb.columns[j].width = Inches(w)
    for i, row in enumerate([header] + rows):
        tb.rows[i].height = Inches(0.25)
        for j, txt in enumerate(row):
            c = tb.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = RGBColor(0x3F, 0x3F, 0x3F) if i == 0 else (RGBColor(0xFF, 0xFF, 0xFF) if i % 2 else RGBColor(0xF2, 0xF2, 0xF2))
            c.margin_left = c.margin_right = Inches(0.05)
            c.margin_top = c.margin_bottom = Inches(0.02)
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = ''
            r = p.add_run()
            r.text = str(txt).replace('**', '')
            f = r.font
            f.size = Pt(size)
            f.name = 'Arial'
            f.bold = i == 0 or (j == 0 and first_bold) or str(txt).startswith('**')
            f.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else RGBColor(0x1F, 0x1F, 0x1F)
            p.alignment = PP_ALIGN.CENTER if i == 0 else PP_ALIGN.LEFT
    return gf


def picture(slide, path):
    from PIL import Image
    frame = shape(slide, 'Frame')
    w, h = Image.open(path).size
    frame.height = min(frame.height, int((frame.width - Inches(0.2)) * h / w) + Inches(0.2))
    for sh in [sh for sh in slide.shapes if sh.shape_type == 13]:
        rid = sh._element.blipFill.blip.rEmbed
        sh._element.getparent().remove(sh._element)
        slide.part.drop_rel(rid)
    fw, fh = frame.width - Inches(0.2), frame.height - Inches(0.2)
    scale = min(fw / w, fh / h)
    pw, ph = int(w * scale), int(h * scale)
    pic = slide.shapes.add_picture(path, frame.left + (frame.width - pw) // 2, frame.top + (frame.height - ph) // 2, pw, ph)
    pic._element.nvPicPr.cNvPr.set('descr', os.path.basename(path))


# ---------------- numbers (as make_report_1208.py) ----------------
DDTF = ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi')
ALONE = DDTF + ('ddtf-gl-pdx',)
NEW = ('ddtf-gl-shared', 'ddtf-gl-pd')
MI = ('BCIC-IV-2a', 'PhysioNet-MI')
WORD = {2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight', 9: 'Nine'}
ORD = {1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth', 6: 'sixth', 7: 'seventh', 8: 'eighth', 9: 'ninth'}
FSL = 'the dDTF-GL settings'


def andlist(xs):
    xs = list(xs)
    if len(xs) <= 2:
        return ' and '.join(xs)
    return ', '.join(xs[:-1]) + (', and ' if any(' and ' in x for x in xs) else ' and ') + xs[-1]   # serial comma when an item has 'and'


def folds(ds):
    fj = json.load(open(os.path.join(FOLDS, ('STEW' if ds.startswith('STEW') else ds) + '.json')))
    return fj['kfold'][{'STEW-rest': 'rest-task', 'STEW-rating3': 'rating3'}[ds]] if ds.startswith('STEW') else fj['kfold']


def score(ds, m):
    r = t.res.get((ds, 'kfold', m))
    return r['pooled'][head(ds)][0] if r and r.get('pooled') else None


def alone(ds, v):
    r = t.res.get((ds, 'kfold', v))
    if na(v, ds) or not r or not r.get('pooled'):
        return None
    rows = ranked(ds, 'kfold', t.res, alone=v)
    i = rows.index(r)
    return r['pooled'][head(ds)][0], i + 1, len(rows), (None if i == 0 else p_value(ds, 'kfold', rows[0], r, t.per_run))


def alone_cell(ds, v):
    a = alone(ds, v)
    return (na(v, ds) or 'running') if a is None else f'{a[0]:.3f} ({a[1]} / {a[2]})'


def alone_level(v):
    return [ds for ds in DATASETS if alone(ds, v) and (alone(ds, v)[3] is None or alone(ds, v)[3] >= 0.05)]


def best_ddtf(ds):
    return max((score(ds, m), m) for m in DDTF if score(ds, m) is not None)[1]


def p_first(ds, m):
    rk = ranked(ds, 'kfold', t.res)
    r = t.res[(ds, 'kfold', m)]
    return None if r is rk[0] else p_value(ds, 'kfold', rk[0], r, t.per_run)


def rng(a, b, fmt='{:.2f}', sign=''):
    x, y = (sign + fmt).format(a), (sign + fmt).format(b)
    return x if x == y else f'{x}–{y}'


def mf_range(ms):
    _m = load_flops()
    v = [_m(d, m) for d in DATASETS for m in ms if _m(d, m) is not None]
    return f'{fmt_mflops(min(v))}–{fmt_mflops(max(v))}'


def short(m):
    return MLABEL[m].replace('dDTF-GL per-dataset set, extended', 'per-dataset, ext.').replace('dDTF-GL ', '')


firsts = {ds: ranked(ds, 'kfold', t.res)[0]['model'] for ds in DATASETS}
level = [ds for ds in DATASETS if (lambda rk: (p_value(ds, 'kfold', rk[0], rk[1], t.per_run) or 0) >= 0.05)(ranked(ds, 'kfold', t.res))]
dd_level = [ds for ds in DATASETS if p_first(ds, best_ddtf(ds)) is None or p_first(ds, best_ddtf(ds)) >= 0.05]
stew2 = ranked('STEW-rest', 'kfold', t.res)
stew3 = ranked('STEW-rating3', 'kfold', t.res)
_slr = ranked('SleepEDF', 'kfold', t.res)
sleep_level = [r for r in _slr[1:] if p_value('SleepEDF', 'kfold', _slr[0], r, t.per_run) >= 0.05]
_sv = [score('SEED-V', m) for m in MODELS if score('SEED-V', m) is not None]
_af = os.path.join(FOLDS, 'results', 'pdx_ablation.json')
ABL = json.load(open(_af)) if os.path.exists(_af) else {}
PDX_DONE = bool(ABL) and all(score(ds, 'ddtf-gl-pdx') is not None for ds in PDX)
_xf = os.path.join(FOLDS, 'results', 'xgb_tuning.json')
XGB = json.load(open(_xf)) if os.path.exists(_xf) else []
BEST = {ds: best_setting(t, ds) for ds in DATASETS}
BROW = {ds: next(x for x in BEST[ds][1] if x[7]) for ds in DATASETS if BEST[ds]}
first_alone = [SHORT[ds] for ds in DATASETS if ds in BROW and BROW[ds][0] == 1]
below3 = [ds for ds in DATASETS if ds in BROW and BROW[ds][0] > 3]
_bf = [BROW[ds][6] for ds in BROW]
_nest = [json.load(open(f)) for f in glob.glob(os.path.join(FS, 'results', 'nested', '*.json'))]
N_FOLDS = sum(len(folds(ds)) for ds in DATASETS)
nest_done = sum(1 for r in _nest if r.get('finished'))
nest_running = [SHORT[ds] for ds in DATASETS if sum(1 for r in _nest if r['target'] == ds and r.get('finished')) < len(folds(ds))]
loso_net = [(m, ds) for ds in DATASETS for m in MODELS if not m.startswith('ddtf') and not na(m, ds)
            and not (t.res.get((ds, 'loso', m)) or {}).get('pooled')]
loso_left = [f'{MLABEL[m]} on {andlist(SHORT[ds] for mm, ds in loso_net if mm == m)}' for m in dict.fromkeys(m for m, _ in loso_net)]
if PDX_DONE:
    _sl = t.res[('SleepEDF', 'kfold', 'ddtf-gl-pdx')]
    _above = _slr[:_slr.index(_sl)]
    pdx_lev = [MLABEL[r['model']] for r in _above if p_value('SleepEDF', 'kfold', r, _sl, t.per_run) >= 0.05]
    pdx_blw = [r for r in _above if MLABEL[r['model']] not in pdx_lev]

# 1 title
set_text(S[0].shapes[0], 'Weekly Meeting: Where dDTF-GL Trails — Context, Classifier Tuning and Compute per Sample')
notes(S[0], 'Since 12/3: the per-dataset set extended where it ranked third or lower; XGBoost tuning where the best variant stays below '
      'the top three; inference FLOPs of every model and variant; the best dDTF-GL setting per dataset with every method; the feature '
      'pool. Nested search and LOSO status.')

# 2 status
s = S[1]
set_text(shape(s, 'Title'), 'Since 12/3: what ran')
set_text(shape(s, 'Subtitle'), 'Subject K-fold is the protocol (slide 3); every new run on the same pinned folds and seeds')
table(s, ['Runs', 'Where', 'Status'],
      [['K-fold, motor-imagery set; shared set on SEED-V, STEW 3-level', 'mcl-server (CPU)', 'complete (12/4)'],
       ['K-fold, per-dataset search on SEED-V, STEW 3-level', 'mcl-server (CPU)', 'complete (12/5)'],
       ['K-fold, per-dataset set extended (4 datasets)', 'USC CARC (CPU)', 'complete (12/4)' if PDX_DONE else 'running'],
       ['K-fold, XGBoost tuning (BCI-IV-2a, Sleep-EDF-78)', 'USC CARC (CPU)', 'complete (12/8)' if XGB else 'running'],
       ['FLOPs per sample, every model and variant', 'local', 'complete (12/6)'],
       ['K-fold, nested search and cost-aware choices', 'USC CARC (CPU)',
        f'{nest_done} of {N_FOLDS} folds' + (f'; {", ".join(nest_running)} running' if nest_running else '')],
       ['LOSO, every network on Sleep-EDF-78 but L-SeqSleepNet', 'CARC (ATCNet), mcl-server2', 'complete (12/4–12/5)'],
       ['LOSO, ' + andlist(loso_left + [FSL]), 'mcl-server', 'paused since 12/6 (labmates)']],
      [3.3, 1.75, 1.85], size=8)
set_text(shape(s, 'Header'), 'What changed')
set_lead(shape(s, 'Findings'), [
    ('Sleep-EDF-78:', f'the ±2 neighbouring epochs lift the per-dataset set from κ {kf("SleepEDF", "ddtf-gl-pd")} to '
     f'{kf("SleepEDF", "ddtf-gl-pdx")} (slide 8).'),
    ('Motor imagery:', 'neither new features (slide 8) nor XGBoost tuning (slide 9) moves the rank.'),
    ('Compute:', f'the best dDTF-GL setting per dataset is first on {len(first_alone)} of 9 at {fmt_mflops(min(_bf))}–'
     f'{fmt_mflops(max(_bf))} MFLOPs per sample (slides 10–14).'),
    ('Nested search:', f'{nest_done} of {N_FOLDS} folds done; results next week.')])
takeaway(s, 'where dDTF-GL trails, sleep needed context; motor imagery needs better features, not a tuned classifier.')

# 3 K-fold setting
s = S[2]
set_text(shape(s, 'Title'), 'The setting of every result: subject K-fold')
set_text(shape(s, 'Subtitle'), 'Pinned subject folds (tools/folds), the same for every model; each subject is a test subject once')
rows = []
for ds in DATASETS:
    f = folds(ds)
    rows.append([SHORT[ds], str(len({x for g in f for x in g['test']})), str(len(f)),
                 f'{len(f[0]["train"])} / {len(f[0]["val"])} / {len(f[0]["test"])}', {'Mumtaz2016': 'class', 'SleepEDF': 'age'}.get(ds, '–'),
                 '0' if ds == 'SleepEDF' else '0–4' if ds.startswith('STEW') else '0–2',
                 {'balanced_acc': 'bal. acc.', 'kappa': 'κ', 'accuracy': 'accuracy'}[head(ds)]])
table(s, ['Setting', 'Subj.', 'K', 'Fold 0: train / val / test', 'Strata', 'Seeds', 'Score'], rows, [1.3, 0.55, 0.4, 1.75, 0.65, 0.6, 0.75],
      size=7.5)
set_text(shape(s, 'Header'), 'How each model is run')
set_lead(shape(s, 'Findings'), [
    ('Folds:', 'each subject tested once; 20% of the non-test subjects validate, the rest train. Networks keep the best validation '
     'epoch; dDTF-GL variants have no epochs.'),
    ('Windows:', 'every model, dDTF-GL included, reads the same samples (STEW 4 s, SEED 1 s, Sleep 30-s epochs, CBraMod\'s trials '
     'elsewhere); on Sleep-EDF-78 the networks also see neighbouring epochs, and so does the extended per-dataset set.'),
    ('Metric (per dataset, same for every model):', 'balanced accuracy (CBraMod\'s benchmark, SEED); κ on Sleep-EDF-78, whose stages are '
     'very unequal; accuracy on STEW (its pipeline, the dDTF-GL paper).'),
    ('Seeds:', '"0–2" = three runs per fold; "0" = one (Sleep-EDF-78: 10 long folds); STEW 0–4.'),
    ('Score:', 'test predictions of a seed\'s folds pooled into one score, mean over seeds; Wilcoxon over the (seed, fold) runs.')])
takeaway(s, 'every K-fold number in this deck comes from these folds, seeds and scoring.')

# 4 dDTF-GL variants
s = S[3]
set_text(shape(s, 'Title'), 'The dDTF-GL variants and how they differ')
set_text(shape(s, 'Subtitle'), 'The same kind of chain (standardise, feature selection, projections, XGBoost); different features and tuning')
rows = [[MLABEL.get(v, v)] + list(SHORTDEF[v][:4]) for v in ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi',
                                                            'ddtf-gl-pdx', 'ddtf-gl-nested', 'ddtf-gl-nested-g0', 'ddtf-gl-nested-all')]
table(s, ['Variant', 'Feature blocks', 'How chosen', 'Chain', 'Chosen on'], rows, [1.35, 1.6, 1.55, 1.15, 1.25], size=7)
set_text(shape(s, 'Header'), 'Differences')
set_lead(shape(s, 'Findings'), [
    ('How they differ:', 'dDTF-GL is fixed; dDTF-GL+ tunes 4 blocks per dataset; the per-dataset set tunes 14; the shared and '
     'motor-imagery sets use one set for every dataset; the extension and nested tune inside each fold.'),
    ('Block = feature type:', 'computed for every channel / band, so many numbers per window; searches pick whole types.'),
    ('The 14:', 'dDTF-GL+\'s 4 (dDTF maps, graph summaries, band power per window and per 1 s) and 10 new ones (appendix, slide 17).'),
    ('Extended:', 'the per-dataset set plus one of 7 fixed candidates (new raw / generated features; sleep: neighbouring epochs, HMM).'),
    ('Nested (running):', 'chosen inside each fold by 3-fold CV on its non-test subjects; plus two cost-aware choices.')])
takeaway(s, 'the variants differ in features and in how much is tuned per dataset, and on which subjects.')

# 5 Figure A
s = S[4]
set_text(shape(s, 'Title'), 'Every model under subject K-fold')
set_text(shape(s, 'Subtitle'), 'Subject K-fold (slide 3); rank (1 = best of n, darkest) and score; dDTF-GL variants: slide 4')
picture(s, os.path.join(FIGS, 'fig_ranks.png'))
set_text(shape(s, 'Header'), 'Findings')
set_lead(shape(s, 'Findings'), [
    (f'{WORD[len(set(firsts.values()))]} different firsts;', f'on {len(level)} of 9 settings the first is within noise of the second.'),
    ('The per-dataset set is first on ' + ', '.join(SHORT[ds] for ds in DATASETS if firsts[ds] == 'ddtf-gl-pd') + ',',
     f'clearly on STEW 2-class ({kf("STEW-rest", "ddtf-gl-pd")} vs. {kf("STEW-rest", stew2[1]["model"])}, '
     f'{fmt_p(p_value("STEW-rest", "kfold", stew2[0], stew2[1], t.per_run))}) and STEW 3-level ({kf("STEW-rating3", "ddtf-gl-pd")} vs. '
     f'{kf("STEW-rating3", stew3[1]["model"])}, {fmt_p(p_value("STEW-rating3", "kfold", stew3[0], stew3[1], t.per_run))}).'),
    ('Motor imagery:', f'the feature search\'s sets reach {rng(min(score(MI[0], m) for m in NEW), max(score(MI[0], m) for m in NEW))} and '
     f'{rng(min(score(MI[1], m) for m in NEW), max(score(MI[1], m) for m in NEW))}, from last to the middle; still below the best network.'),
    ('Sleep-EDF-78:', f'L-SeqSleepNet first, {len(sleep_level)} more models level with it.')])
takeaway(s, f'no model wins everywhere; a dDTF-GL variant is first or level with the first on {len(dd_level)} of 9.')

# 6 first two per setting
s = S[5]
set_text(shape(s, 'Title'), 'The first two per setting, and the best dDTF-GL variant')
set_text(shape(s, 'Subtitle'), 'Subject K-fold (slide 3); Wilcoxon p against the first over the (seed, fold) runs; rank / n')
rows = []
for ds in DATASETS:
    rk = ranked(ds, 'kfold', t.res)
    a, b = rk[0]['model'], rk[1]['model']
    m = best_ddtf(ds)
    p = p_first(ds, m)
    rows.append([SHORT[ds], f'{short(a)} {kf(ds, a)}', f'{short(b)} {kf(ds, b)} ({pbest(ds, b)})',
                 f'{short(m)} {kf(ds, m)} ({rank(ds, m)}{"" if p is None else ", " + fmt_p(p)})'])
table(s, ['Setting', 'First', 'Second (vs. first)', 'Best dDTF-GL variant'], rows, [1.15, 1.75, 2.05, 2.25], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    (f'A dDTF-GL variant is first or level on {len(dd_level)} of 9:', ', '.join(SHORT[x] for x in dd_level) + '.'),
    ('Not on motor imagery or sleep:', 'the networks keep BCI-IV-2a and PhysioNet-MI, the sequence models Sleep-EDF-78.'),
    ('SEED-V', f'is near chance for every model ({min(_sv):.2f}–{max(_sv):.2f}, chance 0.20).')])
takeaway(s, 'with searched features the no-network chain ranks with the best models on state tasks.')

# 7 each variant alone
s = S[6]
set_text(shape(s, 'Title'), 'Each dDTF-GL variant alone with the other models')
set_text(shape(s, 'Subtitle'), 'Subject K-fold (slide 3): each variant (slide 4) ranked with the eight other methods only; score (rank / n)')
rows = [[SHORT[ds]] + [alone_cell(ds, v) for v in ALONE] for ds in DATASETS]
table(s, ['Setting', 'dDTF-GL', 'dDTF-GL+', 'Shared set', 'Per-dataset set', 'MI set', 'Extended'], rows,
      [0.95, 0.88, 0.88, 0.88, 0.95, 0.88, 0.88], size=6.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('First or level with the first, alone:', '; '.join(f'{short(v)} {len(alone_level(v))} of '
     f'{sum(1 for ds in DATASETS if alone(ds, v))}' for v in ALONE if any(alone(ds, v) for ds in DATASETS)) + '.'),
    ('Below the top three even at best:', andlist(SHORT[ds] for ds in below3) + ' (best variant '
     + (f'{ORD[BROW[below3[0]][0]]} on both' if len({BROW[ds][0] for ds in below3}) == 1 and len(below3) == 2
        else andlist(f'{ORD[BROW[ds][0]]} on {SHORT[ds]}' for ds in below3)) + '); slides 8–9 are the attempts to close it.'),
    ('Not the dDTF maps:', 'the shared set is wavelet energy, the slow waveform, asymmetry and 1-s variance; the per-dataset sets add '
     'coherence on both STEW tasks and the maps\' graph summaries on Mumtaz2016 and SEED-V.'),
    ('Caveat:', 'blocks and chains chosen on the fixed splits\' validation subjects; the extension chooses inside each fold.')])
takeaway(s, 'the features decide: the dDTF maps lead on Mumtaz2016, coherence helps on STEW, band power and waveform elsewhere.')

# 8 the per-dataset set, extended
s = S[7]
set_text(shape(s, 'Title'), 'The per-dataset set, extended')
set_text(shape(s, 'Subtitle'), 'Where it ranked third or lower: 7 fixed candidates, one chosen in each fold by inner CV on non-test subjects')
if PDX_DONE:
    def _chosen(ds):
        cnt = {}
        for c in ABL[ds]['chosen'].values():
            cnt[c] = cnt.get(c, 0) + 1
        return ', '.join(f'{CAND.get(c, c).replace("per-dataset set alone", "set alone")} ×{n}' for c, n in sorted(cnt.items(), key=lambda kv: -kv[1]))
    rows = [[SHORT[ds], f'{score(ds, "ddtf-gl-pd"):.3f}', f'{score(ds, "ddtf-gl-pdx"):.3f}',
             (f'{score(ds, "ddtf-gl-pdx") - score(ds, "ddtf-gl-pd"):+.3f} ('.replace('-', '−')
              + fmt_p(p_value(ds, 'kfold', t.res[(ds, 'kfold', 'ddtf-gl-pd')], t.res[(ds, 'kfold', 'ddtf-gl-pdx')], t.per_run)) + ')'),
             _chosen(ds)] for ds in PDX]
    table(s, ['Setting', 'Per-dataset set', 'Extended', 'Change (p)', 'Chosen in the folds'], rows, [1.2, 1.0, 0.9, 1.1, 2.0], size=7.5)
    set_text(shape(s, 'Header'), 'What it shows')
    set_lead(shape(s, 'Findings'), [
        ('Candidates:', 'the set alone, or with new raw features (entropy / fractal / 1/f; wPLI) or generated ones fitted on the fold\'s '
         'training subjects (tangent space, CSP; sleep: ±1 / ±2 neighbouring epochs in the 20-epoch sequence, HMM).'),
        ('Sleep-EDF-78:', f'every fold chose the ±2-epoch context: κ {kf("SleepEDF", "ddtf-gl-pd")} → {kf("SleepEDF", "ddtf-gl-pdx")}, '
         f'level with {andlist(pdx_lev)}; below only '
         + ', '.join(f'{MLABEL[r["model"]]} ({fmt_p(p_value("SleepEDF", "kfold", r, _sl, t.per_run))})' for r in pdx_blw) + '.'),
        ('Motor imagery:', 'no gain; tangent space and CSP score below the set alone across subjects.'),
        ('MentalArithmetic:', f'folds split between CSP ({ABL["MentalArithmetic"]["ablation"]["csp"]["pooled"]["balanced_acc"]:.3f} over all '
         f'folds) and tangent space ({ABL["MentalArithmetic"]["ablation"]["ts"]["pooled"]["balanced_acc"]:.3f}): selection noise with '
         '~10 subjects per inner group (ablation scores, not a selection).')])
    takeaway(s, 'on sleep the gap to the networks was context, not features; new features did not help motor imagery.')
notes(s, 'The per-dataset set, extended (model ddtf-gl-pdx, methods/ddtf-gl/experiments/feature-search/code/fs_improve.py). Scores: '
      'subject K-fold, pooled over folds, mean over seeds; p: Wilcoxon over the (seed, fold) runs against the per-dataset set.')

# 9 XGBoost tuning (new 2026-12-08; slide 8 duplicated)
s = S[8]
set_text(shape(s, 'Title'), 'XGBoost tuning where dDTF-GL stays below the top three')
set_text(shape(s, 'Subtitle'), 'Same features and projections; 18 classifier candidates fixed in advance, the best validation κ kept per fold '
         'and seed (as the networks keep their best epoch)')
if XGB:
    rows = [[SHORT[o['dataset']], short(o['base']), f"{o['base_score']:.3f}", f"{o['tuned_score']:.3f}",
             f"{o['tuned_score'] - o['base_score']:+.3f} ({fmt_p(o['p'])})".replace('-0.', '−0.'),
             f"{o['rank_before'][0]} → {o['rank_after'][0]} / {o['rank_after'][1]}",
             'the base' if o['best_candidate'][0] == 'base' else f"{o['best_candidate'][0]} {o['best_candidate'][1]:.3f}"] for o in XGB]
    table(s, ['Setting', 'Base setting', 'Before', 'Tuned', 'Change (p)', 'Rank alone', 'Best with hindsight'], rows,
          [1.05, 1.3, 0.55, 0.55, 1.15, 0.8, 0.9], size=7.5)
    set_text(shape(s, 'Header'), 'What it shows')
    set_lead(shape(s, 'Findings'), [
        ('Candidates:', 'the base; early stopping alone (learning rate 0.03, up to 3,000 trees, 100 rounds on the fold\'s validation '
         'subjects); 16 random settings of depth, min_child_weight, subsampling, L2 and class weights, each with early stopping.'),
        ('No gain, no rank change:', ', '.join(f"{SHORT[o['dataset']]} {short(o['base'])} {o['tuned_score'] - o['base_score']:+.3f}"
                                              .replace('-0.', '−0.') for o in XGB) + '.'),
        ('Even with hindsight:', f'the best of the 18 adds at most {max(o["best_candidate"][1] - o["base_score"] for o in XGB):.3f}; on '
         f'{sum(1 for o in XGB if o["best_candidate"][0] == "base")} of {len(XGB)} bases the untuned setting is the best.'),
        ('BCI-IV-2a:', 'one validation subject per fold, so the chosen setting often wins on validation and loses on test.')])
    takeaway(s, 'the classifier is not the bottleneck; on motor imagery the features are.')
notes(s, 'methods/ddtf-gl/experiments/feature-search/code/fs_xgb.py (models ddtf-gl-*-xgb, USC CARC); summary: tools/folds/xgb_summary.py '
      '-> tools/folds/results/xgb_tuning.json; SUMMARY.md "XGBoost tuning". Best with hindsight: the candidate with the best test score '
      'over all folds, an ablation, not a selection.')

# 10 FLOPs per sample
s = S[9]
set_text(shape(s, 'Title'), 'Compute: inference FLOPs per sample')
set_text(shape(s, 'Subtitle'), 'MFLOPs per trial or window (Sleep-EDF-78: per 30-s epoch); dDTF-GL variants counted on the features they use')
hdr, frows = flops_grid(MODELS)
hdr = [h.replace('STEW (2-class / 3-level)', 'STEW 2 / 3').replace('MentalArithmetic', 'Arithmetic').replace('Mumtaz2016', 'Mumtaz')
       .replace('Sleep-EDF-78', 'Sleep-EDF') for h in hdr]
frows = [[r[0].replace('dDTF-GL per-dataset set, extended', 'dDTF-GL per-dataset, ext.')] + r[1:] for r in frows]
table(s, hdr, frows, [1.65] + [0.62] * 7 + [0.72], size=6.5, y=1.15)
_mf = load_flops()
_var = [_mf(ds, v) for ds in DATASETS for v in ('ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx') if _mf(ds, v) is not None]
_rest = [x for x in _var if x <= 100]
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Counted on what is used:', 'only the feature types a configuration uses, shared work once; the classifier on the selected features.'),
    ('The dDTF maps are the only large cost:', f'without them the variants need {fmt_mflops(min(_rest))}–{fmt_mflops(max(_rest))} MFLOPs '
     f'(EEGNet {mf_range(("eegnet",))}, LaBraM-Base {mf_range(("labram",))}).'),
    ('Next largest:', 'the RBF SVM projection of the BCI-IV-2a and STEW per-dataset sets (an upper bound).')])
takeaway(s, 'without the dDTF maps the no-network chain is cheaper than every network but DGCNN.')
notes(s, 'FLOPs: tools/count_flops.py (networks, dDTF-GL, dDTF-GL+) and tools/flops_gl.py (the feature search\'s variants, from their '
      'K-fold runs). A used feature type is counted whole.')

# 11 fewer FLOPs at the same rank
s = S[10]
set_text(shape(s, 'Title'), 'Fewer FLOPs at the same rank')
set_text(shape(s, 'Subtitle'), 'Best dDTF-GL variant (rank alone with the other methods) and the cheapest variant with that same rank')
rows, kept, lvl = [], 0, []
for ds in DATASETS:
    bc = cheapest_same_rank(t, ds)
    if bc is None:
        continue
    (rk, n, bv, bs, bf, br), (_, _, cv, cs, cf, cr) = bc
    if cv == bv:
        rows.append([SHORT[ds], f'{short(bv)} ({rk})', fmt_mflops(bf), 'already the cheapest', '', '', ''])
        continue
    pv = p_value(ds, 'kfold', br, cr, t.per_run)
    kept += 1
    if pv is not None and pv >= 0.05:
        lvl.append(SHORT[ds])
    rows.append([SHORT[ds], f'{short(bv)} ({rk})', fmt_mflops(bf), f'{short(cv)} ({rk})', f'{cs - bs:+.3f} ({fmt_p(pv)})'.replace('-', '−'),
                 fmt_mflops(cf), f'÷{bf / cf:,.0f}'])
table(s, ['Setting', 'Best variant (rank)', 'MFLOPs', 'Same rank, fewest FLOPs', 'Score Δ (p)', 'MFLOPs', 'FLOPs'], rows,
      [1.0, 1.55, 0.55, 1.5, 1.05, 0.55, 0.45], size=6.5, y=1.15)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    (f'Rank kept with fewer FLOPs on {kept} of 9:', 'score level with the best on ' + (andlist(lvl) if lvl else 'none')
     + '; elsewhere the rank holds with a lower score.'),
    ('Largest saving:', 'dropping the dDTF maps (Mumtaz2016, SEED-V).'),
    ('A description, not a selection:', 'read off the test results. Choosing on cost inside each fold runs with the nested search: the '
     'cheapest configuration within 0.002 of the nested choice\'s inner score, never costlier than it.')])
takeaway(s, 'the rank rarely needs the expensive configuration.')
notes(s, 'Same rank = the same rank alone with the other methods under subject K-fold. Score Δ: cheaper minus best variant; p: Wilcoxon '
      'over the (seed, fold) runs.')

# 12 the best dDTF-GL setting per dataset
s = S[11]
set_text(shape(s, 'Title'), 'Best dDTF-GL setting per dataset')
set_text(shape(s, 'Subtitle'), 'Best rank alone with the other methods (equal rank: fewer FLOPs); its features and settings; K-fold setting: slide 3')
rows = [[SHORT[ds], short(r[2]), r[3], r[4].split('; ')[0], f'{r[5]:.3f}', f'{r[0]} / {r[1]}', fmt_mflops(r[6])]
        for ds, r in BROW.items()]
table(s, ['Setting', 'dDTF-GL setting', 'Features', 'Chain', 'Score', 'Rank', 'MFLOPs'], rows, [0.85, 0.95, 2.05, 1.6, 0.42, 0.42, 0.5],
      size=5.8, y=1.1)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    (f'First on {len(first_alone)} of 9:', ', '.join(first_alone) + '.'),
    ('Cheap:', f'every best setting here needs {fmt_mflops(min(_bf))}–{fmt_mflops(max(_bf))} MFLOPs per sample'
     + ('; none uses the dDTF maps.' if not any('dDTF' in r[3] for r in BROW.values()) else '.')),
    ('Picked from the test results:', 'what the family can reach; the nested search gives one procedure\'s number.')])
takeaway(s, 'a few band-power, wavelet and coherence features carry the state tasks at a fraction of a network\'s compute.')
notes(s, 'Features: the feature types of the setting\'s configuration (fold 0, seed 0); chain: projections and XGBoost; the full table, '
      'with every method\'s input: SUMMARY.md and report Table 9.')

# 13 every method by dataset: rank and FLOPs
s = S[12]
set_text(shape(s, 'Title'), 'Every method by dataset: rank and FLOPs')
set_text(shape(s, 'Subtitle'), 'Rank alone with the best dDTF-GL setting (slide 12) · MFLOPs per sample; subject K-fold (slide 3)')
hdr = ['Model'] + [SHORT[ds].replace('MentalArithmetic', 'Arithmetic').replace('Mumtaz2016', 'Mumtaz').replace('Sleep-EDF-78', 'Sleep-EDF')
                   for ds in DATASETS]
grid = [['Best dDTF-GL setting'] + [f'{BROW[ds][0]} · {fmt_mflops(BROW[ds][6])}' if ds in BROW else '–' for ds in DATASETS]]
for m in [m for m in MODELS if not m.startswith('ddtf')]:
    row = [MLABEL[m]]
    for ds in DATASETS:
        r = next((x for x in BEST[ds][1] if x[2] == m), None) if BEST[ds] else None
        row.append(f'{r[0]} · {fmt_mflops(r[6])}' if r else 'n.a.')
    grid.append(row)
table(s, hdr, grid, [1.3] + [0.6] * 9, size=6, y=1.1)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Each cell:', 'rank among the 8 methods (9 on Sleep-EDF) · MFLOPs per sample.'),
    ('Cost per sample:', f'foundation models {mf_range(("labram", "cbramod"))}, the other networks '
     f'{mf_range(("eegnet", "conformer", "bd-atcnet", "bd-deepsleepnet", "lseqsleepnet", "dgcnn"))} MFLOPs.'),
    ('Same ranking as slide 12:', 'the best dDTF-GL setting and the other methods, no other dDTF-GL variant.')])
takeaway(s, f'rank and cost side by side: the best dDTF-GL setting is first on {len(first_alone)} of 9 settings.')
notes(s, 'Ranks from the subject K-fold scores; FLOPs: tools/count_flops.py and tools/flops_gl.py.')

# 14 rank against FLOPs
s = S[13]
set_text(shape(s, 'Title'), 'Rank against compute, per dataset')
set_text(shape(s, 'Subtitle'), 'Rank alone with the other methods (1 = best, top) against inference MFLOPs per sample (log); the best dDTF-GL '
         'setting (slide 12) in orange')
fr = shape(s, 'Frame')
fr.left, fr.top, fr.width, fr.height = Inches(0.35), Inches(0.98), Inches(12.6), Inches(5.3)
drop(s, 'Header', 'Findings')
picture(s, os.path.join(FIGS, 'fig_rank_flops_wide.png'))
_cheaper = set()
for ds, b in BROW.items():
    _cheaper |= {MLABEL[x[2]] for x in BEST[ds][1] if not x[7] and x[6] is not None and x[6] < b[6]}
takeaway(s, f'up and to the left is better: the best dDTF-GL setting is first on {len(first_alone)} of 9 datasets, and '
         + (f'only {" and ".join(sorted(_cheaper))} is ever cheaper.' if 0 < len(_cheaper) <= 2 else 'among the cheapest methods everywhere.'))
notes(s, 'Report Figure B (tools/folds/report/make_figs.py): the numbers of slides 12-13 and report Table 9. Marker shape: kind of model; '
      'every other method in grey with its name.')

# 15 LOSO so far
s = S[14]
set_text(shape(s, 'Title'), 'LOSO so far, next to K-fold')
set_text(shape(s, 'Subtitle'), 'Score (rank / n among the models done); the feature search\'s settings and '
         f'{len(loso_net)} network runs (model and dataset) still to come')
rows = [[SHORT[ds]] + [t.score(ds, p, m).replace(' ᵃ', '') if not na(m, ds) else na(m, ds)
                       for m in ('ddtf-gl', 'ddtf-gl-plus') for p in ('kfold', 'loso')] for ds in DATASETS]
table(s, ['Setting', 'dDTF-GL K-fold', 'dDTF-GL LOSO', 'dDTF-GL+ K-fold', 'dDTF-GL+ LOSO'], rows, [1.3, 1.4, 1.4, 1.4, 1.4], size=7.5, y=1.15)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('The score barely depends on the protocol:', 'K-fold and LOSO within 0.03 for dDTF-GL and dDTF-GL+ everywhere.'),
    ('The rank does:', 'under LOSO every model trains on more subjects; the LOSO ranks fill in as the runs finish.'),
    ('Done since 12/3:', 'every network on Sleep-EDF-78 but L-SeqSleepNet (ATCNet\'s 78 folds on USC CARC).'),
    ('Still to run (mcl-server, paused since 12/6 for labmates):', andlist(loso_left + ['the feature search\'s dDTF-GL settings']) + '.')])
takeaway(s, 'K-fold is the protocol; LOSO is reported next to it as it completes.')

# 16 conclusion
s = S[15]
set_text(shape(s, 'Subtitle'), 'Where dDTF-GL trails: sleep needed context, motor imagery needs features; compute per sample of every model')
finds = [sh for sh in s.shapes if sh.name.startswith('Findings')]
set_lead(finds[0], [
    ('Sleep-EDF-78:', f'the gap was context: with the ±2 neighbouring epochs the per-dataset set reaches κ {kf("SleepEDF", "ddtf-gl-pdx")}'
     + (f', level with all but {andlist(MLABEL[r["model"]] for r in pdx_blw)}.' if PDX_DONE else '.')),
    ('Motor imagery:', 'no gain from new raw or generated features or from XGBoost tuning; the networks keep it.'),
    ('Compute:', f'the best dDTF-GL setting per dataset is first on {len(first_alone)} of 9 at {fmt_mflops(min(_bf))}–'
     f'{fmt_mflops(max(_bf))} MFLOPs per sample, cheaper than every network but DGCNN.'),
    ('Caveat:', 'those settings are read off the test results; the nested search gives one procedure\'s number.')])
set_lead(finds[1], [
    ('Nested search:', 'finish ' + (andlist(nest_running) if nest_running else 'the last folds') + ' on CARC, then the cost-aware choices; '
     'a new report.'),
    ('LOSO:', 'resume on mcl-server once labmates no longer need its CPUs.'),
    ('Sleep context:', 'for every dDTF-GL variant and in the nested search.'),
    ('Paper:', 'rewrite the review\'s results on subject K-fold.')])
takeaway(s, 'the classifier is not the bottleneck; the nested search decides how much of the dDTF-GL ranking survives a search inside the folds.')

# 17 appendix: the feature pool
s = S[16]
set_text(shape(s, 'Title'), 'Appendix: the feature pool of the dDTF-GL variants')
set_text(shape(s, 'Subtitle'), 'Raw: computed from each window alone; generated: fitted on a run\'s training subjects; size on BCI-IV-2a; '
         'descriptions: report Appendix A')
drop(s, 'Header', 'Findings')
_use = feature_use()
_short = {'ddtf-gl': 'dDTF-GL', 'ddtf-gl-plus': 'GL+', 'ddtf-gl-shared': 'shared', 'ddtf-gl-pd': 'per-dataset', 'ddtf-gl-mi': 'MI set',
          'ddtf-gl-pdx': 'extended'}
rows = [[f'{name} ({code})', chan, kind.replace(' (fitted on the training subjects)', ' (fitted)'), time_, size, bci, pool,
         ', '.join(f'{_short[v]} ({len(dd)})' for v, dd in _use.get(code, {}).items()) or 'not chosen']
        for code, name, what, chan, kind, time_, size, bci, stew, pool in FEATURES]
_gf = table(s, ['Feature (code)', 'Channels', 'Raw / generated', 'Time scale', 'Size', 'BCI-IV-2a', 'From',
                'Used by (variant: number of datasets)'], rows, [2.2, 2.1, 1.6, 1.25, 1.3, 0.75, 1.3, 2.1], x=0.35, y=1.05, size=6)
for _r in _gf.table.rows:                      # 23 rows: tighter than table()'s 0.25 in, so the takeaway stays clear
    _r.height = Inches(0.2)
takeaway(s, 'in-channel band power, wavelet and waveform features dominate the chosen sets; the dDTF maps themselves only in dDTF-GL and '
         'dDTF-GL+ (their graph summaries also in the per-dataset set on Mumtaz2016 and SEED-V).')
notes(s, 'Feature pool: tools/folds/summary_tables.py FEATURES; full table with descriptions: SUMMARY.md "The feature pool" and report '
      'Appendix A.')

prs.save(OUT)
print('wrote', OUT)
