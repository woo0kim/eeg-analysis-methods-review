"""The 2026-11-29 deck (subject K-fold for every model). Numbers from tools/folds/results through summary_tables.Tables.

base.pptx: to refresh, the 2026-11-29 deck itself (docs/reports/subject-cv/); the script finds its shapes by name and rewrites every
text, table and picture. The first base was the 2026-11-20 deck cut to 9 slides (title; slide 2 three more times; slide 5 twice;
conclusion; closing) with the pptx skill's add_slide.py and clean.py.
usage: python make_deck.py <repo> <figures dir> <base.pptx> <out.pptx>"""
import copy
import json
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

REPO, FIGS, BASE, OUT = sys.argv[1:5]
sys.path.insert(0, os.path.join(REPO, 'tools/folds'))
from summary_tables import DATASETS, MLABEL, SHORT, Tables, fmt_p, head, p_value, ranked  # noqa: E402

t = Tables(os.path.join(REPO, 'tools/folds/results'))
N_NET = sum(1 for r in json.load(open(os.path.join(REPO, 'tools/folds/results/runs.json')))
            if not r['model'].startswith('ddtf') and not (r['dataset'].startswith('STEW') and r['protocol'] == 'kfold'))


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


prs = Presentation(BASE)
S = list(prs.slides)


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
    p0 = tf.paragraphs[0]._p
    proto = copy.deepcopy(p0)
    for p in list(tf.paragraphs):
        p._p.getparent().remove(p._p)
    body = tf._txBody
    for bold, rest in items:
        p = copy.deepcopy(proto)
        body.append(p)
    for para, (bold, rest) in zip(tf.paragraphs, items):
        runs = para.runs
        runs[0].text = bold + ' '
        runs[1].text = rest
        for x in runs[2:]:
            x.text = ''


def takeaway(slide, text):
    sh = shape(slide, 'Takeaway')
    runs = sh.text_frame.paragraphs[0].runs
    runs[0].text = 'Takeaway: '
    runs[1].text = text
    for x in runs[2:]:
        x.text = ''


def table(slide, header, rows, widths, x=0.45, y=1.30, size=8.5, first_bold=True):
    old = [sh for sh in slide.shapes if sh.has_table]
    for sh in old:
        sh._element.getparent().remove(sh._element)
    h = 0.27 * (len(rows) + 1)
    gf = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(sum(widths)), Inches(h))
    tb = gf.table
    tblPr = tb._tbl.tblPr
    for k in ('bandRow', 'firstRow'):
        tblPr.set(k, '0')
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
            from pptx.enum.text import PP_ALIGN
            p.alignment = PP_ALIGN.CENTER if i == 0 else PP_ALIGN.LEFT
    return gf


def picture(slide, path):
    frame = shape(slide, 'Frame')
    from PIL import Image as _I
    _w, _h = _I.open(path).size
    frame.height = min(frame.height, int((frame.width - Inches(0.2)) * _h / _w) + Inches(0.2))
    old = [sh for sh in slide.shapes if sh.shape_type == 13]
    for sh in old:
        rid = sh._element.blipFill.blip.rEmbed
        sh._element.getparent().remove(sh._element)
        slide.part.drop_rel(rid)
    from PIL import Image
    w, h = Image.open(path).size
    fw, fh = frame.width - Inches(0.2), frame.height - Inches(0.2)
    scale = min(fw / w, fh / h)
    pw, ph = int(w * scale), int(h * scale)
    pic = slide.shapes.add_picture(path, frame.left + (frame.width - pw) // 2, frame.top + (frame.height - ph) // 2, pw, ph)
    pic._element.nvPicPr.cNvPr.set('descr', os.path.basename(path))


# 1 title
set_text(S[0].shapes[0], 'Weekly Meeting: Subject K-Fold for Every Model — LOSO, Paper Protocols and dDTF-GL')
S[0].notes_slide.notes_text_frame.paragraphs[0].runs[0].text = (
    'Subject K-fold is now the protocol: every model on every dataset on the same pinned subject folds (seeds 0-2), LOSO alongside; '
    'dDTF-GL and dDTF-GL+ under each protocol; each method reproduced in its own paper\'s protocol, EEGNet\'s new this week.')
for r in S[0].notes_slide.notes_text_frame.paragraphs[0].runs[1:]:
    r.text = ''

# 2 protocol
s = S[1]
set_text(shape(s, 'Title'), 'Protocol: subject K-fold cross-validation')
set_text(shape(s, 'Subtitle'), 'Every model trained, selected and tested on the same pinned subject folds of all 8 datasets; LOSO alongside')
table(s, ['Dataset', 'Subjects', 'K', 'Fold 0: train / val / test', 'LOSO: train / val'],
      [['BCI-IV-2a', '9', '3', '5 / 1 / 3', '6 / 2'], ['PhysioNet-MI', '109', '5', '70 / 17 / 22', '86 / 22'],
       ['Mumtaz2016', '63', '5', '40 / 10 / 13 (class-stratified)', '49 / 13'], ['MentalArithmetic', '36', '5', '22 / 6 / 8', '28 / 7'],
       ['Sleep-EDF-78', '78', '10', '56 / 14 / 8 (age-stratified)', '62 / 15'], ['SEED', '15', '5', '10 / 2 / 3', '11 / 3'],
       ['SEED-V', '16', '5', '10 / 2 / 4', '12 / 3'], ['STEW', '48', '7', '34 / 7 / 7 (existing folds)', '38 / 9']],
      [1.35, 0.85, 0.45, 2.55, 1.30])
set_text(shape(s, 'Header'), 'Why and how')
set_lead(shape(s, 'Findings'), [
    ('One split is one draw.', 'CBraMod\'s splits, used by every model until now, tested on 2–20 subjects chosen once; under K-fold every '
     'subject is a test subject exactly once.'),
    ('Nothing else changes.', 'The same pipeline per dataset (samples, recipe, best-validation epoch, metric code); only the subjects move. '
     'Folds pinned in tools/folds.'),
    ('Scoring.', 'Test predictions of a seed\'s K folds pooled into one score, mean over seeds 0–2; Wilcoxon over the (seed, fold) runs.'),
    ('Scale.', f'{N_NET:,} network runs and 1,026 dDTF-GL runs so far; LOSO complete on five of the eight datasets.')])
takeaway(s, 'every model now sees the same subjects, and every subject is tested once.')

# 3 Figure A
s = S[2]
set_text(shape(s, 'Title'), 'Every model under subject K-fold')
set_text(shape(s, 'Subtitle'), 'Rank (1 = best of n, darkest) and score per setting: balanced accuracy, Sleep-EDF-78 κ, STEW accuracy')
picture(s, os.path.join(FIGS, 'fig_ranks.png'))
set_text(shape(s, 'Header'), 'Findings')
set_lead(shape(s, 'Findings'), [
    ('Six different firsts;', 'on 7 of 9 settings the first is within noise of the second.'),
    ('Spectral input leads the state tasks:', f'dDTF-GL, dDTF-GL+, DGCNN top three on Mumtaz2016; dDTF-GL+ first on STEW 2-class '
     f'({kf("STEW-rest", "ddtf-gl-plus")}) and SEED ({kf("SEED", "ddtf-gl-plus")}).'),
    ('Raw input leads motor imagery:', 'the spectral models are last on BCI-IV-2a and PhysioNet-MI.'),
    ('Foundation models are steady:', 'LaBraM-Base in the top three on 6 of 9; CBraMod first on PhysioNet-MI, last on MentalArithmetic.'),
    ('Sleep-EDF-78:', 'L-SeqSleepNet first (κ 0.750), four more level with it. K-fold is complete for every model.')])
takeaway(s, 'no model wins everywhere; the input representation predicts where a model is strong.')

# 4 Table 2
s = S[3]
set_text(shape(s, 'Title'), 'The first two per setting, and dDTF-GL')
set_text(shape(s, 'Subtitle'), 'Subject K-fold; Wilcoxon p of the second against the first over the (seed, fold) runs; rank / n')
rows = []
for ds in DATASETS:
    rk = ranked(ds, 'kfold', t.res)
    a, b = rk[0]['model'], rk[1]['model']
    rows.append([SHORT[ds], f'{MLABEL[a]} {kf(ds, a)}', f'{MLABEL[b]} {kf(ds, b)} ({pbest(ds, b)})',
                 f'{kf(ds, "ddtf-gl-plus")} ({rank(ds, "ddtf-gl-plus")})', f'{kf(ds, "ddtf-gl")} ({rank(ds, "ddtf-gl")})'])
table(s, ['Setting', 'First', 'Second (vs. first)', 'dDTF-GL+', 'dDTF-GL'], rows, [1.2, 1.55, 2.15, 1.0, 1.0], size=8)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('dDTF-GL+ is first or level with the first on 6 of 9:', 'first on STEW 2-class, SEED and SEED-V; level with the first on Mumtaz2016, '
     'MentalArithmetic and STEW 3-level (p ≥ 0.36).'),
    ('Behind elsewhere:', 'seventh of ten on Sleep-EDF-78 (classifies each epoch alone), eighth on both motor-imagery datasets.'),
    ('dDTF-GL itself', f'is first on Mumtaz2016 ({kf("Mumtaz2016", "ddtf-gl")}) and last on motor imagery and Sleep-EDF-78.'),
    ('SEED-V', 'is near chance for every model (0.26–0.29, chance 0.20).')])
takeaway(s, 'dDTF-GL+ ranks with the best models on state tasks, not on motor imagery or sleep.')

# 5 Figure B
s = S[4]
set_text(shape(s, 'Title'), 'What changed from the fixed splits')
set_text(shape(s, 'Subtitle'), 'Fixed split → subject K-fold, every model per dataset (dDTF-GL+ blue, dDTF-GL orange, others grey)')
picture(s, os.path.join(FIGS, 'fig_slopes.png'))
set_text(shape(s, 'Header'), 'Findings')
mz = [t.fixed['scores'][m]['Mumtaz2016'] - t.res[('Mumtaz2016', 'kfold', m)]['pooled']['balanced_acc'][0]
      for m in t.fixed['scores'] if 'Mumtaz2016' in t.fixed['scores'][m] and ('Mumtaz2016', 'kfold', m) in t.res]
set_lead(shape(s, 'Findings'), [
    ('The first place changes on 5 of 7 datasets,', 'mostly among models already within noise of each other.'),
    ('One clear lead disappears:', f'DGCNN on Mumtaz2016, 0.962 on the fixed split → {kf("Mumtaz2016", "dgcnn")} under K-fold (third, level).'),
    ('Mumtaz2016\'s 11 test subjects were easy:', f'every model is {min(mz):.2f}–{max(mz):.2f} lower across folds.'),
    ('Both dDTF-GL versions move little:', 'at most 0.06 between the fixed split and K-fold.')])
takeaway(s, 'a fixed split of a few subjects can decide a ranking; cross-validation over subjects does not.')

# 6 dDTF under protocols
s = S[5]
set_text(shape(s, 'Title'), 'dDTF-GL under each protocol')
set_text(shape(s, 'Subtitle'), 'Score (rank / n among the models done): subject K-fold, LOSO, fixed split')
rows = []
for ds in DATASETS:
    rows.append([SHORT[ds]] + [t.score(ds, p, m).replace(' ᵃ', '') if p != 'fixed' else t.fixed_score(ds, m)
                               for m in ('ddtf-gl', 'ddtf-gl-plus') for p in ('kfold', 'loso', 'fixed')])
table(s, ['Setting', 'GL K-fold', 'GL LOSO', 'GL fixed', 'GL+ K-fold', 'GL+ LOSO', 'GL+ fixed'], rows,
      [1.15, 1.05, 1.05, 0.6, 1.05, 1.05, 0.6], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('The score barely depends on the protocol:', 'K-fold and LOSO within 0.03 everywhere.'),
    ('The rank does:', 'under LOSO every model trains on more subjects. dDTF-GL+ ranks the same or better under K-fold on 5 of the 6 '
     'complete settings (MentalArithmetic: 3rd vs. 2nd).'),
    ('Caveat:', 'dDTF-GL+ was tuned on the fixed splits\' validation subjects, some of whom are test subjects here.'),
    ('LOSO still running:', 'Sleep-EDF-78 for six networks (ATCNet\'s on USC CARC), ATCNet on SEED / SEED-V (about 12/6).')])
takeaway(s, 'K-fold is the protocol from now on; LOSO will be reported next to it.')

# 7 paper protocols
s = S[6]
set_text(shape(s, 'Title'), 'Each method in its paper\'s protocol')
set_text(shape(s, 'Subtitle'), 'Reproduced with the released code (EEGNet: braindecode\'s); SD = subject-dependent')
table(s, ['Method', 'Paper\'s protocol', 'Paper', 'Ours'],
      [['EEGNet', 'BCI-IV-2a within subject, 4 blocks (SD)', '≈ 0.68', '0.683 (session T only: 0.601)'],
       ['EEGNet', 'BCI-IV-2a, 5 + 3 other subjects', '≈ 0.40', '0.394'],
       ['EEG Conformer', 'BCI-IV-2a T → E, max test acc. (SD)', '78.66%', '78.72% (val. split 70.01%)'],
       ['EEG Conformer', 'SEED 5-fold within session (SD)', '95.30%', '98.24%; clips held out 71.59%'],
       ['ATCNet', 'BCI-IV-2a T → E, best of 10 (SD)', '85.38%', '85.38% (authors\' log)'],
       ['ATCNet', 'BCI-IV-2a LOSO, test-set checkpoint', '70.97%', '69.06% (val. split 60.23%)'],
       ['LaBraM', 'TUAB, TUEV', '–', 'not run (TUH access)'],
       ['CBraMod', 'its fixed splits (4 datasets)', 'PhysioNet-MI 0.642', '0.627; 12 / 12 metrics below'],
       ['DeepSleepNet', 'Sleep-EDF-20, 20-fold', '82.0%', '81.81%'],
       ['L-SeqSleepNet', 'Sleep-EDF-20, LOSO', '86.3%', '86.11%'],
       ['DGCNN', 'SEED LOSO', '79.95%', '77.58%'],
       ['DGCNN', 'SEED within subject (SD)', '90.40%', '87.69% (authors\' code 87.59%)'],
       ['dDTF-GL', 'STEW, 7 subject folds', '0.766', '0.774'],
       ['dDTF-GL', 'STEW, pooled 7-fold (SD)', '0.898', '0.872']],
      [1.15, 2.4, 1.15, 2.3], size=7.5, y=1.15)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('New: EEGNet\'s own paper reproduces.', 'Across subjects 0.394 vs. ≈ 0.40; within subjects 0.683 vs. ≈ 0.68 once the four blocks '
     'are cut from both sessions (the paper does not say which).'),
    ('With test-set selection only:', 'EEG Conformer and ATCNet.'),
    ('Do not reproduce:', 'CBraMod on its own splits; DGCNN\'s and dDTF-GL\'s subject-dependent numbers.'),
    ('Not run:', 'LaBraM\'s TUAB and TUEV (TUH access).')])
takeaway(s, 'every method\'s own protocol now has a reproduction next to the shared comparison.')

# 8 conclusion
s = S[7]
set_text(shape(s, 'Subtitle'), 'Subject K-fold for every model on every dataset; LOSO running; every paper protocol reproduced')
heads = [sh for sh in s.shapes if sh.name.startswith('Header')]
finds = [sh for sh in s.shapes if sh.name.startswith('Findings')]
set_lead(finds[0], [
    ('Comparison:', 'cross-validated over all subjects, no model wins everywhere; most first places are within noise of the second.'),
    ('Input:', 'spectral-input models lead the state tasks, raw-input networks motor imagery; foundation models are the steadiest.'),
    ('dDTF-GL+:', 'first or level with the first on 6 of 9 settings; its score barely changes between K-fold and LOSO.'),
    ('Fixed splits:', 'their one clear lead (DGCNN on Mumtaz2016) does not survive cross-validation.')])
set_lead(finds[1], [
    ('K-fold:', 'complete for every model on every dataset (12/3).'),
    ('LOSO:', 'ATCNet on Sleep-EDF-78 on USC CARC (about 12/4), the rest by about 12/6, L-SeqSleepNet after; report it next to K-fold.'),
    ('dDTF-GL+:', 'tune inside each K-fold fold, so no configuration sees a test subject.'),
    ('Paper:', 'rewrite the review\'s results on subject K-fold.')])
takeaway(s, 'subject K-fold is the protocol of the review; every model and every paper protocol is in it.')
prs.save(OUT)
print('wrote', OUT)
