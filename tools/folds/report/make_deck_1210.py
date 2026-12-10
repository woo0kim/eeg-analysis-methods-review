"""The 2026-12-10 deck: dDTF-GL on the two settings where it stayed below the top three (Sleep-EDF-78, BCI-IV-2a), the improvement
rounds of 2026-12-08..10. Base: first made from the 2026-12-08 deck (docs/reports/2026-12-08_ddtf-gl-improvement/, 18 slides, left as it
is) by reordering <p:sldIdLst> to its slides 1, 2, 3, 4, 6, 7, 5, 8, 9, 10, 11, 16, 17, 18 and the pptx skill's clean.py; since then this
script's own earlier output. Shapes are found by name and every text, table and picture is rewritten. Numbers from
tools/folds/results/improve_rounds.json and tools/folds/results, as make_report_1210.py.
usage: python make_deck_1210.py <repo> <figures dir (make_figs_1210.py)> <base.pptx> <out.pptx>"""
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
from summary_tables import DATASETS, MLABEL, SHORT, Tables, best_setting, fmt_p, head  # noqa: E402

t = Tables(os.path.join(REPO, 'tools/folds/results'))
FS = os.path.join(REPO, 'methods/ddtf-gl/experiments/feature-search')
prs = Presentation(BASE)
S = list(prs.slides)
assert len(S) == 14, 'the base deck has 14 slides (made from the 12/8 deck, see the docstring)'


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


# ---------------- numbers (as make_report_1210.py) ----------------
R = json.load(open(os.path.join(REPO, 'tools/folds/results/improve_rounds.json')))
SL, BC = R['SleepEDF'], R['BCIC-IV-2a']


def cand(D, rnd, name, tv=False):
    return next(c for c in D['rounds'][rnd]['candidates'] if c['name'] == name and c['trainval'] == tv)


def pfmt(p):
    return '–' if p is None else fmt_p(p)


def ch(x):
    return f'{x:+.3f}'.replace('-', '−')


def andlist(xs):
    xs = list(xs)
    return ' and '.join(xs) if len(xs) <= 2 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


NEW, LONG, NOSTK = cand(SL, '2', 'slb+slp+stk10'), cand(SL, 'L', 'L100'), cand(SL, '2', 'slb+slp')
LSEQ = next(n for n in SL['networks'] if n['model'] == 'lseqsleepnet')
BEST = {ds: best_setting(t, ds) for ds in DATASETS}
BROW = {ds: next(x for x in BEST[ds][1] if x[7]) for ds in DATASETS if BEST[ds]}
BCI_TV, TCSP_TV = cand(BC, '2', 'base', True), cand(BC, '3', 'tcsp', True)
_nest = [json.load(open(f)) for f in glob.glob(os.path.join(REPO, 'methods/ddtf-gl/experiments/feature-search/results/nested/*.json'))]
nest_done = sum(1 for r in _nest if r.get('finished'))
rb, rn = cand(SL, '2', 'base')['recall'], NEW['recall']
first_now = [SHORT[ds] for ds in DATASETS if ds in BROW and (BROW[ds][0] == 1 or ds == 'SleepEDF')]

# 1 title
set_text(S[0].shapes[0], 'Weekly Meeting: dDTF-GL Where It Trailed — First on Sleep-EDF-78, Data-Limited on BCI-IV-2a')
notes(S[0], 'Since 12/8: the training rule settled (every ranked model on the training subjects); Sleep-EDF-78 improved from fifth '
      'to first (sleep bands, scoring-rule features, a second stage over the 20-epoch sequence); BCI-IV-2a unchanged after two rounds.')

# 2 status
s = S[1]
set_text(shape(s, 'Title'), 'Since 12/8: what ran')
set_text(shape(s, 'Subtitle'), 'Subject K-fold (same pinned folds and seeds); candidates fixed in advance, chosen per fold on non-test subjects')
table(s, ['Runs', 'Where', 'Status'],
      [['Training rule: every ranked model on the training subjects only', '–', 'settled (12/8)'],
       ['Sleep-EDF-78: sleep bands, scoring-rule features, second stage', 'USC CARC (CPU)', 'complete (12/10)'],
       ['Sleep-EDF-78: second stage over ±50 / ±100 epochs', 'USC CARC (CPU)', 'complete (12/10)'],
       ['BCI-IV-2a: narrow bands, motor-imagery physiology', 'USC CARC (CPU)', 'complete (12/8)'],
       ['BCI-IV-2a: time-resolved CSP, sub-windows (from the networks)', 'USC CARC (CPU)', 'complete (12/8)'],
       ['Nested search', 'USC CARC (CPU)', f'{nest_done} of 52 folds; PhysioNet-MI resubmitted'],
       ['LOSO, remaining runs', 'mcl-server', 'paused (labmates)']],
      [3.4, 1.6, 1.9], size=8)
set_text(shape(s, 'Header'), 'What changed')
set_lead(shape(s, 'Findings'), [
    ('Sleep-EDF-78:', f'5th → 1st, κ {SL["previous"]["score"]:.3f} → {NEW["score"]:.3f}, above every network (slides 5–7).'),
    ('BCI-IV-2a:', f'5th, unchanged after two rounds; only more training subjects help (slides 9–10).'),
    ('Fair:', 'same training subjects as the networks; no test subject used to choose; second stage inside the networks\' 20-epoch '
     'sequence.')])
takeaway(s, 'sleep needed the scoring physiology and the sequence; motor imagery is limited by 5 training subjects per fold.')

# 3 rules
s = S[2]
set_text(shape(s, 'Title'), 'The rules of this comparison')
set_text(shape(s, 'Subtitle'), 'The same for every candidate below; agreed on 12/8')
table(s, ['Rule', 'What it means'],
      [['Training data', 'every ranked model trains on the fold\'s training subjects; validation subjects only choose'],
       ['Choosing', 'candidates fixed before any run; each fold chooses one by 3-fold CV over its non-test subjects (κ)'],
       ['Reporting', 'every candidate ran on every fold: its test score is an ablation, never a selection'],
       ['Designing', 'features from the scoring rules and the motor-imagery literature, tested on synthetic signals'],
       ['Context (sleep)', 'no more than the networks: the 20-epoch sequence; L-SeqSleepNet\'s 200 epochs reported apart'],
       ['Side result', 'dDTF-GL trained on training + validation subjects: more data than the networks, not ranked']],
      [1.5, 5.4], size=8)
set_text(shape(s, 'Header'), 'The two settings')
set_lead(shape(s, 'Findings'), [
    ('BCI-IV-2a:', '9 subjects, K = 3 (fold 0: 5 train / 1 validation / 3 test), seeds 0–2, balanced accuracy, 4 classes.'),
    ('Sleep-EDF-78:', '78 subjects, K = 10 (56 / 14 / 8), seed 0, κ, 5 stages; 2 EEG channels (Fpz-Cz, Pz-Oz).'),
    ('Rank:', 'alone with the other methods (8 on Sleep-EDF-78, 7 on BCI-IV-2a) and one dDTF-GL setting.')])
takeaway(s, 'the gains below come from features and the sequence, not from more data or from test-set choices.')
notes(s, 'Wilcoxon signed-rank over the (seed, fold) runs, as in every earlier report.')

# 4 where it stood
s = S[3]
set_text(shape(s, 'Title'), 'Where dDTF-GL stood, and why')
set_text(shape(s, 'Subtitle'), 'Best setting so far (12/08); recall per class on the validation subjects of every fold (no test subject)')
table(s, ['Setting', 'Score (rank)', 'Recall per class (validation subjects)'],
      [[SHORT[ds], f'{D["previous"]["score"]:.3f} ({D["previous"]["rank"][0]} / {D["previous"]["rank"][1]})',
        ' · '.join(f'{k} {v:.2f}' for k, v in D['val_recall_previous'].items())] for ds, D in (('BCIC-IV-2a', BC), ('SleepEDF', SL))],
      [1.2, 1.1, 4.6], size=8)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('BCI-IV-2a:', 'feet weakest (0.50).'),
    ('Sleep-EDF-78:', 'N1 (0.38; taken for N2, wake, REM) and N3 (0.79; taken for N2) weakest.'),
    ('So the sleep features target:', 'the AASM N3 rule (slow waves > 75 µV over ≥ 20% of the epoch), spindles and K-complexes (N2), '
     'alpha giving way to theta (N1), eye movements (REM, wake).'),
    ('Motor imagery:', 'Laplacians at C3 / Cz / C4, each trial\'s mu peak, hand / feet / tongue contrasts.')])
takeaway(s, 'the new features were designed from the weak classes and the scoring rules, not fitted to labels.')

# 5 sleep candidates
s = S[4]
set_text(shape(s, 'Title'), 'Sleep-EDF-78: the candidates')
set_text(shape(s, 'Subtitle'), 'κ under subject K-fold (10 folds); change and p vs the previous best; rank alone; p vs L-SeqSleepNet')
rows = []
for n in ('base', 'slb', 'slp', 'slb+slp', 'stk10', 'slb+slp+stk10'):
    c = cand(SL, '2', n)
    rows.append(['previous best (+ ±2 epochs)' if n == 'base' else c['label'].replace(' (±10)', ''), f'{c["score"]:.3f}',
                 '–' if n == 'base' else f'{ch(c["change"])} ({pfmt(c["p_base"])})', f'{c["rank"][0]} / {c["rank"][1]}',
                 pfmt(c['p_top']['lseqsleepnet'])])
table(s, ['Candidate', 'κ', 'Change (p)', 'Rank', 'vs. L-Seq (p)'], rows, [2.75, 0.55, 1.35, 0.6, 1.0], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Every fold chose the last row', f'({SL["rounds"]["2"]["chosen"].get("slb+slp+stk10", 0)} of 10, on its non-test subjects).'),
    ('Each part helps on its own:', 'sleep bands, scoring-rule features and the second stage, each p ≤ 0.05 against the previous best.'),
    ('Without the second stage:', f'{NOSTK["score"]:.3f}, nominally first but level with L-SeqSleepNet ({pfmt(NOSTK["p_top"]["lseqsleepnet"])}).'),
    ('Second stage:', 'a second XGBoost on the first stage\'s probabilities of ±10 epochs inside the 20-epoch sequence.')])
takeaway(s, 'features alone reach the top; the second stage makes the lead significant.')
notes(s, 'Train + validation versions (side result): ' + ', '.join(f'{cand(SL, "2", n, True)["score"]:.3f}' for n in
      ('base', 'slb', 'slp', 'slb+slp', 'stk10', 'slb+slp+stk10')) + ' in the same order.')

# 6 sleep vs networks
s = S[5]
set_text(shape(s, 'Title'), 'Sleep-EDF-78: dDTF-GL first, above every network')
set_text(shape(s, 'Subtitle'), 'κ under subject K-fold; Wilcoxon p of each method against the new dDTF-GL setting over the 10 folds')
rows = [['dDTF-GL, new (±10 epochs)', f'{NEW["score"]:.3f}', '–']]
rows += [[n['label'], f'{n["score"]:.3f}', pfmt(NEW['p_top'][n['model']])] for n in SL['networks']]
rows.append(['dDTF-GL, previous best', f'{SL["previous"]["score"]:.3f}', pfmt(NEW['p_base'])])
rows.sort(key=lambda r: -float(r[1]))
table(s, ['Method', 'κ', 'p vs new dDTF-GL'], rows, [2.8, 0.8, 1.6], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Rank alone 1 of 9:', f'above L-SeqSleepNet ({pfmt(NEW["p_top"]["lseqsleepnet"])}), DeepSleepNet ({pfmt(NEW["p_top"]["bd-deepsleepnet"])}), '
     f'LaBraM-Base ({pfmt(NEW["p_top"]["labram"])}).'),
    ('Fair context:', 'every network but L-SeqSleepNet classifies with a Transformer across all 20 epochs of a sequence; the second '
     'stage sees at most ±10 inside the same sequence.'),
    ('No test label used:', 'the second stage is fitted on out-of-fold probabilities of the training subjects.')])
takeaway(s, 'with the same training subjects and context, a feature chain beats every sleep network here.')

# 7 figure
s = S[6]
set_text(shape(s, 'Title'), 'Sleep-EDF-78: every method, and where dDTF-GL gains')
set_text(shape(s, 'Subtitle'), 'κ of every method (networks grey); recall per sleep stage on the test subjects, previous vs new')
picture(s, os.path.join(FIGS, 'fig_sleep_wide.png'))
set_text(shape(s, 'Header'), 'Findings')
set_lead(shape(s, 'Findings'), [
    ('Largest gain: REM', f'{rb["REM"]:.2f} → {rn["REM"]:.2f} (eye movements, the sequence).'),
    ('N2', f'{rb["N2"]:.2f} → {rn["N2"]:.2f}; N1 {rb["N1"]:.2f} → {rn["N1"]:.2f}, still the hardest stage.'),
    ('Hatched:', f'L-SeqSleepNet\'s 200-epoch context, κ {LONG["score"]:.3f} (slide 8).')])
takeaway(s, 'the gains are where the scoring rules and the sequence carry information.')

# 8 longer context
s = S[7]
set_text(shape(s, 'Title'), 'With L-SeqSleepNet\'s context: a separate line')
set_text(shape(s, 'Subtitle'), 'Second stage over longer context, first stage unchanged; chosen per fold as before')
rows = []
for n in ('L10', 'L50', 'L100'):
    c = cand(SL, 'L', n)
    rows.append([c['label'].replace('second stage ', ''), f'{c["score"]:.3f}', '–' if n == 'L10' else f'{ch(c["change"])} ({pfmt(c["p_base"])})',
                 pfmt(c['p_top']['lseqsleepnet']), str(SL['rounds']['L']['chosen'].get(n, 0))])
table(s, ['Context', 'κ', 'vs ±10 (p)', 'vs L-Seq (p)', 'Chosen'], rows, [2.9, 0.55, 1.3, 0.95, 0.6], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Every fold chose ±100,', f'the 200-epoch span L-SeqSleepNet sees: κ {LONG["score"]:.3f} ({ch(LONG["change"])}, {pfmt(LONG["p_base"])}).'),
    ('Against L-SeqSleepNet', f'with the same view: {pfmt(LONG["p_top"]["lseqsleepnet"])}.'),
    ('Why apart:', 'it sees more than the other networks\' 20 epochs; the main ranking keeps ±10.')])
takeaway(s, 'given the same long context as L-SeqSleepNet, dDTF-GL still leads.')

# 9 BCI round 2
s = S[8]
set_text(shape(s, 'Title'), 'BCI-IV-2a: new motor-imagery features')
set_text(shape(s, 'Subtitle'), 'Balanced accuracy under subject K-fold (3 folds × 3 seeds); training subjects only; train + val as a side result')
rows = []
for n in ('base', 'mib', 'mip', 'mib+mip'):
    c, tv = cand(BC, '2', n), cand(BC, '2', n, True)
    rows.append(['per-dataset set (current)' if n == 'base' else c['label'], f'{c["score"]:.3f}',
                 '–' if n == 'base' else f'{ch(c["change"])} ({pfmt(c["p_base"])})', f'{c["rank"][0]} / {c["rank"][1]}', f'{tv["score"]:.3f}'])
table(s, ['Candidate', 'Bal. acc.', 'Change (p)', 'Rank', 'Train + val'], rows, [2.5, 0.7, 1.35, 0.6, 0.9], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Every fold kept the per-dataset set.', ''),
    ('Narrow bands:', 'within noise; the physiology block (Laplacians, mu peak, contrasts) hurts: 300 numbers on 5 training subjects.'),
    ('More subjects help:', f'the per-dataset set with the validation subject {BCI_TV["score"]:.3f} ({pfmt(BCI_TV["p_base"])}).')])
takeaway(s, 'with 5 training subjects per fold, more features add noise, not signal.')

# 10 BCI round 3
s = S[9]
set_text(shape(s, 'Title'), 'BCI-IV-2a: borrowing the networks\' mechanisms')
set_text(shape(s, 'Subtitle'), 'Time-resolved filter-bank CSP (EEGNet, EEG Conformer) and 5 overlapping sub-windows (ATCNet)')
rows = []
for n in ('base', 'tcsp', 'crop5'):
    c, tv = cand(BC, '3', n), cand(BC, '3', n, True)
    rows.append(['per-dataset set (current)' if n == 'base' else c['label'], f'{c["score"]:.3f}',
                 '–' if n == 'base' else f'{ch(c["change"])} ({pfmt(c["p_base"])})', f'{c["rank"][0]} / {c["rank"][1]}', f'{tv["score"]:.3f}'])
table(s, ['Candidate', 'Bal. acc.', 'Change (p)', 'Rank', 'Train + val'], rows, [2.5, 0.7, 1.35, 0.6, 0.9], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Every fold kept the per-dataset set.', ''),
    ('Sub-windows hurt:', 'the set\'s strongest feature is the slow waveform locked to the cue; shifting windows smears it.'),
    ('Time-resolved CSP:', f'neutral with 5 training subjects, {TCSP_TV["score"]:.3f} ({pfmt(TCSP_TV["p_base"])}, rank '
     f'{TCSP_TV["rank"][0]}) with 6: spatial filters need more subjects.')])
takeaway(s, 'BCI-IV-2a is limited by training subjects, which the networks would gain from too.')

# 11 ranks now
s = S[10]
set_text(shape(s, 'Title'), 'The best dDTF-GL setting per dataset, now')
set_text(shape(s, 'Subtitle'), 'Rank alone with the other methods; best setting from 12/08 (slide 12 of that deck) and this week\'s change')
rows = []
for ds in DATASETS:
    if ds not in BROW:
        continue
    r = BROW[ds]
    rows.append([SHORT[ds], MLABEL[r[2]].replace('dDTF-GL per-dataset set, extended', 'per-dataset, ext.').replace('dDTF-GL ', ''),
                 f'{r[5]:.3f} ({r[0]} / {r[1]})', f'{NEW["score"]:.3f} ({NEW["rank"][0]} / {NEW["rank"][1]})' if ds == 'SleepEDF' else '–'])
table(s, ['Setting', 'Best setting (12/08)', 'Score (rank)', 'Now'], rows, [1.3, 1.9, 1.3, 1.4], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    (f'First on {len(first_now)} of 9:', andlist(first_now) + '.'),
    ('Below the top three:', 'only BCI-IV-2a (5th, 0.05 below EEG Conformer).')])
takeaway(s, f'dDTF-GL is first on {len(first_now)} of 9 datasets and in the top three on all but BCI-IV-2a.')

# 12 conclusion
s = S[11]
set_text(shape(s, 'Subtitle'), 'Sleep-EDF-78: fifth to first with the same data; BCI-IV-2a: data-limited')
finds = [sh for sh in s.shapes if sh.name.startswith('Findings')]
set_lead(finds[0], [
    ('Sleep-EDF-78:', f'scoring-rule features and a second stage over the 20-epoch sequence: κ {NEW["score"]:.3f}, first, above every '
     'network; with L-SeqSleepNet\'s context ' + f'{LONG["score"]:.3f}.'),
    ('BCI-IV-2a:', 'new features and the networks\' mechanisms do not help with 5 training subjects; more subjects do.'),
    ('Overall:', f'first on {len(first_now)} of 9 datasets; below the top three only on BCI-IV-2a.')])
set_lead(finds[1], [
    ('Nested search:', 'finish PhysioNet-MI (resubmitted), SEED, SEED-V; then the cost-aware choices.'),
    ('Sleep-EDF-78:', 'carry the new setting into the summary tables and the nested search; count its FLOPs.'),
    ('LOSO:', 'resume on mcl-server when labmates no longer need its CPUs.'),
    ('BCI-IV-2a:', 'per-subject alignment only as a separately labelled, transductive result, if wanted.')])
takeaway(s, 'the sleep gap was physiology and sequence; the motor-imagery gap is data.')

# 13 appendix: new features
s = S[12]
set_text(shape(s, 'Title'), 'Appendix: the features and mechanisms added this week')
set_text(shape(s, 'Subtitle'), 'Raw: from each window alone; generated: fitted on a run\'s training subjects; descriptions: report Appendix A')
drop(s, 'Header', 'Findings')
rows = [['slb', 'sleep bands (11 bands, ratios, spectral edge, 2-s spread)', 'in-channel', 'raw', '74', 'Sleep: chosen'],
        ['slp', 'sleep physiology (AASM slow waves, K-complexes, spindles, alpha / theta, eye movements)', 'in / cross', 'raw', '50',
         'Sleep: chosen'],
        ['stk10', 'second stage, ±10 epochs inside the 20-epoch sequence', '–', 'generated', '105', 'Sleep: chosen'],
        ['L50 / L100', 'second stage, ±50 / ±100 epochs of the recording', '–', 'generated', '505 / 1,005', 'Sleep: separate'],
        ['mib', 'narrow mu / beta bands and their time course', 'in-channel', 'raw', '672', 'BCI: not chosen'],
        ['mip', 'Laplacians, mu / beta peak, hand / feet / tongue contrasts', 'cross (Laplacian)', 'raw', '300', 'BCI: not chosen'],
        ['tcsp', 'filter-bank CSP from the training subjects, in 1-s steps', 'cross (spatial)', 'generated', '1,008', 'BCI: not chosen'],
        ['crop5', '5 overlapping 3-s sub-windows, predictions averaged', '–', '–', '–', 'BCI: not chosen']]
table(s, ['Code', 'What it is', 'Channels', 'Raw / gen.', 'Size', 'Used'], rows, [1.1, 5.6, 1.5, 1.1, 1.0, 1.6], x=0.35, y=1.05, size=7)
takeaway(s, 'the chosen sleep setting adds 124 numbers per epoch (×5 with the ±2 neighbouring epochs) and a 105-input second stage '
         'to the per-dataset set.')

prs.save(OUT)
print('wrote', OUT)
