"""The 2026-12-11 deck: round 4 of the dDTF-GL improvement on BCI-IV-2a (xDAWN time-locked waveform, mirrored training trials,
shrinkage LDA) and the compute of the new settings. Base: first made from the 2026-12-10 deck (docs/reports/2026-12-10_ddtf-gl-sleep-bci/,
14 slides, left as it is) by reordering <p:sldIdLst> to its slides 1, 2, 3, 5, 6, 7, 4, 8, 9, 11, 12, 13, 14 and the pptx skill's clean.py;
since then this script's own earlier output. Shapes are found by name and every text, table and picture is rewritten. Numbers as
make_report_1211.py; revised the same day as the report (main result without augmentation, run and fold counts next to p).
usage: python make_deck_1211.py <repo> <figures dir (make_figs_1211.py)> <base.pptx> <out.pptx>"""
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
from summary_tables import DATASETS, MLABEL, SHORT, Tables, best_setting, fmt_mflops, fmt_p, head, load_flops, p_value  # noqa: E402

t = Tables(os.path.join(REPO, 'tools/folds/results'))
FS = os.path.join(REPO, 'methods/ddtf-gl/experiments/feature-search')
prs = Presentation(BASE)
S = list(prs.slides)
assert len(S) == 13, 'the base deck has 13 slides (made from the 12/10 deck, see the docstring)'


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


# ---------------- numbers (as make_report_1211.py) ----------------
R = json.load(open(os.path.join(REPO, 'tools/folds/results/improve_rounds.json')))
BC, SL = R['BCIC-IV-2a'], R['SleepEDF']
FSR = os.path.join(REPO, 'methods/ddtf-gl/experiments/feature-search/results')
FSL = os.path.join(REPO, 'methods/ddtf-gl/experiments/feature-search/logs')
sys.path.insert(0, os.path.join(REPO, 'methods/ddtf-gl/experiments/feature-search/code'))
from fs_flops import classifier as flops_clf, features as flops_feat  # noqa: E402
import numpy as np  # noqa: E402


def cand(D, rnd, name, tv=False):
    return next(c for c in D['rounds'][rnd]['candidates'] if c['name'] == name and c['trainval'] == tv)


def pfmt(p):
    return '–' if p is None else fmt_p(p)


def ch(x):
    return f'{x:+.3f}'.replace('-', '−')


def andlist(xs):
    xs = list(xs)
    return ' and '.join(xs) if len(xs) <= 2 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


def evidence(a, b):
    k = sorted(set(a) & set(b))
    d = np.array([a[x] - b[x] for x in k])
    folds = sorted({x.split('_')[1] for x in k}, key=int)
    return float(d.mean()), int((d > 0).sum()), len(d), [float(np.mean([a[x] - b[x] for x in k if x.split('_')[1] == f])) for f in folds]


MAIN, AUG = cand(BC, '4', 'xdn'), cand(BC, '4', 'xdn+mirror')
NET = {n['model']: n for n in BC['networks']}
CONF, ATC, EEGN = NET['conformer'], NET['bd-atcnet'], NET['eegnet']
SNEW = cand(SL, '2', 'slb+slp+stk10')
SNET = {n['model']: n for n in SL['networks']}
INNER = {r['outer_fold']: r['inner'] for r in (json.load(open(f)) for f in sorted(glob.glob(os.path.join(FSR, 'improve4', 'BCIC-IV-2a__fold*.json'))))}
NOAUG = ('base', 'xdn', 'lda')
CH_NOAUG = {k: max(NOAUG, key=lambda n: INNER[k][n]['score']) for k in INNER}
_mf = load_flops()
_xm = json.load(open(os.path.join(FSL, 'BCIC-IV-2a', 'improve4', 'fold000', 'xdn__s0', 'metrics.json')))
MAIN_MF = (sum(flops_feat('BCI-IV-2a', _xm['feat'].split('+'), ['xdn']).values()) + flops_clf(_xm)[0]) / 1e6
BEST = {ds: best_setting(t, ds) for ds in DATASETS}
BROW = {ds: next(x for x in BEST[ds][1] if x[7]) for ds in DATASETS if BEST[ds]}
_nest = [json.load(open(f)) for f in glob.glob(os.path.join(FSR, 'nested', '*.json'))]
nest_done = sum(1 for r in _nest if r.get('finished'))
first_now = [SHORT[ds] for ds in DATASETS if ds in BROW and (BROW[ds][0] == 1 or ds == 'SleepEDF')]
EV = {'prev': evidence(MAIN['runs'], BC['previous']['runs']), 'conf': evidence(MAIN['runs'], CONF['runs']),
      'atc': evidence(MAIN['runs'], ATC['runs']), 'eegn': evidence(MAIN['runs'], EEGN['runs']),
      'conf_atc': evidence(CONF['runs'], ATC['runs']), 'sleep': evidence(SNEW['runs'], SNET['lseqsleepnet']['runs'])}
UP = sum(1 for x in EV['prev'][3] if x > 0.0005)

# 1 title
set_text(S[0].shapes[0], 'Weekly Meeting: dDTF-GL on BCI-IV-2a — the Time-Locked Waveform Lifts It from Fifth to Third')
notes(S[0], 'Round 4 on BCI-IV-2a: an xDAWN time-locked waveform takes dDTF-GL from fifth to third on the networks\' training data '
      '(tied with ATCNet and EEGNet, below EEG Conformer); mirrored training trials, an augmentation the networks did not get, are '
      'reported apart; how strong the evidence is; compute of the new settings.')

# 2 status
s = S[1]
set_text(shape(s, 'Title'), 'Since 12/10: what ran')
set_text(shape(s, 'Subtitle'), 'Subject K-fold (same pinned folds and seeds); candidates fixed in advance, chosen per fold on non-test subjects')
table(s, ['Runs', 'Where', 'Status'],
      [['BCI-IV-2a round 4: xDAWN waveform, mirrored trials, shrinkage LDA', 'USC CARC (CPU)', 'complete (12/11)'],
       ['FLOPs of the new BCI-IV-2a and Sleep-EDF-78 settings', 'local', 'complete (12/11)'],
       ['Nested search', 'USC CARC (CPU)', f'{nest_done} of 52 folds; PhysioNet-MI resubmitted, SEED / SEED-V queued'],
       ['LOSO, remaining runs', 'mcl-server', 'paused (labmates)']],
      [3.4, 1.6, 1.9], size=8)
set_text(shape(s, 'Header'), 'What changed')
set_lead(shape(s, 'Findings'), [
    ('BCI-IV-2a:', f'5th → 3rd on the networks\' training data: {BC["previous"]["score"]:.3f} → {MAIN["score"]:.3f} (+ xDAWN), tied with '
     'ATCNet and EEGNet, below EEG Conformer (slides 4–6).'),
    ('With mirror augmentation:', f'{AUG["score"]:.3f}, reported apart (the networks had no augmentation).'),
    ('Evidence:', 'on BCI-IV-2a 9 runs are 3 independent folds; read p with the run counts (slide 7).'),
    ('Overall:', f'first on {len(first_now)} of 9 datasets, in the top three on all nine (slide 10).')])
takeaway(s, 'the missing piece on BCI-IV-2a was the time-locked waveform under spatial filters.')

# 3 why these candidates
s = S[2]
set_text(shape(s, 'Title'), 'Why these candidates')
set_text(shape(s, 'Subtitle'), 'From the dataset and the networks ranked above dDTF-GL; candidates fixed before any run')
table(s, ['Observation', 'Candidate'],
      [['Each trial is the 4 s after the arrow cue: part of the signal is time-locked; dDTF-GL\'s best feature is the slow '
        'waveform locked to it', 'xDAWN: spatial filters on the time-locked waveform'],
       ['EEGNet, EEG Conformer, ATCNet learn spatial filters on the filtered signal over time', 'xDAWN (filters from the training subjects)'],
       ['5 training subjects per fold; one more subject was the only thing that helped before', 'mirrored training trials (augmentation)'],
       ['Left-right symmetric montage; left / right hand are mirror classes', 'mirror: channels and hand labels swapped'],
       ['XGBoost tuning did not help', 'shrinkage LDA as the final classifier']],
      [4.3, 2.6], size=7.5)
set_text(shape(s, 'Header'), 'Rules (as every round)')
set_lead(shape(s, 'Findings'), [
    ('Main result:', 'training subjects only and no augmentation, as the networks.'),
    ('Choosing:', 'each fold chooses by 3-fold CV over its non-test subjects; every candidate reported.'),
    ('Side results:', 'mirror augmentation; training + validation subjects.'),
    ('No in-sample templates:', 'a training trial is compared with class templates that leave out its own subject.')])
takeaway(s, 'the candidates follow from the data and from what the networks above share.')

# 4 round 4 candidates
s = S[3]
set_text(shape(s, 'Title'), 'BCI-IV-2a round 4: the candidates')
set_text(shape(s, 'Subtitle'), 'Balanced accuracy, subject K-fold (3 folds × 3 seeds); change and p vs the per-dataset set; rank alone')
rows = []
for n in ('base', 'xdn', 'lda', 'mirror', 'xdn+mirror'):
    c = cand(BC, '4', n)
    rows.append(['per-dataset set (previous)' if n == 'base' else c['label'].replace(' (augmentation)', ''), 'yes' if 'mirror' in n else 'no',
                 f'{c["score"]:.3f}', '–' if n == 'base' else f'{ch(c["change"])} ({pfmt(c["p_base"])})',
                 f'{c["rank"][0]} / {c["rank"][1]}' if 'mirror' not in n else f'({c["rank"][0]} / {c["rank"][1]})',
                 str(sum(1 for k in CH_NOAUG if CH_NOAUG[k] == n)) if 'mirror' not in n else '–'])
table(s, ['Candidate', 'Augm.', 'Bal. acc.', 'Change (p)', 'Rank', 'Chosen'], rows, [2.6, 0.5, 0.65, 1.25, 0.55, 0.55], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Without augmentation every fold chose + xDAWN', '(inner κ ' + ', '.join(f'{INNER[k]["xdn"]["score"]:.2f} vs {INNER[k]["base"]["score"]:.2f}'
                                                          for k in sorted(INNER)) + ' for the set alone).'),
    ('+ xDAWN:', f'{ch(MAIN["change"])} ({pfmt(MAIN["p_base"])}), higher in {EV["prev"][1]} of {EV["prev"][2]} runs, {UP} of '
     f'{len(EV["prev"][3])} folds.'),
    ('Mirror (augmentation, apart):', f'adds {ch(AUG["score"] - MAIN["score"])} on top; shrinkage LDA: no gain.')])
takeaway(s, 'the first round in which a candidate beat the per-dataset set in every fold\'s inner CV.')

# 5 vs networks
s = S[4]
set_text(shape(s, 'Title'), 'BCI-IV-2a: third, tied with ATCNet and EEGNet')
set_text(shape(s, 'Subtitle'), 'Balanced accuracy; Wilcoxon p against dDTF-GL + xDAWN over the 9 (seed, fold) runs; runs where dDTF-GL scored higher')
rows = [['dDTF-GL + xDAWN (main)', f'{MAIN["score"]:.3f}', '–', '–']]
for n in BC['networks']:
    e = evidence(MAIN['runs'], n['runs'])
    rows.append([n['label'], f'{n["score"]:.3f}', pfmt(MAIN['p_top'][n['model']]), f'{e[1]} of {e[2]}'])
rows.append(['dDTF-GL, previous', f'{BC["previous"]["score"]:.3f}', pfmt(MAIN['p_base']), f'{EV["prev"][1]} of {EV["prev"][2]}'])
rows.sort(key=lambda r: -float(r[1]))
table(s, ['Method', 'Bal. acc.', 'p vs + xDAWN', 'Runs dDTF-GL higher'], rows, [2.75, 0.75, 1.15, 1.3], size=7)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Tied:', f'ATCNet ({pfmt(MAIN["p_top"]["bd-atcnet"])}), EEGNet ({pfmt(MAIN["p_top"]["eegnet"])}).'),
    ('Below:', f'EEG Conformer ({pfmt(MAIN["p_top"]["conformer"])}; lower in {EV["conf"][2] - EV["conf"][1]} of {EV["conf"][2]} runs).'),
    ('Before:', f'5th, clearly below EEG Conformer ({pfmt(BC["previous"]["p_top"]["conformer"])}).'),
    ('With mirror (apart):', f'{AUG["score"]:.3f}, level with EEG Conformer ({pfmt(AUG["p_top"]["conformer"])}).')])
takeaway(s, 'on the networks\' training data dDTF-GL now ranks with the motor-imagery networks, behind EEG Conformer.')

# 6 figure
s = S[5]
set_text(shape(s, 'Title'), 'BCI-IV-2a: every method, and where dDTF-GL gains')
set_text(shape(s, 'Subtitle'), 'Balanced accuracy of every method (networks grey); recall per class on the test subjects, previous vs + xDAWN')
picture(s, os.path.join(FIGS, 'fig_bci_wide.png'))
rb, rn = cand(BC, '4', 'base')['recall'], MAIN['recall']
set_text(shape(s, 'Header'), 'Findings')
set_lead(shape(s, 'Findings'), [
    ('Every class gains:', ', '.join(f'{k.replace(" hand", "")} {rn[k] - rb[k]:+.2f}' for k in rb) + '.'),
    ('Orange:', 'the main result, no augmentation.'),
    ('Hatched:', 'with mirrored training trials, an augmentation the networks did not get; not ranked.')])
takeaway(s, 'the gain is broad, not one class.')

# 7 evidence
s = S[6]
set_text(shape(s, 'Title'), 'How strong the evidence is')
set_text(shape(s, 'Subtitle'), 'Behind the p-values: runs where the first scored higher and per-fold means (BCI: 9 runs = 3 folds × 3 seeds)')
rows = [['BCI: + xDAWN − previous', EV['prev'], pfmt(MAIN['p_base'])], ['BCI: + xDAWN − EEG Conformer', EV['conf'], pfmt(MAIN['p_top']['conformer'])],
        ['BCI: + xDAWN − ATCNet', EV['atc'], pfmt(MAIN['p_top']['bd-atcnet'])], ['BCI: + xDAWN − EEGNet', EV['eegn'], pfmt(MAIN['p_top']['eegnet'])],
        ['BCI: EEG Conformer − ATCNet', EV['conf_atc'], fmt_p(p_value('BCIC-IV-2a', 'kfold', t.res[('BCIC-IV-2a', 'kfold', 'conformer')],
                                                                   t.res[('BCIC-IV-2a', 'kfold', 'bd-atcnet')], t.per_run))],
        ['Sleep: new dDTF-GL − L-SeqSleepNet', EV['sleep'], pfmt(SNEW['p_top']['lseqsleepnet'])]]
table(s, ['Comparison', 'Mean', 'Runs', 'Per fold', 'p'],
      [[r[0], ch(r[1][0]), f'{r[1][1]} / {r[1][2]}', ', '.join(ch(x) for x in r[1][3]) if len(r[1][3]) <= 3 else
        f'{sum(1 for x in r[1][3] if x > 0)} of {len(r[1][3])} > 0', r[2]] for r in rows],
      [2.55, 0.6, 0.55, 1.75, 0.75], size=7)
set_text(shape(s, 'Header'), 'How to read it')
set_lead(shape(s, 'Findings'), [
    ('Same test as everyone:', 'the networks\' p-values are computed the same way.'),
    ('BCI-IV-2a: 3 independent folds,', 'smallest possible p 0.004; "level" means too few runs to tell, not equal.'),
    ('Adaptive rounds:', 'ideas were guided by earlier test results; the networks ran once. Confirm on untouched data.'),
    ('The cue:', 'the time-locked waveform is partly the response to the arrow, for every model.')])
takeaway(s, 'a real gain on BCI-IV-2a, but its ranking against the networks is suggestive, not settled.')

# 8 compute
s = S[7]
set_text(shape(s, 'Title'), 'Compute: inference FLOPs per sample')
set_text(shape(s, 'Subtitle'), 'MFLOPs per BCI-IV-2a trial and per Sleep-EDF-78 epoch (tools/count_flops.py, tools/flops_gl.py)')
rows = [['BCI-IV-2a', 'dDTF-GL, previous', fmt_mflops(_mf('BCIC-IV-2a', 'ddtf-gl-pd'))],
        ['BCI-IV-2a', 'dDTF-GL + xDAWN (main; upper bound)', fmt_mflops(MAIN_MF)],
        ['BCI-IV-2a', 'dDTF-GL + xDAWN + mirror (augmentation)', fmt_mflops(_mf('BCIC-IV-2a', 'ddtf-gl-pdx4'))]]
rows += [['BCI-IV-2a', NET[m]['label'], fmt_mflops(_mf('BCIC-IV-2a', m))] for m in ('eegnet', 'bd-atcnet', 'conformer')]
rows += [['Sleep-EDF-78', 'dDTF-GL, new (12/10)', fmt_mflops(_mf('SleepEDF', 'ddtf-gl-pdx2'))],
         ['Sleep-EDF-78', 'L-SeqSleepNet', fmt_mflops(_mf('SleepEDF', 'lseqsleepnet'))]]
table(s, ['Setting', 'Model', 'MFLOPs'], rows, [1.3, 3.6, 1.0], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('BCI-IV-2a:', f'{fmt_mflops(MAIN_MF)} at most, below every network it ties with; the xDAWN features cost 1.4, the rest is the RBF SVM '
     'projection counted with every training trial as a support vector.'),
    ('Sleep-EDF-78:', 'the scoring-rule features (5.8) dominate; only L-SeqSleepNet and DGCNN are cheaper.')])
takeaway(s, 'the new settings stay cheaper than the networks they match.')

# 9 every round
s = S[8]
set_text(shape(s, 'Title'), 'Every round on BCI-IV-2a')
set_text(shape(s, 'Subtitle'), 'Each candidate (training subjects only) against the per-dataset set (0.501)')
rows = []
for rnd, names in (('2', ['mib', 'mip']), ('3', ['tcsp', 'crop5']), ('4', ['xdn', 'lda', 'mirror', 'xdn+mirror'])):
    for n in names:
        c = cand(BC, rnd, n)
        rows.append([rnd, c['label'].replace(' (augmentation)', '') + (' (augm.)' if 'mirror' in n else ''), f'{c["score"]:.3f}',
                     f'{ch(c["change"])} ({pfmt(c["p_base"])})'])
table(s, ['Round', 'Candidate', 'Bal. acc.', 'Change (p)'], rows, [0.55, 3.6, 0.7, 1.4], size=7)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Rounds 2–3 (power features):', 'bands, physiology contrasts, time-resolved CSP: within noise or worse.'),
    ('Round 4 (time-locked waveform):', 'the first gain, chosen in every fold.'),
    ('Lesson:', 'the networks\' edge here was the waveform under spatial filters, not the power spectrum.')])
takeaway(s, 'it took finding what the networks actually use, not more of what dDTF-GL already had.')

# 10 best per dataset
s = S[9]
set_text(shape(s, 'Title'), 'The best dDTF-GL setting per dataset, now')
set_text(shape(s, 'Subtitle'), 'Rank alone with the other methods, without augmentation; best setting from 12/08 and the changes since')
rows = []
for ds in DATASETS:
    if ds not in BROW:
        continue
    r = BROW[ds]
    now = {'BCIC-IV-2a': f'{MAIN["score"]:.3f} ({MAIN["rank"][0]} / {MAIN["rank"][1]})', 'SleepEDF': f'{SNEW["score"]:.3f} ({SNEW["rank"][0]} / {SNEW["rank"][1]})'}.get(ds, '–')
    rows.append([SHORT[ds], MLABEL[r[2]].replace('dDTF-GL per-dataset set, extended', 'per-dataset, ext.').replace('dDTF-GL ', ''),
                 f'{r[5]:.3f} ({r[0]} / {r[1]})', now])
table(s, ['Setting', 'Best setting (12/08)', 'Score (rank)', 'Now'], rows, [1.3, 1.9, 1.3, 1.4], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    (f'First on {len(first_now)} of 9:', andlist(first_now) + '.'),
    ('Top three on all nine:', 'MentalArithmetic 2nd, PhysioNet-MI and BCI-IV-2a 3rd.')])
takeaway(s, 'a no-network chain with the right features is in the top three on every dataset of the review.')

# 11 conclusion
s = S[10]
set_text(shape(s, 'Subtitle'), 'BCI-IV-2a: fifth to third with the time-locked waveform; dDTF-GL in the top three everywhere')
finds = [sh for sh in s.shapes if sh.name.startswith('Findings')]
set_lead(finds[0], [
    ('BCI-IV-2a:', f'+ xDAWN {MAIN["score"]:.3f} on the networks\' training data: 3rd, tied with ATCNet and EEGNet, below EEG Conformer.'),
    ('Why:', 'the networks\' edge was the time-locked waveform under spatial filters; power features never closed it.'),
    ('Evidence:', '3 independent folds and adaptive rounds: suggestive, not settled.'),
    ('Apart:', f'with mirror augmentation {AUG["score"]:.3f}.')])
set_lead(finds[1], [
    ('Confirm:', 'run the final pipelines unchanged on untouched data (BCI-IV-2b; another sleep dataset).'),
    ('Nested search:', 'finish PhysioNet-MI, SEED, SEED-V; then the cost-aware choices.'),
    ('Tables:', 'carry the new BCI-IV-2a and Sleep-EDF-78 settings into the summary tables.'),
    ('Optional:', 'networks with mirrored trials, if the augmented line should be ranked.')])
takeaway(s, 'with features that match what the data carries, the no-network chain keeps up with the networks on every dataset.')

# 12 appendix
s = S[11]
set_text(shape(s, 'Title'), 'Appendix: what round 4 added')
set_text(shape(s, 'Subtitle'), 'Descriptions: report Appendix A; checks: mirrored asymmetry = −original, mirrored waveforms = channel-swapped originals')
drop(s, 'Header', 'Findings')
rows = [['erp', 'time-locked waveform, 0.5–12 Hz at 25 Hz, per channel', 'raw', '2,100', 'input of xdn'],
        ['xdn', 'xDAWN: 2 spatial filters per class from the training subjects; 8 filtered time courses; template correlations '
         '(own subject left out for training trials)', 'generated', '836', 'main result (3 of 3)'],
        ['mirror', 'training trials added left-right mirrored, hand labels swapped; never at test', 'augmentation', '2× trials',
         'reported apart'],
        ['lda', 'shrinkage LDA instead of XGBoost as the final classifier', '–', '–', 'not chosen']]
table(s, ['Code', 'What it is', 'Raw / gen.', 'Size', 'Used'], rows, [1.1, 7.2, 1.4, 1.1, 1.6], x=0.35, y=1.05, size=7.5)
takeaway(s, 'one generated block in the main result; the augmentation is reported apart.')

prs.save(OUT)
print('wrote', OUT)
