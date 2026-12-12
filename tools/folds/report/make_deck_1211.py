"""The 2026-12-11 deck: round 4 of the dDTF-GL improvement on BCI-IV-2a (xDAWN time-locked waveform, mirrored training trials,
shrinkage LDA) and the compute of the new settings. Base: first made from the 2026-12-10 deck (docs/reports/2026-12-10_ddtf-gl-sleep-bci/,
14 slides, left as it is) by reordering <p:sldIdLst> to its slides 1, 2, 3, 5, 6, 7, 4, 8, 9, 11, 12, 13, 14 and the pptx skill's clean.py;
since then this script's own earlier output. Shapes are found by name and every text, table and picture is rewritten. Numbers as
make_report_1211.py. usage: python make_deck_1211.py <repo> <figures dir (make_figs_1211.py)> <base.pptx> <out.pptx>"""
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
from summary_tables import DATASETS, MLABEL, SHORT, Tables, best_setting, fmt_mflops, fmt_p, head, load_flops  # noqa: E402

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


def cand(D, rnd, name, tv=False):
    return next(c for c in D['rounds'][rnd]['candidates'] if c['name'] == name and c['trainval'] == tv)


def pfmt(p):
    return '–' if p is None else fmt_p(p)


def ch(x):
    return f'{x:+.3f}'.replace('-', '−')


def andlist(xs):
    xs = list(xs)
    return ' and '.join(xs) if len(xs) <= 2 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


NEW, XDN, MIR = cand(BC, '4', 'xdn+mirror'), cand(BC, '4', 'xdn'), cand(BC, '4', 'mirror')
NEW_TV = cand(BC, '4', 'xdn+mirror', True)
NET = {n['model']: n for n in BC['networks']}
CONF, ATC = NET['conformer'], NET['bd-atcnet']
SNEW = cand(SL, '2', 'slb+slp+stk10')
INNER = {r['outer_fold']: r['inner'] for r in (json.load(open(f)) for f in sorted(glob.glob(os.path.join(FSR, 'improve4', 'BCIC-IV-2a__fold*.json'))))}
_mf = load_flops()
BEST = {ds: best_setting(t, ds) for ds in DATASETS}
BROW = {ds: next(x for x in BEST[ds][1] if x[7]) for ds in DATASETS if BEST[ds]}
_nest = [json.load(open(f)) for f in glob.glob(os.path.join(FSR, 'nested', '*.json'))]
nest_done = sum(1 for r in _nest if r.get('finished'))
first_now = [SHORT[ds] for ds in DATASETS if ds in BROW and (BROW[ds][0] == 1 or ds == 'SleepEDF')]

# 1 title
set_text(S[0].shapes[0], 'Weekly Meeting: dDTF-GL on BCI-IV-2a — the Time-Locked Waveform Closes the Gap to the Networks')
notes(S[0], 'Round 4 on BCI-IV-2a: an xDAWN time-locked waveform and mirrored training trials take dDTF-GL from fifth to second, level '
      'with EEG Conformer, ATCNet and EEGNet; compute of the new settings; dDTF-GL now in the top three on all nine datasets.')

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
    ('BCI-IV-2a:', f'5th → 2nd, {BC["previous"]["score"]:.3f} → {NEW["score"]:.3f}, level with EEG Conformer, ATCNet and EEGNet (slides 4–6).'),
    ('Without augmentation:', f'the xDAWN waveform alone, {XDN["score"]:.3f}, 3rd (slide 7).'),
    ('Compute:', f'{fmt_mflops(_mf("BCIC-IV-2a", "ddtf-gl-pdx4"))} MFLOPs per trial at most; Sleep-EDF-78 setting '
     f'{fmt_mflops(_mf("SleepEDF", "ddtf-gl-pdx2"))} per epoch (slide 8).'),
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
       ['5 training subjects per fold; one more subject was the only thing that helped before', 'mirrored training trials'],
       ['Left-right symmetric montage; left / right hand are mirror classes', 'mirror: channels and hand labels swapped'],
       ['XGBoost tuning did not help', 'shrinkage LDA as the final classifier']],
      [4.3, 2.6], size=7.5)
set_text(shape(s, 'Header'), 'Rules (as every round)')
set_lead(shape(s, 'Findings'), [
    ('Training data:', 'every ranked model trains on the fold\'s training subjects; mirrored trials come only from them.'),
    ('Choosing:', 'each fold chooses by 3-fold CV over its non-test subjects; every candidate reported.'),
    ('No in-sample templates:', 'a training trial is compared with class templates that leave out its own subject.')])
takeaway(s, 'the candidates follow from the data and from what the networks above share.')

# 4 round 4 candidates
s = S[3]
set_text(shape(s, 'Title'), 'BCI-IV-2a round 4: the candidates')
set_text(shape(s, 'Subtitle'), 'Balanced accuracy, subject K-fold (3 folds × 3 seeds); change and p vs the per-dataset set; rank alone')
rows = []
for n in ('base', 'xdn', 'mirror', 'xdn+mirror', 'lda'):
    c = cand(BC, '4', n)
    rows.append(['per-dataset set (previous)' if n == 'base' else c['label'].replace(' (augmentation)', ''), f'{c["score"]:.3f}',
                 '–' if n == 'base' else f'{ch(c["change"])} ({pfmt(c["p_base"])})', f'{c["rank"][0]} / {c["rank"][1]}',
                 str(BC['rounds']['4']['chosen'].get(n, 0))])
table(s, ['Candidate', 'Bal. acc.', 'Change (p)', 'Rank', 'Chosen'], rows, [2.85, 0.65, 1.3, 0.55, 0.6], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Every fold chose xDAWN + mirror', '(inner κ per fold: ' + ', '.join(f'{INNER[k]["xdn+mirror"]["score"]:.2f} vs {INNER[k]["base"]["score"]:.2f}'
                                         for k in sorted(INNER)) + ' for the set alone).'),
    ('The waveform does most of the work:', f'xDAWN alone {ch(XDN["change"])} ({pfmt(XDN["p_base"])}); mirror alone '
     f'{ch(MIR["change"])} ({pfmt(MIR["p_base"])}).'),
    ('Shrinkage LDA:', 'no gain; the classifier is not the bottleneck here either.')])
takeaway(s, 'the first round in which the candidates beat the per-dataset set in every fold.')

# 5 vs networks
s = S[4]
set_text(shape(s, 'Title'), 'BCI-IV-2a: level with the three networks above')
set_text(shape(s, 'Subtitle'), 'Balanced accuracy; Wilcoxon p of each method against the two new dDTF-GL settings over the (seed, fold) runs')
rows = [['dDTF-GL + xDAWN + mirror (chosen)', f'{NEW["score"]:.3f}', '–', '–'], ['dDTF-GL + xDAWN (no augmentation)', f'{XDN["score"]:.3f}', '–', '–']]
rows += [[n['label'], f'{n["score"]:.3f}', pfmt(NEW['p_top'][n['model']]), pfmt(XDN['p_top'][n['model']])] for n in BC['networks']]
rows.append(['dDTF-GL, previous', f'{BC["previous"]["score"]:.3f}', pfmt(NEW['p_base']), pfmt(XDN['p_base'])])
rows.sort(key=lambda r: -float(r[1]))
table(s, ['Method', 'Bal. acc.', 'p vs + mirror', 'p vs xDAWN only'], rows, [2.75, 0.75, 1.15, 1.2], size=7)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Nominally 2nd:', f'{NEW["score"]:.4f} vs ATCNet {ATC["score"]:.4f}; level with EEG Conformer ({pfmt(NEW["p_top"]["conformer"])}), '
     f'ATCNet ({pfmt(NEW["p_top"]["bd-atcnet"])}), EEGNet ({pfmt(NEW["p_top"]["eegnet"])}).'),
    ('Before:', f'clearly below EEG Conformer ({pfmt(BC["previous"]["p_top"]["conformer"])}).'),
    ('xDAWN only:', f'3rd, level with ATCNet and EEGNet, still below EEG Conformer ({pfmt(XDN["p_top"]["conformer"])}).')])
takeaway(s, 'dDTF-GL is no longer distinguishable from the best motor-imagery networks here.')

# 6 figure
s = S[5]
set_text(shape(s, 'Title'), 'BCI-IV-2a: every method, and where dDTF-GL gains')
set_text(shape(s, 'Subtitle'), 'Balanced accuracy of every method (networks grey); recall per class on the test subjects, previous vs chosen')
picture(s, os.path.join(FIGS, 'fig_bci_wide.png'))
rb, rn = cand(BC, '4', 'base')['recall'], NEW['recall']
set_text(shape(s, 'Header'), 'Findings')
set_lead(shape(s, 'Findings'), [
    ('Every class gains:', ', '.join(f'{k.replace(" hand", "")} {rn[k] - rb[k]:+.2f}' for k in rb) + '.'),
    ('Largest:', 'the two hands, which the mirrored trials pair up.'),
    ('Hatched:', 'with mirrored training trials, an augmentation the networks did not get.')])
takeaway(s, 'the gain is broad, not one class.')

# 7 fairness
s = S[6]
set_text(shape(s, 'Title'), 'Fairness and caveats')
set_text(shape(s, 'Subtitle'), 'What the comparison credits, and what the time-locked waveform contains')
table(s, ['Point', 'What it means'],
      [['Augmentation', f'mirrored trials are data the networks\' shared trainer did not use; without them {XDN["score"]:.3f} (3rd)'],
       ['Strict comparison', 'train the networks with mirrored trials too (7 networks × 3 folds × 3 seeds, GPU)'],
       ['Time-locked content', 'the window starts at the arrow cue: the response to the arrow and eye movements, for every model'],
       ['Side result', f'trained on training + validation subjects: {NEW_TV["score"]:.3f}, nominally first (not ranked)']],
      [1.6, 5.3], size=8)
set_text(shape(s, 'Header'), 'How to report it')
set_lead(shape(s, 'Findings'), [
    ('Main line:', f'{NEW["score"]:.3f} with mirror augmentation, labelled as such.'),
    ('Equal-data line:', f'{XDN["score"]:.3f} with the xDAWN waveform alone.'),
    ('Paper:', 'BCI-IV-2a scores partly reflect the cue response, for every model.')])
takeaway(s, 'report both lines; the waveform alone already lifts dDTF-GL from 5th to 3rd.')

# 8 compute
s = S[7]
set_text(shape(s, 'Title'), 'Compute: inference FLOPs per sample')
set_text(shape(s, 'Subtitle'), 'MFLOPs per BCI-IV-2a trial and per Sleep-EDF-78 epoch (tools/count_flops.py, tools/flops_gl.py)')
rows = [['BCI-IV-2a', 'dDTF-GL, previous', fmt_mflops(_mf('BCIC-IV-2a', 'ddtf-gl-pd'))],
        ['BCI-IV-2a', 'dDTF-GL + xDAWN + mirror (upper bound)', fmt_mflops(_mf('BCIC-IV-2a', 'ddtf-gl-pdx4'))]]
rows += [['BCI-IV-2a', NET[m]['label'], fmt_mflops(_mf('BCIC-IV-2a', m))] for m in ('eegnet', 'bd-atcnet', 'conformer')]
rows += [['Sleep-EDF-78', 'dDTF-GL, new (12/10)', fmt_mflops(_mf('SleepEDF', 'ddtf-gl-pdx2'))],
         ['Sleep-EDF-78', 'L-SeqSleepNet', fmt_mflops(_mf('SleepEDF', 'lseqsleepnet'))],
         ['Sleep-EDF-78', 'DeepSleepNet (bd)', fmt_mflops(_mf('SleepEDF', 'bd-deepsleepnet'))]]
table(s, ['Setting', 'Model', 'MFLOPs'], rows, [1.3, 3.6, 1.0], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('BCI-IV-2a:', 'below every network it ties with; the xDAWN features cost 1.4 MFLOPs, the rest is the RBF SVM projection counted with '
     'every (doubled) training trial as a support vector.'),
    ('Sleep-EDF-78:', 'the scoring-rule features (5.8) dominate; only L-SeqSleepNet and DGCNN are cheaper.'),
    ('Mirroring:', 'training only, no inference cost.')])
takeaway(s, 'both new settings stay cheaper than the networks they match or beat, but for L-SeqSleepNet.')

# 9 every round on BCI
s = S[8]
set_text(shape(s, 'Title'), 'Every round on BCI-IV-2a')
set_text(shape(s, 'Subtitle'), 'Each candidate (training subjects only) against the per-dataset set (0.501); folds that chose it')
rows = []
for rnd, names in (('2', ['mib', 'mip']), ('3', ['tcsp', 'crop5']), ('4', ['xdn', 'mirror', 'xdn+mirror', 'lda'])):
    for n in names:
        c = cand(BC, rnd, n)
        rows.append([rnd, c['label'].replace(' (augmentation)', ''), f'{c["score"]:.3f}', f'{ch(c["change"])} ({pfmt(c["p_base"])})',
                     str(BC['rounds'][rnd]['chosen'].get(n, 0))])
table(s, ['Round', 'Candidate', 'Bal. acc.', 'Change (p)', 'Chosen'], rows, [0.55, 3.1, 0.7, 1.3, 0.6], size=7)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Rounds 2–3 (power features):', 'bands, physiology contrasts, time-resolved CSP: within noise or worse.'),
    ('Round 4 (time-locked waveform):', 'the first gain, chosen in every fold.'),
    ('Lesson:', 'the networks\' edge here was the waveform under spatial filters, not the power spectrum.')])
takeaway(s, 'it took finding what the networks actually use, not more of what dDTF-GL already had.')

# 10 best per dataset
s = S[9]
set_text(shape(s, 'Title'), 'The best dDTF-GL setting per dataset, now')
set_text(shape(s, 'Subtitle'), 'Rank alone with the other methods; best setting from 12/08 and the changes since')
rows = []
for ds in DATASETS:
    if ds not in BROW:
        continue
    r = BROW[ds]
    now = {'BCIC-IV-2a': f'{NEW["score"]:.3f} ({NEW["rank"][0]} / {NEW["rank"][1]})', 'SleepEDF': f'{SNEW["score"]:.3f} ({SNEW["rank"][0]} / {SNEW["rank"][1]})'}.get(ds, '–')
    rows.append([SHORT[ds], MLABEL[r[2]].replace('dDTF-GL per-dataset set, extended', 'per-dataset, ext.').replace('dDTF-GL ', ''),
                 f'{r[5]:.3f} ({r[0]} / {r[1]})', now])
table(s, ['Setting', 'Best setting (12/08)', 'Score (rank)', 'Now'], rows, [1.3, 1.9, 1.3, 1.4], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    (f'First on {len(first_now)} of 9:', andlist(first_now) + '.'),
    ('Top three on all nine:', 'BCI-IV-2a 2nd (level with the first), MentalArithmetic 2nd, PhysioNet-MI 3rd.')])
takeaway(s, 'a no-network chain with the right features is in the top three on every dataset of the review.')

# 11 conclusion
s = S[10]
set_text(shape(s, 'Subtitle'), 'BCI-IV-2a: fifth to second with the time-locked waveform; dDTF-GL in the top three everywhere')
finds = [sh for sh in s.shapes if sh.name.startswith('Findings')]
set_lead(finds[0], [
    ('BCI-IV-2a:', f'xDAWN waveform + mirrored trials {NEW["score"]:.3f}, level with EEG Conformer, ATCNet, EEGNet; waveform alone '
     f'{XDN["score"]:.3f} (3rd).'),
    ('Why:', 'the networks\' edge was the time-locked waveform under spatial filters; power features never closed it.'),
    ('Caveats:', 'mirroring is augmentation the networks did not get; the waveform partly reflects the arrow cue, for every model.')])
set_lead(finds[1], [
    ('Strict BCI comparison:', 'train the networks with mirrored trials too (GPU).'),
    ('Nested search:', 'finish PhysioNet-MI, SEED, SEED-V; then the cost-aware choices.'),
    ('Tables:', 'carry the new BCI-IV-2a and Sleep-EDF-78 settings into the summary tables and the nested search.'),
    ('LOSO:', 'resume on mcl-server when labmates no longer need its CPUs.')])
takeaway(s, 'with features that match what the data carries, the no-network chain keeps up with the networks on every dataset.')

# 12 appendix
s = S[11]
set_text(shape(s, 'Title'), 'Appendix: what round 4 added')
set_text(shape(s, 'Subtitle'), 'Descriptions: report Appendix A; checks: mirrored asymmetry = −original, mirrored waveforms = channel-swapped originals')
drop(s, 'Header', 'Findings')
rows = [['erp', 'time-locked waveform, 0.5–12 Hz at 25 Hz, per channel', 'raw', '2,100', 'input of xdn'],
        ['xdn', 'xDAWN: 2 spatial filters per class from the training subjects; 8 filtered time courses; template correlations '
         '(own subject left out for training trials)', 'generated', '836', 'chosen (3 of 3)'],
        ['mirror', 'training trials added left-right mirrored, hand labels swapped; never at test', 'augmentation', '2× trials',
         'chosen (3 of 3)'],
        ['lda', 'shrinkage LDA instead of XGBoost as the final classifier', '–', '–', 'not chosen']]
table(s, ['Code', 'What it is', 'Raw / gen.', 'Size', 'Used'], rows, [1.1, 7.2, 1.4, 1.1, 1.6], x=0.35, y=1.05, size=7.5)
takeaway(s, 'one generated block and one augmentation; the per-dataset set\'s own features are unchanged.')

prs.save(OUT)
print('wrote', OUT)
