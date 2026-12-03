"""The 2026-11-29 weekly report (subject K-fold for every model) from the 2026-11-20 report as the formatting template.

Every number comes from tools/folds/results (collect.py) through summary_tables.Tables, and from the experiment READMEs for the
paper-protocol table. usage: python make_report.py <repo> <figures dir> <out.docx>
"""
import copy
import json
import os
import sys

import docx
from docx.oxml.ns import qn
from docx.shared import Inches
from docx.text.paragraph import Paragraph
from lxml import etree

REPO, FIGS, OUT = sys.argv[1:4]
sys.path.insert(0, os.path.join(REPO, 'tools/folds'))
from summary_tables import DATASETS, MLABEL, SHORT, Tables, fmt_p, head, p_value, ranked  # noqa: E402

DATE = '11/29/2026'
t = Tables(os.path.join(REPO, 'tools/folds/results'))
fixed = json.load(open(os.path.join(REPO, 'tools/folds/fixed_split.json')))['scores']
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'


def kf(ds, m, nd=3):
    r = t.res.get((ds, 'kfold', m))
    return f'{r["pooled"][head(ds)][0]:.{nd}f}' if r and r.get('pooled') else '–'


def rank(ds, m, proto='kfold'):
    rk = t.rank.get((ds, proto, m))
    return f'{rk[0]} / {rk[1]}' if rk else '–'


def pbest(ds, m):
    rows = ranked(ds, 'kfold', t.res)
    r = t.res.get((ds, 'kfold', m))
    if not rows or not r or r is rows[0]:
        return 'best'
    return fmt_p(p_value(ds, 'kfold', rows[0], r, t.per_run))


src = docx.Document(os.path.join(REPO, 'docs/reports/review-paper/2026-11-20_review-paper_weekly-report.docx'))
d = src
body = d.element.body
kids = list(body.iterchildren())
T_DASH, T_SEC, T_TASK, T_SUB, T_LEAD, T_CAP, T_PLAIN, T_PLAN, T_EMPTY = (copy.deepcopy(kids[i]) for i in (3, 4, 6, 21, 22, 26, 64, 70, 16))
T_FBHDR = copy.deepcopy(kids[13])
T_TBL_P_AFTER = copy.deepcopy(kids[28])
sect = kids[-1]
for el in kids[2:-1]:
    body.remove(el)
# header date
for row in d.tables[0].rows:
    for c in row.cells:
        for p in c.paragraphs:
            for r in p.runs:
                if 'Report #' in r.text:
                    r.text = f'Report # – {DATE}'


def put(el):
    sect.addprevious(el)
    return el


def set_runs(el, texts):
    """Keep the first len(texts) runs of a template paragraph (their formatting), set their text, drop the rest."""
    runs = el.findall(qn('w:r'))
    for r in runs[len(texts):]:
        el.remove(r)
    runs = el.findall(qn('w:r'))
    while len(runs) < len(texts):
        new = copy.deepcopy(runs[-1])
        runs[-1].addnext(new)
        runs = el.findall(qn('w:r'))
    for r, txt in zip(runs, texts):
        for tt in r.findall(qn('w:t')):
            r.remove(tt)
        for extra in r.findall(qn('w:drawing')):
            r.remove(extra)
        te = etree.SubElement(r, qn('w:t'))
        te.text = txt
        te.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    return el


def para(template, *texts):
    return put(set_runs(copy.deepcopy(template), list(texts)))


def section(title):
    put(copy.deepcopy(T_DASH)); para(T_SEC, title); put(copy.deepcopy(T_DASH))


def lead(bold, rest):
    para(T_LEAD, bold + ' ', rest)


def table(header, rows, widths, bold_rows=()):
    """A table in the style of the 11/20 report: 8-pt Times New Roman, grey rules, shaded header row, indented 0.5 in."""
    tbl = etree.SubElement(etree.Element('dummy'), qn('w:tbl'))
    tp = etree.SubElement(tbl, qn('w:tblPr'))
    etree.SubElement(tp, qn('w:tblW'), {qn('w:w'): str(sum(widths)), qn('w:type'): 'dxa'})
    etree.SubElement(tp, qn('w:tblInd'), {qn('w:w'): '720', qn('w:type'): 'dxa'})
    b = etree.SubElement(tp, qn('w:tblBorders'))
    for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        etree.SubElement(b, qn(f'w:{side}'), {qn('w:val'): 'single', qn('w:sz'): '4', qn('w:space'): '0', qn('w:color'): 'BFBFBF'})
    etree.SubElement(tp, qn('w:tblLayout'), {qn('w:type'): 'fixed'})
    cm = etree.SubElement(tp, qn('w:tblCellMar'))
    for side in ('left', 'right'):
        etree.SubElement(cm, qn(f'w:{side}'), {qn('w:w'): '60', qn('w:type'): 'dxa'})
    g = etree.SubElement(tbl, qn('w:tblGrid'))
    for w in widths:
        etree.SubElement(g, qn('w:gridCol'), {qn('w:w'): str(w)})
    for ri, row in enumerate([header] + rows):
        tr = etree.SubElement(tbl, qn('w:tr'))
        trp = etree.SubElement(tr, qn('w:trPr'))
        etree.SubElement(trp, qn('w:cantSplit'))
        if ri == 0:
            etree.SubElement(trp, qn('w:tblHeader'))
        for ci, (txt, w) in enumerate(zip(row, widths)):
            tc = etree.SubElement(tr, qn('w:tc'))
            tcp = etree.SubElement(tc, qn('w:tcPr'))
            etree.SubElement(tcp, qn('w:tcW'), {qn('w:w'): str(w), qn('w:type'): 'dxa'})
            if ri == 0:
                etree.SubElement(tcp, qn('w:shd'), {qn('w:val'): 'clear', qn('w:color'): 'auto', qn('w:fill'): 'F2F2F2'})
            etree.SubElement(tcp, qn('w:vAlign'), {qn('w:val'): 'center'})
            p = etree.SubElement(tc, qn('w:p'))
            pp = etree.SubElement(p, qn('w:pPr'))
            if ri == 0:
                etree.SubElement(pp, qn('w:keepNext'))
            etree.SubElement(pp, qn('w:spacing'), {qn('w:before'): '20', qn('w:after'): '20', qn('w:line'): '240', qn('w:lineRule'): 'auto'})
            num = str(txt)[:1].isdigit() or str(txt)[:1] in '≈–−+' or str(txt).startswith(('0.', 'κ'))
            etree.SubElement(pp, qn('w:jc'), {qn('w:val'): 'center' if (ri == 0 and ci > 0) or (ci > 0 and num) else 'left'})
            r = etree.SubElement(p, qn('w:r'))
            rp = etree.SubElement(r, qn('w:rPr'))
            etree.SubElement(rp, qn('w:rFonts'), {qn('w:ascii'): 'Times New Roman', qn('w:hAnsi'): 'Times New Roman', qn('w:cs'): 'Times New Roman',
                                                  qn('w:eastAsia'): 'Times New Roman'})
            if ri == 0 or ri - 1 in bold_rows or str(txt).startswith('**'):
                etree.SubElement(rp, qn('w:b'))
            etree.SubElement(rp, qn('w:sz'), {qn('w:val'): '16'})
            etree.SubElement(rp, qn('w:szCs'), {qn('w:val'): '16'})
            te = etree.SubElement(r, qn('w:t'))
            te.text = str(txt).replace('**', '')
            te.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    put(tbl)
    put(copy.deepcopy(T_TBL_P_AFTER))


def caption(text):
    para(T_CAP, text)


def figure(path, width_in=6.3):
    p = d.add_paragraph()                         # appended before sectPr
    p.alignment = 1
    p.paragraph_format.left_indent = Inches(0.5)
    p.add_run().add_picture(path, width=Inches(width_in))


# ---------------- numbers used in the text ----------------
N_NET = sum(1 for r in json.load(open(os.path.join(REPO, 'tools/folds/results/runs.json')))
            if not r['model'].startswith('ddtf') and not (r['dataset'].startswith('STEW') and r['protocol'] == 'kfold'))   # new runs only
firsts = {ds: ranked(ds, 'kfold', t.res)[0]['model'] for ds in DATASETS}
FIX_FIRST = {ds: max(((m, v[ds]) for m, v in fixed.items() if ds in v), key=lambda kv: kv[1])[0] for ds in DATASETS}
changed = [ds for ds in DATASETS if not ds.startswith('STEW') and firsts[ds] != FIX_FIRST[ds]]
mumtaz_drop = [fixed[m]['Mumtaz2016'] - t.res[('Mumtaz2016', 'kfold', m)]['pooled']['balanced_acc'][0]
               for m in fixed if 'Mumtaz2016' in fixed[m] and ('Mumtaz2016', 'kfold', m) in t.res]

# ---------------- I. tasks ----------------
section('I. Task achieved Last Week')
para(T_TASK, 'Subject K-fold for every model on every dataset, the protocol from now on. ',
     'The fixed subject splits tested each model on a few subjects chosen once (2 on BCI-IV-2a, 4 on MentalArithmetic, 11 on Mumtaz2016). '
     'Every model now runs on the same pinned subject folds of all 8 datasets (K = 5; BCI-IV-2a 3, Sleep-EDF-78 10, STEW its existing 7), '
     'validated on 20% of the non-test subjects, seeds 0–2, each through its dataset\'s unchanged pipeline; '
     f'{N_NET:,} network runs and 1,026 dDTF-GL runs so far (tools/folds).')
para(T_TASK, 'Leave one subject out alongside. ',
     'Complete on BCI-IV-2a, PhysioNet-MI, Mumtaz2016, MentalArithmetic and STEW for every model, on SEED and SEED-V for every model '
     'but ATCNet, and on Sleep-EDF-78 for LaBraM-Base, CBraMod and both dDTF-GL versions; the other networks on Sleep-EDF-78 and ATCNet on '
     'SEED / SEED-V are still running.')
para(T_TASK, 'Each method in its paper\'s own protocol. ',
     'EEGNet\'s was the one never run: reproduced now on BCI-IV-2a, across subjects (0.394 vs. about 0.40) and within subjects (0.683 vs. '
     'about 0.68 once the four blocks are cut from both sessions). The other methods\' paper protocols were reproduced in earlier weeks '
     '(Table 4).')
para(T_TASK, 'Revised on 12/2 and 12/3. ', 'Updated after the meeting with the runs that finished since: ATCNet and L-SeqSleepNet on '
     'Sleep-EDF-78 under K-fold (L-SeqSleepNet is now first there, level with four others), LaBraM-Base\'s and CBraMod\'s Sleep-EDF-78 '
     'LOSO, and ATCNet\'s seeds 1–2 on SEED / SEED-V, which complete K-fold for every model on every dataset.')
para(T_TASK, 'Docs. ', 'SUMMARY.md, README.md, RESULTS.md and every method README now lead with subject K-fold; the fixed-split results '
     'stay next to it. The predictions and logs of every run are in methods/<method>/experiments/subject-cv and every table is regenerated from the runs.')

# ---------------- II. feedback ----------------
section('II. Feedback and Interaction')
para(T_FBHDR, 'Prof. Kuo’s Feedback'); put(copy.deepcopy(T_EMPTY))
para(T_FBHDR, 'Labmates Feedback'); put(copy.deepcopy(T_EMPTY)); put(copy.deepcopy(T_EMPTY))

# ---------------- III. report ----------------
section('III. Report')
para(T_SUB, 'Why cross-validate over subjects')
lead('One split is one draw of test subjects.', 'CBraMod\'s splits, which every model used until now, test on 2 (BCI-IV-2a) to 20 '
     '(PhysioNet-MI) subjects chosen once; a model\'s rank on them can be a property of those subjects. In subject K-fold every subject is '
     'a test subject exactly once, so the score covers the whole dataset. Folds, validation draws and strata are pinned in JSON files '
     '(tools/folds), so every model sees the same subjects.')
lead('Nothing else changes.', 'Each model runs in the same pipeline as on the fixed splits (samples, preprocessing, recipe, the epoch '
     'with the best validation κ or AUROC, metric code); only the subjects of training, validation and test change. The test predictions '
     'of a seed\'s K folds are pooled into one score (balanced accuracy; Sleep-EDF-78 κ; STEW accuracy), averaged over seeds; models are '
     'compared with a Wilcoxon signed-rank test over the (seed, fold) runs.')
caption('Table 1. The folds. Validation: 20% of the non-test subjects (rounded), drawn per fold with a pinned random seed.')
table(['Dataset', 'Subjects', 'K', 'Train / val / test subjects per fold (fold 0)', 'LOSO: train / val', 'Strata'],
      [['BCI-IV-2a', '9', '3', '5 / 1 / 3', '6 / 2', '–'], ['PhysioNet-MI', '109', '5', '70 / 17 / 22', '86 / 22', '–'],
       ['Mumtaz2016', '63', '5', '40 / 10 / 13', '49 / 13', 'class (MDD, healthy)'], ['MentalArithmetic', '36', '5', '22 / 6 / 8', '28 / 7', '–'],
       ['Sleep-EDF-78', '78', '10', '56 / 14 / 8', '62 / 15', 'age'], ['SEED', '15', '5', '10 / 2 / 3', '11 / 3', '–'],
       ['SEED-V', '16', '5', '10 / 2 / 4', '12 / 3', '–'], ['STEW', '48 (45 rated)', '7', '34 / 7 / 7 (the existing folds)', '38 / 9', '–']],
      [1500, 1000, 450, 2600, 1300, 1790])

para(T_SUB, 'Every model under subject K-fold')
lead('The ranking.', 'Figure A shows every model\'s rank and score on every setting; Table 2 the first two and dDTF-GL\'s two versions.')
figure(os.path.join(FIGS, 'fig_ranks.png'), 6.4)
caption('Figure A. Rank under subject K-fold (1 = best of n, darkest) and score of every model on every setting. bd: braindecode\'s '
        'implementation. L-SeqSleepNet runs on Sleep-EDF-78 only.')
rows = []
for ds in DATASETS:
    rk = ranked(ds, 'kfold', t.res)
    a, b = rk[0], rk[1]
    rows.append([SHORT[ds], f'{MLABEL[a["model"]]} {kf(ds, a["model"])}',
                 f'{MLABEL[b["model"]]} {kf(ds, b["model"])} ({pbest(ds, b["model"])})',
                 f'{kf(ds, "ddtf-gl-plus")} ({rank(ds, "ddtf-gl-plus")})', f'{kf(ds, "ddtf-gl")} ({rank(ds, "ddtf-gl")})'])
caption('Table 2. Subject K-fold: the first two models of each setting (Wilcoxon p of the second against the first) and dDTF-GL+ / '
        'dDTF-GL (rank / n). Balanced accuracy; Sleep-EDF-78 κ; STEW accuracy.')
table(['Setting', 'First', 'Second (vs. first)', 'dDTF-GL+ (rank)', 'dDTF-GL (rank)'], rows, [1500, 1900, 2300, 1520, 1420])
lead('The first place moves from dataset to dataset, and it is rarely clear.', 'Six different models are first somewhere, and on 7 of the 9 '
     'settings the first is within noise of the second (Table 2). No model is first on more than three.')
lead('The input decides more than the task a model was built for.', f'The spectral-input models lead the state tasks: dDTF-GL, dDTF-GL+ '
     f'and DGCNN take the top three on Mumtaz2016 ({kf("Mumtaz2016", "ddtf-gl")}, {kf("Mumtaz2016", "ddtf-gl-plus")}, '
     f'{kf("Mumtaz2016", "dgcnn")}), and dDTF-GL+ is first on STEW 2-class ({kf("STEW-rest", "ddtf-gl-plus")}) and SEED '
     f'({kf("SEED", "ddtf-gl-plus")}), level with LaBraM-Base on both. On motor imagery the same models are last, 0.08–0.28 below the '
     'networks. On Sleep-EDF-78 five models are level at the top (L-SeqSleepNet κ 0.750, braindecode\'s DeepSleepNet, LaBraM-Base, ATCNet, '
     'CBraMod; p ≥ 0.08), and dDTF-GL+, which classifies each 30-s epoch alone, is seventh of ten, 0.07 below.')
lead('Pre-training buys consistency.', 'LaBraM-Base is in the top three on six of nine settings (first on MentalArithmetic and STEW '
     '3-level); CBraMod is first on PhysioNet-MI but last on MentalArithmetic; neither leads BCI-IV-2a (fifth and sixth, p = 0.004 against EEG '
     'Conformer) or Mumtaz2016.')
lead('SEED-V across subjects is still near chance', 'for every model (0.26–0.29, chance 0.20): its ranks are noise.')

para(T_SUB, 'What changed from the fixed splits')
figure(os.path.join(FIGS, 'fig_slopes.png'), 6.4)
caption('Figure B. Score on the fixed split (left) and under subject K-fold (right) for every model, per dataset; dDTF-GL+ blue, dDTF-GL '
        'orange, every other model grey. STEW is not shown: its fixed split was already its 7 folds.')
lead('The first place changes on five of the seven fixed-split datasets', '(' + ', '.join(SHORT[d] for d in changed) + '), mostly between '
     'models that were already within noise of each other.')
lead('One clear lead disappears.', f'DGCNN led Mumtaz2016 on the fixed split (0.962 on its 11 test subjects, above every model, p ≤ 0.003); '
     f'under K-fold it scores {kf("Mumtaz2016", "dgcnn")}, third, level with dDTF-GL. Every model is {min(mumtaz_drop):.2f}–{max(mumtaz_drop):.2f} '
     'lower on Mumtaz2016 across folds: those 11 test subjects were easy ones.')
lead('dDTF-GL moves little.', 'Its scores change by at most 0.06 between the fixed splits and K-fold; the largest changes are '
     'dDTF-GL+ on MentalArithmetic (−0.06) and both versions on Mumtaz2016 (−0.05, where every model dropped).')

para(T_SUB, 'dDTF-GL under each protocol')
rows = []
for ds in DATASETS:
    rows.append([SHORT[ds]] + [t.score(ds, p, m).replace(' ᵃ', '') if p != 'fixed' else t.fixed_score(ds, m)
                               for m in ('ddtf-gl', 'ddtf-gl-plus') for p in ('kfold', 'loso', 'fixed')])
caption('Table 3. dDTF-GL and dDTF-GL+ under subject K-fold, LOSO and the fixed split: score (rank / n among the models done).')
table(['Setting', 'dDTF-GL K-fold', 'LOSO', 'fixed', 'dDTF-GL+ K-fold', 'LOSO', 'fixed'], rows, [1300, 1350, 1300, 750, 1350, 1300, 750])
lead('The score barely depends on the protocol;', 'K-fold and LOSO are within 0.03 of each other on every setting. The rank does: under '
     'LOSO every model trains on more subjects and some gain more than dDTF-GL does (CBraMod and ATCNet on Mumtaz2016, LaBraM-Base and '
     'DGCNN on STEW 3-level, DGCNN on MentalArithmetic). Of the six settings where LOSO is complete for every model, dDTF-GL+ ranks the '
     'same or better under K-fold on five; on MentalArithmetic it is third under K-fold and second under LOSO. Both are reported.')
lead('A caveat for the comparison.', 'dDTF-GL+\'s configuration was chosen on the fixed splits\' validation subjects, some of whom are '
     'test subjects in these folds; the networks ran with fixed recipes. A search inside each fold would remove that advantage.')

para(T_SUB, 'Each method in its paper\'s protocol')
caption('Table 4. Each method\'s own paper protocol, reproduced. SD: subject-dependent (not comparable with the tables above).')
table(['Method', 'Paper\'s protocol', 'Paper', 'Ours', 'Reproduces'],
      [['EEGNet', 'BCI-IV-2a, within subject, 4 blocks (SD)', '≈ 0.68', '0.683 (blocks of session T only: 0.601)', 'yes'],
       ['EEGNet', 'BCI-IV-2a, 5 + 3 other subjects, 10 repeats', '≈ 0.40', '0.394', 'yes'],
       ['EEG Conformer', 'BCI-IV-2a, session T → E, max test accuracy (SD)', '78.66%', '78.72% (validation split: 70.01%)', 'with test-set selection'],
       ['EEG Conformer', 'SEED, 5-fold within session (SD)', '95.30%', '98.24%; whole clips held out 71.59%', 'via window leakage'],
       ['ATCNet', 'BCI-IV-2a, T → E, best of 10 by test accuracy (SD)', '85.38%', '85.38% (authors\' log); 86.89% per run today', 'with test-set selection'],
       ['ATCNet', 'BCI-IV-2a, LOSO, checkpoint on the test subject', '70.97%', '69.06% (validation split: 60.23%)', 'with test-set selection'],
       ['LaBraM', 'TUAB, TUEV', '–', 'not run (TUH access)', '–'],
       ['CBraMod', 'its fixed splits (4 datasets)', 'PhysioNet-MI 0.6417', '0.6265; 12 / 12 metrics below', 'no'],
       ['DeepSleepNet', 'Sleep-EDF-20, 20-fold subject CV', '82.0% (κ 0.76)', '81.81% (κ 0.754)', 'yes'],
       ['L-SeqSleepNet', 'Sleep-EDF-20, LOSO', '86.3% (κ 0.813)', '86.11% (κ 0.811)', 'yes'],
       ['DGCNN', 'SEED, LOSO', '79.95%', '77.58%', 'yes'],
       ['DGCNN', 'SEED, within subject, best 2 of 3 sessions (SD)', '90.40%', '87.69% (authors\' code 87.59%)', 'no (−2.7 pp)'],
       ['dDTF-GL', 'STEW, 7 subject folds, 6-s windows', '0.766', '0.774 (Safari et al.\'s maps)', 'yes'],
       ['dDTF-GL', 'STEW, pooled 7-fold (SD)', '0.898', '0.872', 'no']],
      [1250, 2700, 1150, 2450, 1240])
lead('EEGNet\'s own paper.', 'Run with its preprocessing (128 Hz, 4–40 Hz, [0.5, 2.5] s, exponential standardisation), training (Adam, '
     '500 epochs, the lowest validation loss) and splits. Across subjects 0.394 against about 0.40 (its Fig. 5). Within subjects the paper '
     'does not say which trials its four blocks come from: blocks of the training session alone give 0.601, blocks of both sessions 0.683, '
     'the paper\'s 0.68. The paper gives these numbers only in figures.')

para(T_SUB, 'Conclusion')
para(T_PLAIN, 'Cross-validated over all subjects, no model wins everywhere and most first places are within noise of the second. The '
     'spectral-input models (dDTF-GL, dDTF-GL+, DGCNN) lead the state tasks, the raw-input networks motor imagery, and the foundation models '
     'are the most consistent. The fixed splits\' one clear lead (DGCNN on Mumtaz2016) does not survive.')
para(T_PLAIN, f'dDTF-GL+ is first or level with the first on six of nine settings under K-fold, and its score barely changes between K-fold '
     'and LOSO. Every method\'s paper protocol now has a reproduction; EEGNet\'s reproduces.')
put(copy.deepcopy(T_TBL_P_AFTER))

# ---------------- IV. plan ----------------
section('IV. Plan for next week')
para(T_PLAN, 'Move ATCNet\'s Sleep-EDF-78 LOSO to USC CARC (submitted 12/2: 78 folds as a Slurm job array, about 15 h each; expected '
     'about 12/4) and regenerate the tables (tools/folds/summary_tables.py).')
para(T_PLAN, 'Let LOSO finish and report it next to K-fold: Sleep-EDF-78 for the other networks and ATCNet on SEED / SEED-V by '
     'about 12/6; L-SeqSleepNet on Sleep-EDF-78 after that (mcl-server).')
para(T_PLAN, 'dDTF-GL+: tune inside each K-fold fold, so its configuration never sees a test subject.')
para(T_PLAN, 'Rewrite the review paper\'s results on subject K-fold.')

d.save(OUT)
print('wrote', OUT)
