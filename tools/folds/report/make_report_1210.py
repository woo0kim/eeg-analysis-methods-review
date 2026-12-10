"""The 2026-12-10 weekly report: dDTF-GL on the two settings where it stayed below the top three (Sleep-EDF-78, BCI-IV-2a), the
improvement rounds of 2026-12-08..10 (feature-search code fs_improve2.py rounds 2-3, fs_stage2.py). Formatting template: the 2026-11-20
report, as make_report_1208.py (whose helpers this repeats); the earlier reports are left as they are.

Every number comes from tools/folds/results/improve_rounds.json (tools/folds/improve_rounds.py) and, for the other methods and the
best setting per dataset, tools/folds/results through summary_tables.Tables. usage: python make_report_1210.py <repo> <figures dir
(make_figs_1210.py)> <out.docx>
"""
import copy
import glob
import json
import os
import sys

import docx
from docx.oxml.ns import qn
from docx.shared import Inches
from lxml import etree

REPO, FIGS, OUT = sys.argv[1:4]
sys.path.insert(0, os.path.join(REPO, 'tools/folds'))
from summary_tables import DATASETS, HERE as FOLDS, MLABEL, SHORT, Tables, best_setting, fmt_p, head  # noqa: E402

DATE = '12/10/2026'
t = Tables(os.path.join(REPO, 'tools/folds/results'))
FS = os.path.join(REPO, 'methods/ddtf-gl/experiments/feature-search')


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


d = docx.Document(os.path.join(REPO, 'docs/reports/review-paper/2026-11-20_review-paper_weekly-report.docx'))
body = d.element.body
kids = list(body.iterchildren())
T_DASH, T_SEC, T_TASK, T_SUB, T_LEAD, T_CAP, T_PLAIN, T_PLAN, T_EMPTY = (copy.deepcopy(kids[i]) for i in (3, 4, 6, 21, 22, 26, 64, 70, 16))
T_FBHDR = copy.deepcopy(kids[13])
T_TBL_P_AFTER = copy.deepcopy(kids[28])
sect = kids[-1]
for el in kids[2:-1]:
    body.remove(el)
for row in d.tables[0].rows:                      # header date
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
    p.paragraph_format.keep_with_next = True      # the caption that follows stays on the figure's page
    p.add_run().add_picture(path, width=Inches(width_in))


# ---------------- numbers ----------------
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


NEW, LONG = cand(SL, '2', 'slb+slp+stk10'), cand(SL, 'L', 'L100')
LSEQ = next(n for n in SL['networks'] if n['model'] == 'lseqsleepnet')
NOSTK = cand(SL, '2', 'slb+slp')
TOP4 = SL['networks'][:4]
BEST = {ds: best_setting(t, ds) for ds in DATASETS}
BROW = {ds: next(x for x in BEST[ds][1] if x[7]) for ds in DATASETS if BEST[ds]}
BCI_TV = cand(BC, '2', 'base', True)
TCSP_TV = cand(BC, '3', 'tcsp', True)
_nest = [json.load(open(f)) for f in glob.glob(os.path.join(REPO, 'methods/ddtf-gl/experiments/feature-search/results/nested/*.json'))]
nest_done = sum(1 for r in _nest if r.get('finished'))

# ---------------- I. tasks ----------------
section('I. Task achieved Last Week')
para(T_TASK, 'Training rule settled. ', 'Every model trains on the training subjects of each fold; the validation subjects only choose '
     '(the networks\' epoch, dDTF-GL\'s candidate). Training dDTF-GL on the training and validation subjects as well is reported as a '
     'side result only, since the networks did not get those subjects.')
para(T_TASK, 'Sleep-EDF-78: dDTF-GL from fifth to first. ',
     f'Sleep-staging bands, features from the scoring rules and a second stage over the 20-epoch sequence the networks see, chosen in '
     f'every fold on non-test subjects: κ {SL["previous"]["score"]:.3f} → {NEW["score"]:.3f} ({pfmt(NEW["p_base"])}), above every '
     f'network (L-SeqSleepNet {LSEQ["score"]:.3f}, {pfmt(NEW["p_top"]["lseqsleepnet"])}). With L-SeqSleepNet\'s own 200-epoch context: '
     f'{LONG["score"]:.3f}, reported separately (Table 4).')
para(T_TASK, 'BCI-IV-2a: two rounds, no fair gain. ',
     'Narrow mu / beta bands, motor-imagery physiology (Laplacians, mu peak, hand / feet / tongue contrasts), and two mechanisms of the '
     'networks ranked above (time-resolved filter-bank CSP as EEGNet / EEG Conformer, sub-windows as ATCNet): every fold kept the '
     f'per-dataset set ({BC["previous"]["score"]:.3f}, fifth). Only more training subjects helped (side result).')
para(T_TASK, 'Nested search (USC CARC). ', f'{nest_done} of 52 folds; PhysioNet-MI\'s tasks reached CARC\'s 2-day limit and were resubmitted '
     '(finished runs are kept); SEED and SEED-V still running.')
para(T_TASK, 'Code. ', 'methods/ddtf-gl/experiments/feature-search/code: fs_features.py (blocks slb, slp, mib, mip, fbcovt; sub-windows), '
     'fs_gen.py (second stage stk, time-resolved CSP tcsp), fs_run.py (--trainval, --crops), fs_improve2.py (rounds 2 and 3), '
     'fs_stage2.py (longer second stage); numbers: tools/folds/improve_rounds.py; this report: tools/folds/report/make_report_1210.py.')

# ---------------- II. feedback ----------------
section('II. Feedback and Interaction')
para(T_FBHDR, 'Prof. Kuo’s Feedback'); put(copy.deepcopy(T_EMPTY))
para(T_FBHDR, 'Labmates Feedback'); put(copy.deepcopy(T_EMPTY)); put(copy.deepcopy(T_EMPTY))

# ---------------- III. report ----------------
section('III. Report')
para(T_SUB, 'Setting and rules')
rows = []
for ds in ('BCIC-IV-2a', 'SleepEDF'):
    fj = json.load(open(os.path.join(FOLDS, ds + '.json')))['kfold']
    rows.append([SHORT[ds], str(len({x for g in fj for x in g['test']})), str(len(fj)),
                 f'{len(fj[0]["train"])} / {len(fj[0]["val"])} / {len(fj[0]["test"])}', '0' if ds == 'SleepEDF' else '0–2',
                 {'balanced_acc': 'balanced accuracy', 'kappa': 'κ'}[head(ds)], f'{8 if ds == "BCIC-IV-2a" else 9} (8 methods + dDTF-GL)'
                 if ds == 'SleepEDF' else '8 (7 methods + dDTF-GL)'])
caption('Table 1. The two settings, under the subject K-fold protocol of every earlier report (pinned folds, tools/folds; every '
        'subject a test subject once). Rank: among the other methods with one dDTF-GL setting added.')
table(['Setting', 'Subjects', 'K', 'Fold 0: train / val / test', 'Seeds', 'Score', 'Ranked with'], rows, [1300, 900, 450, 2000, 700, 1400, 2300])
lead('Training data.', 'Every ranked model trains on the fold\'s training subjects only. dDTF-GL picks no epoch, so it could also train '
     'on the validation subjects, but the networks spend theirs on choosing their epoch; that version is reported as a side result.')
lead('Choosing.', 'For each dataset the candidates were fixed before any run; each K-fold fold chose one by 3-fold cross-validation '
     'over its training and validation subjects (κ; ties within 0.001 to the lower log loss). The test subjects are never used to choose. '
     'Every candidate ran on every fold, so its test score is reported too, as an ablation, not a selection.')
lead('Designing.', 'The new features come from the scoring rules and the motor-imagery literature and were tested on synthetic '
     'signals; the only labelled data looked at before designing them is the validation-subject confusion of Table 2.')

para(T_SUB, 'Where dDTF-GL stood')
rows = []
for ds, D in (('BCIC-IV-2a', BC), ('SleepEDF', SL)):
    rows.append([SHORT[ds], f'{D["previous"]["score"]:.3f}', f'{D["previous"]["rank"][0]} / {D["previous"]["rank"][1]}',
                 ' · '.join(f'{k} {v:.2f}' for k, v in D['val_recall_previous'].items())])
caption('Table 2. The base of this week\'s rounds, dDTF-GL\'s best setting so far (BCI-IV-2a: the per-dataset set; the shared set, '
        '0.500, has the same rank; Sleep-EDF-78: the per-dataset set with the ±2 neighbouring epochs; report of 12/08): subject K-fold '
        'score, rank alone with the other methods, and recall per class on the validation subjects of every fold (no test subject).')
table(['Setting', 'Score', 'Rank', 'Recall per class (validation subjects)'], rows, [1300, 800, 800, 6000])
lead('The weak classes.', 'Feet on BCI-IV-2a; N1 (often taken for N2, wake or REM) and N3 (taken for N2) on Sleep-EDF-78. The sleep '
     'features target exactly these: the AASM N3 rule (slow waves over 75 µV covering at least 20% of the epoch), spindles and K-complexes '
     '(N2), alpha giving way to theta (N1), eye movements (REM, wake).')

para(T_SUB, 'Sleep-EDF-78: from fifth to first')
order = ['base', 'slb', 'slp', 'slb+slp', 'stk10', 'slb+slp+stk10']
rows = []
for n in order:
    c, tv = cand(SL, '2', n), cand(SL, '2', n, True)
    rows.append([('per-dataset set + ±2 epochs (previous best)' if n == 'base' else c['label']), f'{c["score"]:.3f}',
                 '–' if n == 'base' else f'{ch(c["change"])} ({pfmt(c["p_base"])})', f'{c["rank"][0]} / {c["rank"][1]}',
                 pfmt(c['p_top']['lseqsleepnet']), f'{tv["score"]:.3f}'])
caption(f'Table 3. Sleep-EDF-78, subject K-fold (10 folds, seed 0), κ: the candidates, each trained on the training subjects; change and '
        f'Wilcoxon p against the previous best over the 10 folds; rank alone with the other methods; p against L-SeqSleepNet '
        f'(κ {LSEQ["score"]:.3f}, first among them); training + validation as a side result. Every fold chose the last row '
        f'({SL["rounds"]["2"]["chosen"].get("slb+slp+stk10", 0)} of 10). Sleep bands: 11 bands (slow waves, spindles, alpha ...), ratios, '
        'spectral edge and their 2-s spread; physiology: the scoring-rule features of Table 2\'s lead; second stage: a second XGBoost on the '
        'first stage\'s probabilities of the ±10 epochs inside the 20-epoch sequence (fitted on out-of-fold probabilities of the training '
        'subjects).')
table(['Candidate', 'κ', 'Change (p)', 'Rank alone', 'vs. L-SeqSleepNet (p)', 'Train + val (side)'], rows, [3300, 700, 1500, 1000, 1500, 1100],
      bold_rows=[len(rows) - 1])
figure(os.path.join(FIGS, 'fig_sleep.png'), 6.4)
caption('Figure A. Left: κ of every method on Sleep-EDF-78 under subject K-fold; the networks grey, dDTF-GL\'s previous best blue, the new '
        'setting orange and, hatched, the same with L-SeqSleepNet\'s 200-epoch context (Table 4). Right: recall per sleep stage on the '
        'test subjects, previous vs new.')
lead('First, and clearly so.', f'κ {NEW["score"]:.3f} against ' + ', '.join(f'{n["label"]} {n["score"]:.3f} '
     f'({pfmt(NEW["p_top"][n["model"]])})' for n in TOP4) + '. Each part helps on its own (Table 3); without the second stage the '
     f'features alone reach {NOSTK["score"]:.3f}, nominally first but level with L-SeqSleepNet ({pfmt(NOSTK["p_top"]["lseqsleepnet"])}).')
rb, rn = cand(SL, '2', 'base')['recall'], NEW['recall']
gain = sorted(((rn[k] - rb[k], k) for k in rb), reverse=True)
lead('Where it gains.', 'Recall on the test subjects: ' + ', '.join(f'{k} {rb[k]:.2f} → {rn[k]:.2f}' for k in rb) + f'. The largest gain '
     f'is {gain[0][1]} (+{gain[0][0]:.2f}): eye movements and the sequence; N1 stays the hardest stage, as for every sleep model.')
lead('Is the context fair?', 'Yes. In the shared Sleep-EDF-78 pipeline every network but L-SeqSleepNet encodes each epoch of a 20-epoch '
     'sequence and classifies it with a Transformer layer across all 20; the second stage sees at most the ±10 epochs inside the same '
     'sequence, never across it, and uses no label of a test epoch.')
rows = []
for n in ('L10', 'L50', 'L100'):
    c = cand(SL, 'L', n)
    rows.append([c['label'], f'{c["score"]:.3f}', '–' if n == 'L10' else f'{ch(c["change"])} ({pfmt(c["p_base"])})',
                 f'{c["rank"][0]} / {c["rank"][1]}', pfmt(c['p_top']['lseqsleepnet']), str(SL['rounds']['L']['chosen'].get(n, 0))])
caption('Table 4. The second stage over longer context (fs_stage2.py; the first stage unchanged): ±10 epochs inside the 20-epoch sequence '
        '(Table 3\'s choice), ±50 and ±100 epochs across the recording; chosen per fold as in Table 3. ±100 is the 200-epoch span '
        'L-SeqSleepNet sees; it exceeds the other networks\' 20 epochs, so it is reported apart from the main ranking.')
table(['Second stage', 'κ', 'Change vs. ±10 (p)', 'Rank alone', 'vs. L-SeqSleepNet (p)', 'Chosen (folds)'], rows,
      [3300, 700, 1600, 1000, 1500, 1000])
lead('With L-SeqSleepNet\'s own context,', f'dDTF-GL reaches κ {LONG["score"]:.3f} ({ch(LONG["change"])} over ±10, '
     f'{pfmt(LONG["p_base"])}) and passes L-SeqSleepNet with the same 200-epoch view ({pfmt(LONG["p_top"]["lseqsleepnet"])}).')

para(T_SUB, 'BCI-IV-2a: no fair gain')
rows = []
for rnd, names in (('2', ['base', 'mib', 'mip', 'mib+mip']), ('3', ['tcsp', 'crop5'])):
    for n in names:
        c, tv = cand(BC, rnd, n), cand(BC, rnd, n, True)
        rows.append([{'2': 'features', '3': 'from the networks'}[rnd], 'per-dataset set (current)' if n == 'base' else c['label'],
                     f'{c["score"]:.3f}', '–' if n == 'base' else f'{ch(c["change"])} ({pfmt(c["p_base"])})', f'{c["rank"][0]} / {c["rank"][1]}',
                     f'{tv["score"]:.3f}'])
caption('Table 5. BCI-IV-2a, subject K-fold (3 folds, seeds 0–2), balanced accuracy: the candidates of the two rounds on the per-dataset '
        'set, each trained on the training subjects; change and p against the per-dataset set; rank alone with the other methods; '
        'training + validation as a side result. Every fold of both rounds chose the per-dataset set alone. Narrow bands: 9 mu / beta '
        'bands and the mu / beta time course; physiology: small Laplacians at C3 / C1 / Cz / C2 / C4 / FCz / CPz, each trial\'s mu and beta '
        'peak, hand / feet / tongue contrasts; time-resolved CSP: filter-bank CSP filters from the training subjects applied in 1-s steps '
        '(EEGNet, EEG Conformer); sub-windows: 5 overlapping 3-s windows, predictions averaged (ATCNet).')
table(['Round', 'Candidate', 'Bal. acc.', 'Change (p)', 'Rank alone', 'Train + val (side)'], rows, [1400, 3100, 900, 1500, 1000, 1200])
lead('Nothing moves the rank with the same training data.', 'The physiology block and the sub-windows hurt (the per-dataset set\'s '
     'strongest feature is the slow waveform locked to the cue, which sub-windows shift); the narrow bands and the time-resolved CSP are '
     f'within noise. Only more training subjects help: the per-dataset set reaches {BCI_TV["score"]:.3f} ({pfmt(BCI_TV["p_base"])}) and the '
     f'time-resolved CSP {TCSP_TV["score"]:.3f} ({pfmt(TCSP_TV["p_base"])}, rank {TCSP_TV["rank"][0]}) with the validation subject added: '
     'with 5 training subjects per fold the setting is data-limited, and the networks would gain from more subjects too.')

para(T_SUB, 'The best dDTF-GL setting per dataset, now')
rows = []
for ds in DATASETS:
    if ds not in BROW:
        continue
    r = BROW[ds]
    now = (f'+ sleep bands + physiology + second stage: {NEW["score"]:.3f} ({NEW["rank"][0]} / {NEW["rank"][1]})' if ds == 'SleepEDF'
           else 'unchanged')
    rows.append([SHORT[ds], MLABEL[r[2]].replace('dDTF-GL ', ''), f'{r[5]:.3f} ({r[0]} / {r[1]})', now])
caption('Table 6. For each dataset the dDTF-GL setting with the best rank alone with the other methods (report of 12/08, Table 9) and '
        'what changed this week. Score (rank / n).')
table(['Setting', 'Best setting (12/08)', 'Score (rank)', 'Now'], rows, [1500, 2600, 1600, 2900])
_first = [SHORT[ds] for ds in DATASETS if ds in BROW and (BROW[ds][0] == 1 or ds == 'SleepEDF')]
lead(f'First on {len(_first)} of 9 datasets:', andlist(_first) + '; below the top three only on BCI-IV-2a.')

para(T_SUB, 'Conclusion')
para(T_PLAIN, 'On Sleep-EDF-78 the gap to the sleep networks was the scoring physiology and the sequence: features from the scoring rules '
     'and a second stage over the same 20-epoch sequence the networks see make dDTF-GL first, significantly above every network, with '
     'the same training subjects. On BCI-IV-2a neither new features nor the networks\' mechanisms help with 5 training subjects per fold; '
     'only more subjects do.')
put(copy.deepcopy(T_TBL_P_AFTER))

# ---------------- IV. plan ----------------
section('IV. Plan for next week')
para(T_PLAN, 'Nested search: finish PhysioNet-MI (resubmitted), SEED and SEED-V on CARC, then the cost-aware choices; report them.')
para(T_PLAN, 'Sleep-EDF-78: carry the new features and the second stage into the per-dataset tables and the nested search; count their '
     'FLOPs per sample.')
para(T_PLAN, 'LOSO: resume on mcl-server once labmates no longer need its CPUs.')
para(T_PLAN, 'BCI-IV-2a: per-subject alignment (re-centring each subject\'s covariances on its own unlabelled trials) only as a separately '
     'labelled, transductive result, if wanted.')

# ---------------- appendix: the new features ----------------
section('Appendix A. The new features and mechanisms')
rows = [
    ['slb', 'sleep bands', 'log and relative power in 11 bands (0.5–2 slow waves, 2–4, 4–6, 6–8, 8–10, 10–12, 12–14, 14–16 spindles, '
     '16–20, 20–30, 30–45 Hz), three ratios, spectral edge 50 / 95%, spectral entropy, 2-s spread of sigma, slow-wave and alpha power, '
     'slow-wave amplitude', 'in-channel', 'raw', '37 per channel', 'Sleep: chosen'],
    ['slp', 'sleep physiology', 'AASM: share of the epoch with slow waves over 50 / 75 / 100 / 140 µV, K-complexes, spindle counts '
     '(sigma envelope over 2–4× its median, 0.5–2 s), alpha vs theta in 2-s steps, eye movements (steep frontal deflections, '
     'frontal / occipital slow power), sharp transients, low-amplitude mixed frequency', 'in- and cross-channel', 'raw', '50',
     'Sleep: chosen'],
    ['stk10', 'second stage', 'a second XGBoost on the first stage\'s class probabilities of the ±10 epochs inside the 20-epoch '
     'sequence; fitted on out-of-fold probabilities of the training subjects', '–', 'generated', '105', 'Sleep: chosen'],
    ['L50 / L100', 'longer second stage', 'the same over ±50 / ±100 epochs of the recording (±100 = L-SeqSleepNet\'s 200 epochs)', '–',
     'generated', '505 / 1,005', 'Sleep: separate (Table 4)'],
    ['mib', 'narrow motor-imagery bands', 'log and relative power in 9 bands 4–40 Hz; mu and beta power in 1-s steps, relative to the '
     'trial', 'in-channel', 'raw', '672', 'BCI: not chosen'],
    ['mip', 'motor-imagery physiology', 'small Laplacians at C3, C1, Cz, C2, C4, FCz, CPz with narrow bands and time course; each '
     'trial\'s mu and beta peak; hand (C3 − C4), feet (Cz − C3/C4), tongue (C5/C6 − Cz) contrasts', 'cross-channel (Laplacian)', 'raw',
     '300', 'BCI: not chosen'],
    ['tcsp', 'time-resolved filter-bank CSP', 'CSP filters per band (9 bands) from the training subjects, applied to 1-s band '
     'covariances stepped 0.5 s', 'cross-channel (spatial filters)', 'generated', '1,008', 'BCI: not chosen'],
    ['crop5', 'sub-windows', 'the per-dataset set on 5 overlapping 3-s windows of each trial; every window trains, predictions averaged',
     '–', '–', '–', 'BCI: not chosen'],
]
caption('Table A1. The features and mechanisms added this week (methods/ddtf-gl/experiments/feature-search/code/fs_features.py, fs_gen.py, '
        'fs_run.py, fs_stage2.py). Raw: computed from each window alone; generated: fitted on a run\'s training subjects. Size: numbers '
        'per sample (Sleep-EDF-78 has 2 channels, BCI-IV-2a 21).')
table(['Code', 'Name', 'What it is', 'Channels', 'Raw / generated', 'Size', 'Used'], rows, [800, 1300, 3600, 1100, 900, 800, 1300])

d.save(OUT)
print('wrote', OUT)
