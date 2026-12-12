"""The 2026-12-11 weekly report: round 4 of the dDTF-GL improvement on BCI-IV-2a (xDAWN time-locked waveform, mirrored training
trials, shrinkage LDA; feature-search code fs_improve2.py --round 4), and the compute of the new BCI-IV-2a and Sleep-EDF-78 settings.
Formatting template: the 2026-11-20 report, as make_report_1210.py (whose helpers this repeats); earlier reports are left as they are.

Every number comes from tools/folds/results/improve_rounds.json (tools/folds/improve_rounds.py), the round-4 records
(methods/ddtf-gl/experiments/feature-search/results/improve4), tools/flops_gl.json and tools/flops.json, and tools/folds/results
through summary_tables. usage: python make_report_1211.py <repo> <figures dir (make_figs_1211.py)> <out.docx>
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
from summary_tables import (DATASETS, HERE as FOLDS, MLABEL, SHORT, Tables, best_setting, fmt_mflops, fmt_p, head,  # noqa: E402
                            load_flops)

DATE = '12/11/2026'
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
CONF, ATC, EEGN = NET['conformer'], NET['bd-atcnet'], NET['eegnet']
SNEW = cand(SL, '2', 'slb+slp+stk10')
INNER = {r['outer_fold']: r['inner'] for r in (json.load(open(f)) for f in sorted(glob.glob(os.path.join(FSR, 'improve4', 'BCIC-IV-2a__fold*.json'))))}
_mf = load_flops()
BEST = {ds: best_setting(t, ds) for ds in DATASETS}
BROW = {ds: next(x for x in BEST[ds][1] if x[7]) for ds in DATASETS if BEST[ds]}
_nest = [json.load(open(f)) for f in glob.glob(os.path.join(FSR, 'nested', '*.json'))]
nest_done = sum(1 for r in _nest if r.get('finished'))

# ---------------- I. tasks ----------------
section('I. Task achieved Last Week')
para(T_TASK, 'BCI-IV-2a: dDTF-GL from fifth to second. ',
     'Round 4 of the improvement on BCI-IV-2a, designed from the data (each trial starts at the cue; 5 training subjects per fold; a '
     'left-right symmetric montage) and from what EEGNet and EEG Conformer share: a spatially filtered time-locked waveform (xDAWN) and '
     f'mirrored training trials, chosen in every fold on non-test subjects: {BC["previous"]["score"]:.3f} → {NEW["score"]:.3f} '
     f'({pfmt(NEW["p_base"])}), level with ATCNet, EEGNet and EEG Conformer. Without the augmentation, the xDAWN waveform alone: '
     f'{XDN["score"]:.3f}, third.')
para(T_TASK, 'Compute of the new settings. ', f'BCI-IV-2a {fmt_mflops(_mf("BCIC-IV-2a", "ddtf-gl-pdx4"))} MFLOPs per trial at most; '
     f'Sleep-EDF-78 (report of 12/10) {fmt_mflops(_mf("SleepEDF", "ddtf-gl-pdx2"))} MFLOPs per epoch (tools/flops_gl.py).')
para(T_TASK, 'Nested search (USC CARC). ', f'{nest_done} of 52 folds; PhysioNet-MI resubmitted after CARC\'s 2-day limit, SEED and '
     'SEED-V running or queued (at most three tasks at a time on the large-memory nodes they need, about 130 GB each).')
para(T_TASK, 'Code. ', 'methods/ddtf-gl/experiments/feature-search/code: fs_features.py (erp block, --mirror), fs_gen.py (xdn), fs_run.py '
     '(--mirror), fs_improve2.py --round 4; methods/ddtf-gl/code/gl_plus.py (clf=lda); numbers: tools/folds/improve_rounds.py; this '
     'report: tools/folds/report/make_report_1211.py.')

# ---------------- II. feedback ----------------
section('II. Feedback and Interaction')
para(T_FBHDR, 'Prof. Kuo’s Feedback'); put(copy.deepcopy(T_EMPTY))
para(T_FBHDR, 'Labmates Feedback'); put(copy.deepcopy(T_EMPTY)); put(copy.deepcopy(T_EMPTY))

# ---------------- III. report ----------------
section('III. Report')
para(T_SUB, 'Why these candidates')
rows = [['Each trial is the 4 s after the cue (an arrow: left, right, down, up); average reference, 0.3–40 Hz',
         'part of the information is time-locked to the cue; dDTF-GL\'s strongest feature is the slow waveform locked to it, and '
         'sub-windows that shift it cost −0.08 (12/10)', 'xDAWN: spatial filters on the time-locked waveform'],
        ['EEGNet, EEG Conformer, ATCNet (the three above dDTF-GL)', 'all learn spatial filters on the filtered signal over time (0.1–0.4 s '
         'steps): power and time-locked waveform at once', 'xDAWN (filters fitted on the training subjects, 0.5–12 Hz at 25 Hz)'],
        ['9 subjects, K = 3: 5 training subjects per fold', 'one more training subject was the only change that helped in rounds 2–3 '
         '(+0.018)', 'mirrored training trials (more data)'],
        ['Left-right symmetric montage; left and right hand are mirror classes', 'a mirrored trial is a plausible trial of the other hand',
         'mirror: channels swapped, hand labels swapped'],
        ['XGBoost tuning did not help (12/08)', 'a linear, parameter-free classifier may suit 5 subjects better',
         'shrinkage LDA as the final classifier']]
caption('Table 1. From the dataset and the networks ranked above dDTF-GL to the round-4 candidates (fixed before any run).')
table(['Observation', 'What it implies', 'Candidate'], rows, [3000, 3600, 2400])
lead('Rules, as in every round.', 'Every ranked model trains on the fold\'s training subjects; each fold chooses one candidate by 3-fold '
     'cross-validation over its non-test subjects; every candidate ran on every fold and is reported (an ablation, not a selection); '
     'training + validation is a side result. A training trial\'s template correlation uses templates without its own subject.')

para(T_SUB, 'Round 4 results')
rows = []
for n in ('base', 'xdn', 'mirror', 'xdn+mirror', 'lda'):
    c, tv = cand(BC, '4', n), cand(BC, '4', n, True)
    rows.append(['per-dataset set (previous)' if n == 'base' else c['label'], f'{c["score"]:.3f}',
                 '–' if n == 'base' else f'{ch(c["change"])} ({pfmt(c["p_base"])})', f'{c["rank"][0]} / {c["rank"][1]}',
                 pfmt(c['p_top']['conformer']), str(BC['rounds']['4']['chosen'].get(n, 0)), f'{tv["score"]:.3f}'])
caption('Table 2. BCI-IV-2a, subject K-fold (3 folds × seeds 0–2), balanced accuracy, each candidate trained on the training subjects: '
        'change and Wilcoxon p against the per-dataset set over the 9 (seed, fold) runs; rank alone with the other methods; p against EEG '
        f'Conformer (first, {CONF["score"]:.3f}); folds that chose it; training + validation as a side result.')
table(['Candidate', 'Bal. acc.', 'Change (p)', 'Rank alone', 'vs. EEG Conformer (p)', 'Chosen', 'Train + val'], rows,
      [3100, 800, 1500, 900, 1500, 700, 1000], bold_rows=[3])
rows = [[f'fold {k}'] + [f'{INNER[k][n]["score"]:.3f}' for n in ('base', 'xdn', 'mirror', 'xdn+mirror', 'lda')] for k in sorted(INNER)]
caption('Table 3. The choice: κ of each candidate on the inner cross-validation of each fold (its training and validation subjects in '
        '3 groups; no test subject). Every fold chose xDAWN + mirror.')
table(['Fold', 'Per-dataset set', '+ xDAWN', '+ mirror', '+ xDAWN + mirror', 'Shrinkage LDA'], rows, [1100, 1500, 1300, 1300, 1700, 1400])
figure(os.path.join(FIGS, 'fig_bci.png'), 6.4)
caption('Figure A. Left: balanced accuracy of every method on BCI-IV-2a under subject K-fold; the networks grey, dDTF-GL\'s previous '
        'setting blue, + xDAWN orange and, hatched, + xDAWN + mirrored training trials (the chosen setting; an augmentation the networks did '
        'not get). Right: recall per class on the test subjects (seed 0), previous vs chosen.')
rb, rn = cand(BC, '4', 'base')['recall'], NEW['recall']
lead('The time-locked waveform does most of the work.', f'The xDAWN waveform alone: {XDN["score"]:.3f} ({ch(XDN["change"])}, '
     f'{pfmt(XDN["p_base"])}); mirrored trials alone: {MIR["score"]:.3f} ({pfmt(MIR["p_base"])}); together {NEW["score"]:.3f} '
     f'({ch(NEW["change"])}, {pfmt(NEW["p_base"])}). The shrinkage-LDA classifier does not help. Recall rises for every class: '
     + ', '.join(f'{k} {rb[k]:.2f} → {rn[k]:.2f}' for k in rb) + '.')

para(T_SUB, 'Against the networks')
rows = [['dDTF-GL + xDAWN + mirror (chosen)', f'{NEW["score"]:.3f}', '–', '–'],
        ['dDTF-GL + xDAWN (no augmentation)', f'{XDN["score"]:.3f}', '–', '–']]
for n in BC['networks']:
    rows.append([n['label'], f'{n["score"]:.3f}', pfmt(NEW['p_top'][n['model']]), pfmt(XDN['p_top'][n['model']])])
rows.append(['dDTF-GL, previous (per-dataset set)', f'{BC["previous"]["score"]:.3f}', pfmt(NEW['p_base']), pfmt(XDN['p_base'])])
rows.sort(key=lambda r: -float(r[1]))
caption('Table 4. BCI-IV-2a: every method and Wilcoxon p of each against the two new dDTF-GL settings over the (seed, fold) runs.')
table(['Method', 'Bal. acc.', 'p vs. + xDAWN + mirror', 'p vs. + xDAWN'], rows, [3600, 1000, 2100, 1800])
lead('Level with the first three.', f'The chosen setting is nominally second ({NEW["score"]:.4f} against ATCNet {ATC["score"]:.4f}) and '
     f'level with EEG Conformer ({pfmt(NEW["p_top"]["conformer"])}), ATCNet ({pfmt(NEW["p_top"]["bd-atcnet"])}) and EEGNet '
     f'({pfmt(NEW["p_top"]["eegnet"])}); the previous setting was clearly below EEG Conformer ({pfmt(BC["previous"]["p_top"]["conformer"])}).')

para(T_SUB, 'Fairness and caveats')
lead('Augmentation.', 'The mirrored trials are training data the networks\' shared trainer did not use (no augmentation for any network). '
     f'With exactly the networks\' training data dDTF-GL reaches {XDN["score"]:.3f} (+ xDAWN, third, level with ATCNet '
     f'{pfmt(XDN["p_top"]["bd-atcnet"])} and EEGNet {pfmt(XDN["p_top"]["eegnet"])}, still below EEG Conformer '
     f'{pfmt(XDN["p_top"]["conformer"])}). The fully equal comparison would train the networks with mirrored trials too.')
lead('What the time-locked waveform contains.', 'The window starts at the arrow cue, so the time-locked response is partly the visual '
     'response to the arrow and eye movements towards it, not only motor imagery. Every model sees the same window; the networks use it '
     'too. The paper should say that BCI-IV-2a scores partly reflect this, for every model.')
lead('Side result.', f'Trained on training + validation subjects the chosen setting reaches {NEW_TV["score"]:.3f}, nominally first; '
     'the networks did not get those subjects.')

para(T_SUB, 'Compute')
rows = [['dDTF-GL, previous (per-dataset set)', fmt_mflops(_mf('BCIC-IV-2a', 'ddtf-gl-pd')), f'{BC["previous"]["score"]:.3f}'],
        ['dDTF-GL + xDAWN + mirror (chosen)', fmt_mflops(_mf('BCIC-IV-2a', 'ddtf-gl-pdx4')), f'{NEW["score"]:.3f}']]
rows += [[n['label'], fmt_mflops(_mf('BCIC-IV-2a', n['model'])), f'{n["score"]:.3f}'] for n in BC['networks'] if _mf('BCIC-IV-2a', n['model'])]
caption('Table 5. Inference MFLOPs per BCI-IV-2a trial (tools/count_flops.py, tools/flops_gl.py). The chosen setting\'s count is an upper '
        'bound: its RBF SVM projection is counted with every training trial (doubled by mirroring) as a support vector; mirroring itself '
        'costs nothing at inference.')
table(['Model', 'MFLOPs', 'Bal. acc.'], rows, [4000, 1500, 1500])
lead('Still cheaper than the networks it ties with.', f'{fmt_mflops(_mf("BCIC-IV-2a", "ddtf-gl-pdx4"))} MFLOPs at most against '
     f'EEGNet {fmt_mflops(_mf("BCIC-IV-2a", "eegnet"))}, ATCNet {fmt_mflops(_mf("BCIC-IV-2a", "bd-atcnet"))} and EEG Conformer '
     f'{fmt_mflops(_mf("BCIC-IV-2a", "conformer"))}; the xDAWN features themselves cost 1.4.')

para(T_SUB, 'Every round on BCI-IV-2a')
rows = []
for rnd, names, what in (('2', ['mib', 'mip'], 'new motor-imagery features'), ('3', ['tcsp', 'crop5'], 'the networks\' mechanisms (power)'),
                         ('4', ['xdn', 'mirror', 'xdn+mirror', 'lda'], 'time-locked waveform, augmentation, classifier')):
    for n in names:
        c = cand(BC, rnd, n)
        rows.append([rnd, what, c['label'], f'{c["score"]:.3f}', f'{ch(c["change"])} ({pfmt(c["p_base"])})', str(BC['rounds'][rnd]['chosen'].get(n, 0))])
caption('Table 6. Every candidate of the three rounds on BCI-IV-2a (training subjects only) against the per-dataset set (0.501), and how '
        'many folds chose it. Rounds 2 and 3: every fold kept the per-dataset set.')
table(['Round', 'Idea', 'Candidate', 'Bal. acc.', 'Change (p)', 'Chosen'], rows, [700, 2300, 3000, 900, 1600, 800])
lead('Power features did not help; the time-locked waveform did.', 'Per-channel bands, physiology contrasts and time-resolved CSP (all '
     'power) stayed within noise or hurt; the spatially filtered time-locked waveform is what separates the networks from dDTF-GL here.')

para(T_SUB, 'The best dDTF-GL setting per dataset, now')
rows = []
for ds in DATASETS:
    if ds not in BROW:
        continue
    r = BROW[ds]
    now = {'BCIC-IV-2a': f'+ xDAWN + mirror: {NEW["score"]:.3f} ({NEW["rank"][0]} / {NEW["rank"][1]})',
           'SleepEDF': f'sleep features + second stage: {SNEW["score"]:.3f} ({SNEW["rank"][0]} / {SNEW["rank"][1]}) (12/10)'}.get(ds, 'unchanged')
    rows.append([SHORT[ds], MLABEL[r[2]].replace('dDTF-GL ', ''), f'{r[5]:.3f} ({r[0]} / {r[1]})', now])
caption('Table 7. For each dataset the dDTF-GL setting with the best rank alone with the other methods (report of 12/08, Table 9) and '
        'the changes since. Score (rank / n).')
table(['Setting', 'Best setting (12/08)', 'Score (rank)', 'Now'], rows, [1500, 2400, 1500, 3500])
_first = [SHORT[ds] for ds in DATASETS if ds in BROW and (BROW[ds][0] == 1 or ds == 'SleepEDF')]
lead(f'First on {len(_first)} of 9 datasets, in the top three on all nine:', andlist(_first) + ' first; BCI-IV-2a now second (level '
     'with the first), MentalArithmetic second, PhysioNet-MI third.')

para(T_SUB, 'Conclusion')
para(T_PLAIN, 'On BCI-IV-2a the gap to the networks was the time-locked waveform under spatial filters, which the networks learn and the '
     f'power features of rounds 2–3 missed: with it dDTF-GL reaches {XDN["score"]:.3f} on the networks\' training data and '
     f'{NEW["score"]:.3f} with mirrored training trials, level with the three networks above it. dDTF-GL is now in the top three on every '
     'dataset.')
put(copy.deepcopy(T_TBL_P_AFTER))

# ---------------- IV. plan ----------------
section('IV. Plan for next week')
para(T_PLAN, 'BCI-IV-2a: train the networks with mirrored trials too, so the mirror comparison is fully equal (7 networks × 3 folds × 3 '
     'seeds, GPU).')
para(T_PLAN, 'Nested search: finish PhysioNet-MI, SEED, SEED-V on CARC; then the cost-aware choices.')
para(T_PLAN, 'Carry the new BCI-IV-2a and Sleep-EDF-78 settings into the summary tables and the nested search.')
para(T_PLAN, 'LOSO: resume on mcl-server once labmates no longer need its CPUs.')

# ---------------- appendix ----------------
section('Appendix A. What round 4 added')
rows = [['erp', 'time-locked waveform', 'each channel band-passed 0.5–12 Hz (zero phase), every 8th sample (25 Hz)', 'raw', '2,100',
         'input of xdn only'],
        ['xdn', 'xDAWN features', 'per class 2 spatial filters (generalised eigenvectors of the class-average response against all '
         'training trials), fitted on the training subjects; 8 filtered time courses; correlation with each class template, overall and '
         'per filter (templates without the trial\'s own subject for training trials)', 'generated', '836', 'chosen (3 of 3)'],
        ['mirror', 'mirrored training trials', 'each training trial added with homologous channels swapped (C3 ↔ C4, FC1 ↔ FC2, ...; midline '
         'unchanged) and left / right hand labels swapped; same subject, so out-of-fold projections keep both copies together; never at '
         'test', 'augmentation', '2× training trials', 'chosen (3 of 3)'],
        ['lda', 'shrinkage-LDA classifier', 'Ledoit-Wolf shrinkage LDA on the standardised chain output instead of XGBoost', '–', '–',
         'not chosen']]
caption('Table A1. The round-4 blocks and options (fs_features.py, fs_gen.py, fs_run.py, gl_plus.py). Checks before the runs: the mirrored '
        'asymmetry block equals minus the original, the mirrored waveforms equal the originals with channels swapped, mirroring twice is the '
        'identity.')
table(['Code', 'Name', 'What it is', 'Raw / generated', 'Size', 'Used'], rows, [800, 1500, 4300, 1100, 1000, 1100])

d.save(OUT)
print('wrote', OUT)
