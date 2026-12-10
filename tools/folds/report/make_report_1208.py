"""The 2026-12-08 weekly report: the work since the 2026-12-03 meeting on the dDTF-GL variants under subject K-fold (the per-dataset
set extended, XGBoost tuning, compute per sample, the best setting per dataset with every method, the feature pool) and the status
of the nested search and LOSO. Formatting template: the 2026-11-20 report, as make_report_1203.py (whose helpers this repeats); the
2026-12-03 report is left as it is.

Every number comes from tools/folds/results (collect.py, with the feature search's runs) through summary_tables.Tables, and from
tools/folds/results/{pdx_ablation,xgb_tuning}.json and the nested search's records (methods/ddtf-gl/experiments/feature-search/results/
nested). usage: python make_report_1208.py <repo> <figures dir (make_figs.py)> <out.docx>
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
from summary_tables import (CAND, DATASETS, EXPLAIN, HERE as FOLDS, MLABEL, MODELS, PDX, SHORT, SHORTDEF, Tables,  # noqa: E402
                            FEATURE_NOTES, best_setting, cheapest_same_rank, feature_rows, flops_grid, fmt_mflops, fmt_p, head,
                            load_flops, na, p_value, ranked)

DATE = '12/08/2026'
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


# ---------------- numbers used in the text ----------------
DDTF = ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi')
ALONE = DDTF + ('ddtf-gl-pdx',)
NEW = ('ddtf-gl-shared', 'ddtf-gl-pd')
MI = ('BCIC-IV-2a', 'PhysioNet-MI')
WORD = {2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight', 9: 'Nine'}
ORD = {1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth', 6: 'sixth', 7: 'seventh', 8: 'eighth', 9: 'ninth', 10: 'tenth',
       11: 'eleventh', 12: 'twelfth'}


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


def best_ddtf(ds):
    return max((score(ds, m), m) for m in DDTF if score(ds, m) is not None)[1]


def p_first(ds, m):
    rk = ranked(ds, 'kfold', t.res)
    r = t.res[(ds, 'kfold', m)]
    return None if r is rk[0] else p_value(ds, 'kfold', rk[0], r, t.per_run)


def p_pair(ds, a, b):
    return p_value(ds, 'kfold', t.res[(ds, 'kfold', a)], t.res[(ds, 'kfold', b)], t.per_run)


def alone(ds, v):
    """(score, rank, n, p against the first) of dDTF-GL variant v ranked with the other models only; None if not run."""
    r = t.res.get((ds, 'kfold', v))
    if na(v, ds) or not r or not r.get('pooled'):
        return None
    rows = ranked(ds, 'kfold', t.res, alone=v)
    i = rows.index(r)
    return r['pooled'][head(ds)][0], i + 1, len(rows), (None if i == 0 else p_value(ds, 'kfold', rows[0], r, t.per_run))


def alone_cell(ds, v):
    a = alone(ds, v)
    if a is None:
        return na(v, ds) or 'running'
    return f'{a[0]:.3f} ({a[1]} / {a[2]})'


def alone_level(v):
    return [ds for ds in DATASETS if alone(ds, v) and (alone(ds, v)[3] is None or alone(ds, v)[3] >= 0.05)]


def rng(a, b, fmt='{:.2f}', sign=''):
    x, y = (sign + fmt).format(a), (sign + fmt).format(b)
    return x if x == y else f'{x}–{y}'


def firsts(m):
    return andlist(SHORT[ds] for ds in DATASETS if t.rank.get((ds, 'kfold', m), (99,))[0] == 1) or 'no setting'


def place(ds, m):
    r, n = t.rank[(ds, 'kfold', m)]
    return 'last' if r == n else 'second to last' if r == n - 1 else ORD[r]


first_model = {ds: ranked(ds, 'kfold', t.res)[0]['model'] for ds in DATASETS}
level = [ds for ds in DATASETS if (lambda rk: len(rk) > 1 and (p_value(ds, 'kfold', rk[0], rk[1], t.per_run) or 0) >= 0.05)(ranked(ds, 'kfold', t.res))]
dd_level = [ds for ds in DATASETS if p_first(ds, best_ddtf(ds)) is None or p_first(ds, best_ddtf(ds)) >= 0.05]
gain_mi = [score(ds, m) - score(ds, 'ddtf-gl-plus') for ds in MI for m in NEW]
p_mi_first = max(p_first(ds, m) for ds in MI for m in NEW)
p_mi_plus = max(p_pair(ds, 'ddtf-gl-plus', m) for ds in MI for m in NEW)
lab_top3 = sum(1 for ds in DATASETS if t.rank.get((ds, 'kfold', 'labram'), (99,))[0] <= 3)
_af = os.path.join(FOLDS, 'results', 'pdx_ablation.json')
ABL = json.load(open(_af)) if os.path.exists(_af) else {}
_xf = os.path.join(FOLDS, 'results', 'xgb_tuning.json')
XGB = json.load(open(_xf)) if os.path.exists(_xf) else []
BEST = {ds: best_setting(t, ds) for ds in DATASETS}
BROW = {ds: next(x for x in BEST[ds][1] if x[7]) for ds in DATASETS if BEST[ds]}      # (rank, n, model, feats, sets, score, MFLOPs, True)
first_alone = [ds for ds in DATASETS if ds in BROW and BROW[ds][0] == 1]
_nest = [json.load(open(f)) for f in glob.glob(os.path.join(FS, 'results', 'nested', '*.json'))]
N_FOLDS = sum(len(folds(ds)) for ds in DATASETS)
nest_done = {ds: sum(1 for r in _nest if r['target'] == ds and r.get('finished')) for ds in DATASETS}
nest_running = [SHORT[ds] for ds in DATASETS if nest_done[ds] < len(folds(ds))]
loso_net = [(m, ds) for ds in DATASETS for m in MODELS if not m.startswith('ddtf') and not na(m, ds)
            and not (t.res.get((ds, 'loso', m)) or {}).get('pooled')]
loso_left = [f'{MLABEL[m]} on {andlist(SHORT[ds] for mm, ds in loso_net if mm == m)}' for m in dict.fromkeys(m for m, _ in loso_net)]
FSL = 'the feature search\'s dDTF-GL settings'
pdx_p = {ds: p_pair(ds, 'ddtf-gl-pd', 'ddtf-gl-pdx') for ds in PDX}

# ---------------- I. tasks ----------------
section('I. Task achieved Last Week')
para(T_TASK, 'The dDTF-GL settings complete under subject K-fold. ',
     'Ran the motor-imagery set on all nine settings, the shared set on SEED-V and STEW 3-level, and the per-dataset search on SEED-V '
     f'and STEW 3-level (12/4–12/5). The per-dataset set is now first on {firsts("ddtf-gl-pd")} (Figure A, Table 3).')
para(T_TASK, 'The per-dataset set, extended (USC CARC). ',
     'On the four settings where it ranked third or lower, seven candidates fixed in advance (new raw and generated features; on '
     'Sleep-EDF-78 the neighbouring epochs and HMM smoothing), one chosen inside each fold on non-test subjects: Sleep-EDF-78 κ '
     f'{kf("SleepEDF", "ddtf-gl-pd")} → {kf("SleepEDF", "ddtf-gl-pdx")} ({fmt_p(pdx_p["SleepEDF"])}); no gain on motor imagery or '
     'MentalArithmetic (Table 5).')
if XGB:
    para(T_TASK, 'XGBoost tuning (USC CARC). ',
         f'Where the best variant still ranks below the top three ({andlist(dict.fromkeys(SHORT[o["dataset"]] for o in XGB))}): early '
         'stopping and 16 random XGBoost settings, chosen on each fold\'s validation subjects. No gain and no rank change (Table 6).')
para(T_TASK, 'Compute and the best setting per dataset. ',
     'Inference FLOPs per sample of every model and dDTF-GL variant, the variants counted on the features they use (Tables 7–8); per '
     'dataset, the dDTF-GL setting with the best rank alone with the other methods, its features and settings, next to every method\'s '
     'rank and FLOPs (Table 9, Figure B); every feature the variants draw on (Appendix A).')
para(T_TASK, 'Nested search (USC CARC). ',
     'The per-dataset search repeated inside each K-fold fold, three selections, and two cost-aware choices: '
     f'{sum(nest_done.values())} of {N_FOLDS} folds done' + (f'; {andlist(nest_running)} still running' if nest_running else '')
     + '. Results in the next report.')
para(T_TASK, 'LOSO. ',
     'ATCNet\'s 78 Sleep-EDF-78 folds (CARC, done 12/4) and the other networks\' Sleep-EDF-78 LOSO (12/5) are in. '
     + 'Still to run: ' + andlist(loso_left + [FSL]) + ', paused on mcl-server since 12/6 while labmates need its CPUs.')
para(T_TASK, 'Docs. ', 'SUMMARY.md and the dDTF-GL READMEs carry every table here; this report and its slides are generated from the runs '
     '(tools/folds/report/make_report_1208.py, make_deck_1208.py).')

# ---------------- II. feedback ----------------
section('II. Feedback and Interaction')
para(T_FBHDR, 'Prof. Kuo’s Feedback'); put(copy.deepcopy(T_EMPTY))
para(T_FBHDR, 'Labmates Feedback'); put(copy.deepcopy(T_EMPTY)); put(copy.deepcopy(T_EMPTY))

# ---------------- III. report ----------------
section('III. Report')
para(T_SUB, 'Setting and dDTF-GL variants')
rows = []
for ds in DATASETS:
    f = folds(ds)
    rows.append([SHORT[ds], str(len({x for g in f for x in g['test']})), str(len(f)),
                 f'{len(f[0]["train"])} / {len(f[0]["val"])} / {len(f[0]["test"])}', {'Mumtaz2016': 'class', 'SleepEDF': 'age'}.get(ds, '–'),
                 '0' if ds == 'SleepEDF' else '0–4' if ds.startswith('STEW') else '0–2',
                 {'balanced_acc': 'balanced accuracy', 'kappa': 'κ', 'accuracy': 'accuracy'}[head(ds)]])
caption('Table 1. The subject K-fold setting of every result in this report: pinned folds (tools/folds); every subject is a test '
        'subject once; in each fold 20% of the non-test subjects (pinned draw) validate and the rest train.')
table(['Setting', 'Subjects', 'K', 'Fold 0: train / val / test', 'Strata', 'Seeds', 'Score'], rows, [1500, 900, 450, 2000, 900, 900, 1450])
lead('Networks.', 'Each runs its dataset\'s shared pipeline unchanged (samples, preprocessing, recipe) and keeps the epoch with the best '
     'validation κ (AUROC on the binary tasks).')
lead('dDTF-GL variants.', 'No epochs: each trains on the fold\'s training subjects with its configuration (Table 2). The configurations of '
     'dDTF-GL+ and of the feature search\'s three sets were chosen once, on the fixed splits\' validation subjects, and run unchanged in '
     'every fold; the extension and the nested variants choose inside each fold, on the fold\'s non-test subjects only.')
lead('Score.', 'The test predictions of a seed\'s K folds are pooled into one score (every sample predicted once, by a model that never '
     'saw its subject) and averaged over seeds; ranks are among the models with a result; p is a Wilcoxon signed-rank test (two-sided; '
     'exact for up to 50 pairs with no ties or zero differences, otherwise the normal approximation with tie correction) over the '
     '(seed, fold) runs.')
for k in ('windows', 'metric'):
    lead(EXPLAIN[k][0] + '.', EXPLAIN[k][1][:1].upper() + EXPLAIN[k][1][1:])
VARS = ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx', 'ddtf-gl-nested', 'ddtf-gl-nested-g0',
        'ddtf-gl-nested-all', 'ddtf-gl-nested-cheap', 'ddtf-gl-nested-cheap-tight')
rows = [[MLABEL.get(v, v)] + list(SHORTDEF[v]) for v in VARS]
caption('Table 2. The dDTF-GL variants. All end in the same kind of chain (standardise, optional feature selection, projection features, '
        'XGBoost); they differ in the feature blocks, in how much is chosen per dataset and in which subjects it is chosen on. The 14 '
        'blocks: dDTF-GL+\'s four and ten new ones (Appendix A). The nested variants and the two cost-aware choices run on CARC '
        f'({sum(nest_done.values())} of {N_FOLDS} folds on {DATE[:5]}); their results come in the next report.')
table(['Variant', 'Feature blocks', 'How the blocks are chosen', 'Chain', 'Chosen on', 'Under K-fold'], rows, [1350, 1550, 1700, 1500, 1500, 1500])

para(T_SUB, 'Every model under subject K-fold')
figure(os.path.join(FIGS, 'fig_ranks.png'), 6.4)
caption('Figure A. Rank under subject K-fold (setting: Table 1; dDTF-GL variants: Table 2; 1 = best of n, darkest) and score of every '
        'model on every setting. bd: braindecode\'s implementation. L-SeqSleepNet runs on Sleep-EDF-78 only; the extension on four settings.')
rows = []
for ds in DATASETS:
    rk = ranked(ds, 'kfold', t.res)
    a, b = rk[0]['model'], rk[1]['model']
    m = best_ddtf(ds)
    p = p_first(ds, m)
    rows.append([SHORT[ds], f'{MLABEL[a]} {kf(ds, a)}', f'{MLABEL[b]} {kf(ds, b)} ({pbest(ds, b)})',
                 f'{MLABEL[m].replace("dDTF-GL ", "")} {kf(ds, m)} ({rank(ds, m)}{"" if p is None else ", " + fmt_p(p)})'])
caption('Table 3. Subject K-fold (setting: Table 1): the first two models of each setting (Wilcoxon p of the second against the first '
        'over the (seed, fold) runs) and the best of dDTF-GL, dDTF-GL+ and the feature search\'s three sets (rank / n, p against the '
        'first). Balanced accuracy; Sleep-EDF-78 κ; STEW accuracy.')
table(['Setting', 'First', 'Second (vs. first)', 'Best dDTF-GL variant (rank, vs. first)'], rows, [1400, 2000, 2600, 3000])
lead('The first place moves from dataset to dataset.', f'{WORD[len(set(first_model.values()))]} different models are first somewhere; '
     f'on {len(level)} of 9 settings the first is within noise of the second (Table 3).')
stew2 = ranked('STEW-rest', 'kfold', t.res)
stew3 = ranked('STEW-rating3', 'kfold', t.res)
lead(f'A dDTF-GL variant is first or level with the first on {len(dd_level)} of 9 settings',
     '(' + ', '.join(SHORT[x] for x in dd_level) + '). The per-dataset set is clearly first on both STEW tasks '
     f'({kf("STEW-rest", "ddtf-gl-pd")} against {MLABEL[stew2[1]["model"]]} {kf("STEW-rest", stew2[1]["model"])}, '
     f'{fmt_p(p_value("STEW-rest", "kfold", stew2[0], stew2[1], t.per_run))}; {kf("STEW-rating3", "ddtf-gl-pd")} against '
     f'{MLABEL[stew3[1]["model"]]} {kf("STEW-rating3", stew3[1]["model"])}, {fmt_p(p_value("STEW-rating3", "kfold", stew3[0], stew3[1], t.per_run))}).')
lead('Motor imagery stays with the networks.', f'The feature search\'s blocks lift dDTF-GL from last to '
     f'{rng(min(score(MI[0], m) for m in NEW), max(score(MI[0], m) for m in NEW))} on BCI-IV-2a and '
     f'{rng(min(score(MI[1], m) for m in NEW), max(score(MI[1], m) for m in NEW))} on PhysioNet-MI '
     f'({rng(min(gain_mi), max(gain_mi), sign="+")} over dDTF-GL+), still below the best network on both '
     f'({fmt_p(p_mi_first).replace("p = ", "p ≤ ")}).')
lead('Sleep staging stays with the sequence models.', f'L-SeqSleepNet (κ {kf("SleepEDF", "lseqsleepnet")}) is first; with the '
     f'neighbouring epochs the networks see, the extended per-dataset set is {ORD[t.rank[("SleepEDF", "kfold", "ddtf-gl-pdx")][0]]} '
     f'({kf("SleepEDF", "ddtf-gl-pdx")}, Table 5).')
lead('Foundation models.', f'LaBraM-Base is first on {firsts("labram")} and in the top three on {lab_top3} of 9 settings; CBraMod is '
     f'first on {firsts("cbramod")} and {place("MentalArithmetic", "cbramod")} on MentalArithmetic.')

para(T_SUB, 'Each dDTF-GL variant alone with the other methods')
rows = [[SHORT[ds]] + [alone_cell(ds, v) for v in ALONE] for ds in DATASETS]
caption('Table 4. Each dDTF-GL variant ranked alone with the eight other methods (no other dDTF-GL variant in the field; nine on '
        'Sleep-EDF-78): score (rank / n). Extended: the per-dataset set extended (Table 5), run where the per-dataset set ranked third or lower.')
table(['Setting', 'dDTF-GL', 'dDTF-GL+', 'Shared set', 'Per-dataset set', 'Motor-imagery set', 'Extended'], rows,
      [1200, 1300, 1300, 1300, 1300, 1300, 1300])
lead('Alone with the other methods,', 'each variant is first or level with the first on: ' +
     '; '.join(f'{MLABEL[v].replace("dDTF-GL ", "")} {len(alone_level(v))} of {sum(1 for ds in DATASETS if alone(ds, v))}'
               for v in ALONE if any(alone(ds, v) for ds in DATASETS)) + ' settings run (p ≥ 0.05 against the first).')
below3 = [ds for ds in DATASETS if ds in BROW and BROW[ds][0] > 3]
_bl = sorted({BROW[ds][0] for ds in below3})
lead('Below the top three:', f'{andlist(SHORT[ds] for ds in below3)}, where even the best variant ranks '
     + (f'{ORD[_bl[0]]} alone with the other methods' if len(_bl) == 1 else andlist(f'{ORD[BROW[ds][0]]} on {SHORT[ds]}' for ds in below3))
     + ' (Table 4). The next part is the attempts to close that gap.')

para(T_SUB, 'Closing the gap: new features, context, classifier tuning')
if ABL and all(score(ds, 'ddtf-gl-pdx') is not None for ds in PDX):
    def chosen(ds):
        cnt = {}
        for c in ABL[ds]['chosen'].values():
            cnt[c] = cnt.get(c, 0) + 1
        return ', '.join(f'{CAND.get(c, c)} ×{n}' for c, n in sorted(cnt.items(), key=lambda kv: -kv[1]))

    rows = [[SHORT[ds], f'{kf(ds, "ddtf-gl-pd")} ({rank(ds, "ddtf-gl-pd")})', f'{kf(ds, "ddtf-gl-pdx")} ({rank(ds, "ddtf-gl-pdx")})',
             f'{score(ds, "ddtf-gl-pdx") - score(ds, "ddtf-gl-pd"):+.3f} ({fmt_p(pdx_p[ds])})'.replace('-', '−'), chosen(ds)] for ds in PDX]
    caption('Table 5. The per-dataset set, extended, on the four settings where the per-dataset set ranked third or lower alone with the '
            'other methods. Seven candidates per dataset, fixed in advance: the per-dataset set alone or with new raw features (entropy / '
            'fractal / 1/f numbers per channel; wPLI between channels) or generated ones fitted on the fold\'s training subjects '
            '(tangent-space and CSP features of the band covariances; Sleep-EDF-78: the ±1 / ±2 neighbouring epochs inside the 20-epoch '
            'sequence the sleep networks see, HMM smoothing). Each fold chose one by 3-fold cross-validation over its non-test subjects; '
            'score (rank / n among all models), change and Wilcoxon p against the per-dataset set.')
    table(['Setting', 'Per-dataset set', 'Extended', 'Change (p)', 'Chosen in the folds'], rows, [1300, 1500, 1500, 1500, 3300])
    _sl = t.res[('SleepEDF', 'kfold', 'ddtf-gl-pdx')]
    _top = ranked('SleepEDF', 'kfold', t.res)
    _lev = [r for r in _top[:_top.index(_sl)] if p_value('SleepEDF', 'kfold', r, _sl, t.per_run) >= 0.05]
    _below = [r for r in _top[:_top.index(_sl)] if r not in _lev]
    lead('Sleep-EDF-78: the neighbouring epochs close most of the gap.', f'With the context the networks already had, κ goes from '
         f'{kf("SleepEDF", "ddtf-gl-pd")} to {kf("SleepEDF", "ddtf-gl-pdx")} ({fmt_p(pdx_p["SleepEDF"])}), level with '
         + andlist(MLABEL[r['model']] for r in _lev) + ', and below only '
         + ', '.join(f'{MLABEL[r["model"]]} ({fmt_p(p_value("SleepEDF", "kfold", r, _sl, t.per_run))})' for r in _below)
         + f'. HMM smoothing alone reaches {ABL["SleepEDF"]["ablation"]["hmm"]["pooled"]["kappa"]:.3f}: the gap was context, not features.')
    lead('Motor imagery and MentalArithmetic: no gain.', 'Tangent-space and CSP features, the standard motor-imagery features, score '
         'below the per-dataset set across subjects on both motor-imagery datasets, and the folds mostly kept the set alone or added the '
         f'entropy block. On MentalArithmetic the folds split between CSP and tangent space, which score '
         f'{ABL["MentalArithmetic"]["ablation"]["csp"]["pooled"]["balanced_acc"]:.3f} and '
         f'{ABL["MentalArithmetic"]["ablation"]["ts"]["pooled"]["balanced_acc"]:.3f} over all folds (ablation, not a selection): with about '
         'ten subjects per inner group, the choice between close candidates is noise.')
if XGB:
    rows = []
    for o in XGB:
        ch = ', '.join(f'{c} ×{n}' for c, n in sorted(o['chosen'].items(), key=lambda kv: -kv[1]))
        b, v = o['best_candidate']
        rows.append([SHORT[o['dataset']], MLABEL[o['base']].replace('dDTF-GL ', ''), f"{o['base_score']:.3f}", f"{o['tuned_score']:.3f}",
                     f"{o['tuned_score'] - o['base_score']:+.3f} ({fmt_p(o['p'])})".replace('-0.', '−0.'),
                     f"{o['rank_before'][0]} → {o['rank_after'][0]} / {o['rank_after'][1]}", ch,
                     'the base' if b == 'base' else f'{b} {v:.3f}'])
    caption('Table 6. XGBoost tuning of the settings below the top three. The features, projections and feature counts of each base stay '
            'as they are; only the classifier changes. 18 candidates fixed before any run: the base unchanged; early stopping alone '
            '(learning rate 0.03, up to 3,000 trees, stopped after 100 rounds without gain on the fold\'s validation subjects); 16 '
            'settings drawn once with a pinned seed from depth {3, 4, 6, 8}, min_child_weight {1, 5, 20}, subsample {0.6, 0.8, 1.0}, '
            'colsample_bytree {0.3, 0.5, 0.8}, L2 {1, 5, 20} and balanced class weights or none, each with the same early stopping. '
            'For every fold and seed the candidate with the best validation κ is kept, as the networks keep their best validation epoch. '
            'Rank: alone with the other methods. Best with hindsight: the candidate with the best test score over all folds (not a selection).')
    table(['Setting', 'Base', 'Base score', 'Tuned', 'Change (p)', 'Rank alone', 'Chosen in the fold-seed runs', 'Best with hindsight'],
          rows, [1150, 1450, 700, 700, 1250, 950, 1950, 1050])
    lead('The classifier is not the bottleneck.', 'No base gains and no rank moves; even the best of the 18 candidates picked with '
         f'hindsight adds at most {max(o["best_candidate"][1] - o["base_score"] for o in XGB):.3f}, and on '
         f'{sum(1 for o in XGB if o["best_candidate"][0] == "base")} of {len(XGB)} bases the untuned setting is itself the best. '
         'BCI-IV-2a, with one validation subject per fold, often picks a setting that is better on validation and worse on test. What '
         'separates these settings from the first places is the features (motor imagery), not XGBoost.')

# compute: FLOPs of every model and variant, and the fewest FLOPs at the best dDTF-GL variant's rank
para(T_SUB, 'Compute: FLOPs per sample')
hdr, frows = flops_grid(MODELS)
hdr = [h.replace('Mumtaz2016', 'Mumtaz').replace('MentalArithmetic', 'Arithmetic') for h in hdr]
caption('Table 7. Inference FLOPs per sample (MFLOPs; a trial or window, a 30-s epoch on Sleep-EDF-78): networks by PyTorch\'s FLOP counter '
        '(tools/count_flops.py), dDTF-GL\'s maps analytically, the dDTF-GL variants from their own configuration and feature counts '
        '(tools/flops_gl.py): only the feature types a configuration uses, work shared between them counted once, a used feature type '
        'counted whole, and the classifier stages on the features left after selection. STEW: 2-class / 3-level where they differ.')
table(hdr, frows, [1900] + [880] * 7 + [1250])
_mf = load_flops()
_var = [_mf(ds, v) for ds in DATASETS for v in ('ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx') if _mf(ds, v) is not None]
_maps = [x for x in _var if x > 100]
_rest = [x for x in _var if x <= 100]
_eeg = [_mf(ds, 'eegnet') for ds in DATASETS if _mf(ds, 'eegnet') is not None]
_lab = [_mf(ds, 'labram') for ds in DATASETS if _mf(ds, 'labram') is not None]
lead('The dDTF maps are the only large cost.', f'Without them the feature search\'s variants need {fmt_mflops(min(_rest))}–'
     f'{fmt_mflops(max(_rest))} MFLOPs per sample (EEGNet {fmt_mflops(min(_eeg))}–{fmt_mflops(max(_eeg))}, LaBraM-Base '
     f'{fmt_mflops(min(_lab))}–{fmt_mflops(max(_lab))}); where a configuration uses the maps they cost '
     + ' and '.join(sorted({fmt_mflops(x) for x in _maps}, key=lambda z: float(z.replace(',', '')))) + '.')
rows, kept, lvl = [], 0, []
for ds in DATASETS:
    bc = cheapest_same_rank(t, ds)
    if bc is None:
        continue
    (rk, n, bv, bs, bf, br), (_, _, cv, cs, cf, cr) = bc
    if cv == bv:
        rows.append([SHORT[ds].replace('MentalArithmetic', 'Mental-Arithmetic'), f'{MLABEL[bv].replace("dDTF-GL ", "")} ({rk} / {n})', f'{bs:.3f}',
                     fmt_mflops(bf), 'already the cheapest', '', '', ''])
        continue
    pv = p_value(ds, 'kfold', br, cr, t.per_run)
    kept += 1
    if pv is not None and pv >= 0.05:
        lvl.append(f'{SHORT[ds]} (÷{bf / cf:,.0f})')
    rows.append([SHORT[ds], f'{MLABEL[bv].replace("dDTF-GL ", "")} ({rk} / {n})', f'{bs:.3f}', fmt_mflops(bf),
                 f'{MLABEL[cv].replace("dDTF-GL ", "")} ({rk} / {n})', f'{cs:.3f} ({fmt_p(pv)})', fmt_mflops(cf), f'÷{bf / cf:,.0f}'])
caption('Table 8. Fewer FLOPs at the same rank: for each setting the best dDTF-GL variant (its rank alone with the other methods under '
        'subject K-fold, then its score) and, among the variants with that same rank, the one with the fewest FLOPs; p: Wilcoxon over '
        'the (seed, fold) runs against the best variant. Read off the test results: a description, not a selection.')
table(['Setting', 'Best variant (rank)', 'Score', 'MFLOPs', 'Same rank, fewest FLOPs', 'Score (p)', 'MFLOPs', 'FLOPs'], rows,
      [1450, 1850, 650, 850, 1800, 1150, 850, 600])
lead(f'The rank holds with fewer FLOPs on {kept} of 9 settings.', 'The score stays level with the best variant on '
     + (andlist(lvl) if lvl else 'none') + '; elsewhere the cheaper variant keeps the rank with a lower score. Choosing on cost inside '
     'each fold, without the test results, is part of the nested search: the cheapest configuration whose inner score is within 0.002 '
     'of the nested choice (or not below it), never one costlier than the nested choice.')

# the best dDTF-GL setting per dataset with every method
para(T_SUB, 'Best dDTF-GL setting per dataset, with every method')
rows, bold = [], []
for ds in DATASETS:
    if BEST[ds] is None:
        continue
    line, mrows = BEST[ds]
    bold.append(len(rows))
    rows.append([SHORT[ds], '', '', '', line, ''])
    for rk, n, m, feats, sets, sc, f, dd in mrows:
        if dd:
            bold.append(len(rows))
        rows.append([MLABEL[m], f'{rk} / {n}', f'{sc:.3f}', fmt_mflops(f), feats, sets])
caption('Table 9. For each dataset (bold row: its subject K-fold setting) the dDTF-GL setting with the best rank alone with the other '
        'methods (on equal rank, the one with fewer FLOPs; bold), its features and settings, and every other method with its input, rank '
        'and score on the same ranking and its FLOPs (inference per sample, Table 7). The setting is picked from the test results (each '
        'variant\'s own configuration was chosen on validation subjects): what the family can reach, not one procedure\'s result.')
table(['Model', 'Rank', 'Score', 'MFLOPs', 'Features / input', 'Settings'], rows, [1500, 550, 600, 850, 2900, 2800], bold_rows=bold)
figure(os.path.join(FIGS, 'fig_rank_flops.png'), 6.4)
caption('Figure B. Table 9 drawn: for each dataset the rank alone with the other methods (1 = best, top) against inference FLOPs per '
        'sample (log scale); the best dDTF-GL setting in orange, every other method in grey with its name, marker shape by kind of model. '
        'Up and to the left is better: higher rank at lower cost.')
_bf = [BROW[ds][6] for ds in BROW]
lead(f'First on {len(first_alone)} of 9 datasets, at {fmt_mflops(min(_bf))}–{fmt_mflops(max(_bf))} MFLOPs per sample.',
     f'The best dDTF-GL setting is first alone with the other methods on {andlist(SHORT[ds] for ds in first_alone)}'
     + ('; none of these settings uses the dDTF maps' if not any('dDTF' in BROW[ds][3] for ds in BROW) else '')
     + f'. Below the top three it stays on {andlist(SHORT[ds] for ds in below3)} (Tables 5–6).')

para(T_SUB, 'Conclusion')
para(T_PLAIN, 'Where the dDTF-GL variants stayed below the top three, the gap on Sleep-EDF-78 was context: given the neighbouring epochs '
     f'the sleep networks see, the per-dataset set reaches κ {kf("SleepEDF", "ddtf-gl-pdx")}, level with all but '
     f'{andlist(MLABEL[r["model"]] for r in _below) if ABL else "the first"}. On motor imagery neither new features nor XGBoost tuning '
     'moves the rank: the gap there is the features themselves.')
para(T_PLAIN, f'Per dataset, the best dDTF-GL setting is first on {len(first_alone)} of 9 datasets at a fraction of a network\'s compute. '
     'Those settings are read off the test results; the nested search, which chooses inside each fold without them, gives the number '
     'one procedure reaches, and comes next.')
put(copy.deepcopy(T_TBL_P_AFTER))

# ---------------- IV. plan ----------------
section('IV. Plan for next week')
para(T_PLAN, 'Nested search: finish ' + (andlist(nest_running) if nest_running else 'the remaining folds') + ' on CARC, then the two '
     'cost-aware choices; report both against the settings here, in a new report.')
para(T_PLAN, 'LOSO: resume on mcl-server once labmates no longer need its CPUs: ' + andlist(loso_left + [FSL]) + '.')
para(T_PLAN, 'dDTF-GL on Sleep-EDF-78: give every variant, and the nested search, the neighbouring epochs the networks see.')
para(T_PLAN, 'Rewrite the review paper\'s results on subject K-fold.')

# ---------------- appendix: the feature pool ----------------
section('Appendix A. The feature pool')
caption('Table A1. Every feature the dDTF-GL variants draw on. Channels: computed within each channel or between channels. Raw: computed from '
        'each window alone, no fitting; generated: fitted on the training subjects of a run, then applied to every sample. Size: numbers '
        'per sample (BCI-IV-2a / STEW). Used by: the variant\'s subject K-fold configuration (the extension: every fold\'s choice). '
        + FEATURE_NOTES)
rows = [[f'{name} ({code})', what, chan, kind, time_, f'{size} ({bci} / {stew})', pool, used]
        for code, name, what, chan, kind, time_, size, bci, stew, pool, used in feature_rows()]
table(['Feature (code)', 'What it is', 'Channels', 'Raw / generated', 'Time scale', 'Size (BCI-IV-2a / STEW)', 'From', 'Used by'], rows,
      [1250, 2200, 1050, 1000, 750, 1050, 850, 1650])

d.save(OUT)
print('wrote', OUT)
