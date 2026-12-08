"""The 2026-12-03 weekly report (subject K-fold complete; the dDTF-GL feature-search settings ranked with every model) from the
2026-11-20 report as the formatting template, as the 2026-11-29 report (make_report.py, whose helpers this repeats).

Every number comes from tools/folds/results (collect.py, with the feature search's runs) through summary_tables.Tables.
usage: python make_report_1203.py <repo> <figures dir> <out.docx>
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
from summary_tables import (CAND, DATASETS, DDTF as DDTF_ALL, EXPLAIN, HERE as FOLDS, MLABEL, MODELS, PDX, SHORT, SHORTDEF, Tables,  # noqa: E402
                            FEATURE_NOTES, best_setting, cheapest_same_rank, feature_rows, flops_grid, fmt_mflops, fmt_p, head,
                            load_flops, na, p_value, ranked)

DATE = '12/03/2026'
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
    p.paragraph_format.keep_with_next = True      # the caption that follows stays on the figure's page
    p.add_run().add_picture(path, width=Inches(width_in))


# ---------------- numbers used in the text ----------------
DDTF = ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi')
NEW = ('ddtf-gl-shared', 'ddtf-gl-pd')
N_NET = sum(1 for r in json.load(open(os.path.join(REPO, 'tools/folds/results/runs.json')))      # K-fold network runs (STEW's are its
            if not r['model'].startswith('ddtf') and r['protocol'] == 'kfold' and not r['dataset'].startswith('STEW'))  # earlier ones)
firsts = {ds: ranked(ds, 'kfold', t.res)[0]['model'] for ds in DATASETS}
n_first_models = len(set(firsts.values()))
level = [ds for ds in DATASETS if (lambda rk: len(rk) > 1 and (p_value(ds, 'kfold', rk[0], rk[1], t.per_run) or 0) >= 0.05)(ranked(ds, 'kfold', t.res))]
FIX_FIRST = {ds: max(((m, v[ds]) for m, v in fixed.items() if ds in v), key=lambda kv: kv[1])[0] for ds in DATASETS}
# compared among the models with both a fixed-split and a K-fold score (a variant first under K-fold that never ran on the fixed
# split, as the per-dataset set on SEED-V, is not a change of first place)
KF_FIRST = {ds: next((r['model'] for r in ranked(ds, 'kfold', t.res) if ds in fixed.get(r['model'], {})), None) for ds in DATASETS}
changed = [ds for ds in DATASETS if not ds.startswith('STEW') and KF_FIRST[ds] != FIX_FIRST[ds]]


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
    """Settings where variant v, alone with the other models, is first or within noise of the first (p >= 0.05)."""
    return [ds for ds in DATASETS if alone(ds, v) and (alone(ds, v)[3] is None or alone(ds, v)[3] >= 0.05)]


def score(ds, m):
    r = t.res.get((ds, 'kfold', m))
    return r['pooled'][head(ds)][0] if r and r.get('pooled') else None


def best_ddtf(ds):
    c = [(score(ds, m), m) for m in DDTF if score(ds, m) is not None]
    return max(c)[1]


def p_first(ds, m):
    rk = ranked(ds, 'kfold', t.res)
    r = t.res[(ds, 'kfold', m)]
    return None if r is rk[0] else p_value(ds, 'kfold', rk[0], r, t.per_run)


def p_pair(ds, a, b):
    return p_value(ds, 'kfold', t.res[(ds, 'kfold', a)], t.res[(ds, 'kfold', b)], t.per_run)


WORD = {2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight', 9: 'Nine'}
ORD = {1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth', 6: 'sixth', 7: 'seventh', 8: 'eighth', 9: 'ninth', 10: 'tenth',
       11: 'eleventh', 12: 'twelfth'}


def rng(a, b, fmt='{:.2f}', sign=''):
    x, y = (sign + fmt).format(a), (sign + fmt).format(b)
    return x if x == y else f'{x}–{y}'


dd_level = [ds for ds in DATASETS if p_first(ds, best_ddtf(ds)) is None or p_first(ds, best_ddtf(ds)) >= 0.05]
MI = ('BCIC-IV-2a', 'PhysioNet-MI')
gain_mi = [score(ds, m) - score(ds, 'ddtf-gl-plus') for ds in MI for m in NEW]
p_mi_first = max(p_first(ds, m) for ds in MI for m in NEW)
p_mi_plus = max(p_pair(ds, 'ddtf-gl-plus', m) for ds in MI for m in NEW)
lab_top3 = sum(1 for ds in DATASETS if t.rank.get((ds, 'kfold', 'labram'), (99,))[0] <= 3)
pending = ([f'the shared set on {" and ".join(SHORT[ds] for ds in DATASETS if not na("ddtf-gl-shared", ds) and score(ds, "ddtf-gl-shared") is None)}']
           if any(not na('ddtf-gl-shared', ds) and score(ds, 'ddtf-gl-shared') is None for ds in DATASETS) else []) + \
          (['the motor-imagery set'] if any(score(ds, 'ddtf-gl-mi') is None for ds in DATASETS) else [])

# ---------------- I. tasks ----------------
section('I. Task achieved Last Week')
para(T_TASK, 'Subject K-fold complete for every model. ',
     f'Every model on every dataset on the same pinned subject folds, all seeds (the last runs finished 12/3): {N_NET:,} network runs '
     'and the dDTF-GL runs. L-SeqSleepNet and ATCNet completed Sleep-EDF-78 (L-SeqSleepNet is first there, level with four others).')
para(T_TASK, 'The dDTF-GL feature-search settings join the comparison. ',
     'The shared set (one feature set for every dataset: wavelet sub-band energy, the slow waveform below ~4 Hz, left-right band-power '
     'asymmetry, 1-s variance and Hjorth parameters) and the per-dataset sets (blocks and chain chosen per dataset on validation subjects) '
     'run on the same K-fold folds and seeds as every model and are ranked with them. Their LOSO runs are under way (716 runs, mcl-server '
     'CPU), and the shared set also runs on SEED-V and STEW 3 levels, which the search did not cover.')
para(T_TASK, 'LOSO on USC CARC. ',
     'ATCNet\'s 78 Sleep-EDF-78 LOSO folds, about three weeks on mcl-server, run as a Slurm job array on CARC Discovery (V100 / P100, '
     'about 15 h per fold, up to 36 at a time' + (f'; all 78 done on 12/4, κ {t.res[("SleepEDF", "loso", "bd-atcnet")]["pooled"]["kappa"][0]:.3f}'
     if (t.res.get(('SleepEDF', 'loso', 'bd-atcnet')) or {}).get('pooled') else '') + '); the other Sleep-EDF-78 networks run on '
     'mcl-server2 and ATCNet on SEED / SEED-V on mcl-server.')
para(T_TASK, 'Docs. ', 'SUMMARY.md, README.md, RESULTS.md and the method READMEs rank the new settings with every model; the tables and '
     'figures below are regenerated from the runs (tools/folds).')

# ---------------- II. feedback ----------------
section('II. Feedback and Interaction')
para(T_FBHDR, 'Prof. Kuo’s Feedback'); put(copy.deepcopy(T_EMPTY))
para(T_FBHDR, 'Labmates Feedback'); put(copy.deepcopy(T_EMPTY)); put(copy.deepcopy(T_EMPTY))

# ---------------- III. report ----------------
section('III. Report')
para(T_SUB, 'Setting and dDTF-GL variants')
rows = []
for ds in DATASETS:
    fj = json.load(open(os.path.join(FOLDS, ('STEW' if ds.startswith('STEW') else ds) + '.json')))
    f = fj['kfold'][{'STEW-rest': 'rest-task', 'STEW-rating3': 'rating3'}[ds]] if ds.startswith('STEW') else fj['kfold']
    rows.append([SHORT[ds], str(len({x for g in f for x in g['test']})), str(len(f)),
                 f'{len(f[0]["train"])} / {len(f[0]["val"])} / {len(f[0]["test"])}', {'Mumtaz2016': 'class', 'SleepEDF': 'age'}.get(ds, '–'),
                 '0' if ds == 'SleepEDF' else '0–4' if ds.startswith('STEW') else '0–2',
                 {'balanced_acc': 'balanced accuracy', 'kappa': 'κ', 'accuracy': 'accuracy'}[head(ds)]])
caption('Table 1. The subject K-fold setting of every result in this report: pinned folds (tools/folds); every subject is a test '
        'subject once; in each fold 20% of the non-test subjects (pinned draw) validate and the rest train.')
table(['Setting', 'Subjects', 'K', 'Fold 0: train / val / test', 'Strata', 'Seeds', 'Score'], rows, [1500, 900, 450, 2000, 900, 900, 1450])
lead('Networks.', 'Each runs its dataset\'s shared pipeline unchanged (samples, preprocessing, recipe) and keeps the epoch with the best '
     'validation κ (AUROC on the binary tasks).')
lead('dDTF-GL variants.', 'No epochs: each trains on the fold\'s training subjects with its configuration (Table 2); the validation '
     'subjects are only scored. The configurations of dDTF-GL+ and of the feature search\'s three sets were chosen once, on the fixed '
     'splits\' validation subjects, and run unchanged in every fold, so some of the subjects they were chosen on are test subjects '
     'here; the nested variant chooses inside each fold, on the fold\'s non-test subjects only.')
lead('Score.', 'The test predictions of a seed\'s K folds are pooled into one score (every sample predicted once, by a model that never '
     'saw its subject) and averaged over seeds; ranks are among the models with a result; p is a Wilcoxon signed-rank test (two-sided; exact for up to 50 pairs with no ties or zero differences, otherwise the normal approximation with tie correction) over the '
     '(seed, fold) runs. LOSO, where shown: one subject per test fold, seed 0.')
for k in ('windows', 'metric', 'seeds', 'strata'):
    lead(EXPLAIN[k][0] + '.', EXPLAIN[k][1][:1].upper() + EXPLAIN[k][1][1:])
rows = [[MLABEL.get(v, v)] + list(SHORTDEF[v]) for v in ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx',
                                                       'ddtf-gl-nested', 'ddtf-gl-nested-g0', 'ddtf-gl-nested-all')]
caption('Table 2. The dDTF-GL variants. All end in the same kind of chain (standardise, optional feature selection, projection features, '
        'XGBoost); they differ in the feature blocks, in how much is chosen per dataset and in which subjects it is chosen on. The 14 '
        'blocks: dDTF-GL+\'s four and ten new ones (wavelet energy, the slow waveform below ~4 Hz, band-power ratios and asymmetry, '
        'statistics, coherence). The three nested variants are queued on CARC.')
table(['Variant', 'Feature blocks', 'How the blocks are chosen', 'Chain', 'Chosen on', 'Under K-fold'], rows, [1350, 1550, 1700, 1500, 1500, 1500])
for k in ('blocks', 'nested'):
    lead(EXPLAIN[k][0] + '.', EXPLAIN[k][1][:1].upper() + EXPLAIN[k][1][1:])

para(T_SUB, 'Every model under subject K-fold')
lead('The ranking.', 'Figure A shows every model\'s rank and score on every setting, with the dDTF-GL variants as the last rows; '
     'Table 3 the first two per setting and the best dDTF-GL variant.')
figure(os.path.join(FIGS, 'fig_ranks.png'), 6.4)
caption('Figure A. Rank under subject K-fold (setting: Table 1; dDTF-GL variants: Table 2; 1 = best of n, darkest) and score of every model on every setting. bd: braindecode\'s '
        'implementation. L-SeqSleepNet runs on Sleep-EDF-78 only'
        + ('; still running: ' + ', '.join(pending) if pending else '') + '.')
rows = []
for ds in DATASETS:
    rk = ranked(ds, 'kfold', t.res)
    a, b = rk[0]['model'], rk[1]['model']
    m = best_ddtf(ds)
    p = p_first(ds, m)
    rows.append([SHORT[ds], f'{MLABEL[a]} {kf(ds, a)}', f'{MLABEL[b]} {kf(ds, b)} ({pbest(ds, b)})',
                 f'{MLABEL[m].replace("dDTF-GL ", "")} {kf(ds, m)} ({rank(ds, m)}{"" if p is None else ", " + fmt_p(p)})'])
caption('Table 3. Subject K-fold (setting: Table 1): the first two models of each setting (Wilcoxon p of the second against the first over the (seed, fold) '
        'runs) and the best of the four dDTF-GL variants (rank / n, p against the first). Balanced accuracy; Sleep-EDF-78 κ; STEW accuracy.')
table(['Setting', 'First', 'Second (vs. first)', 'Best dDTF-GL variant (rank, vs. first)'], rows, [1400, 2000, 2600, 3000])
lead('The first place moves from dataset to dataset.', f'{WORD[n_first_models]} different models are first somewhere; on {len(level)} of 9 '
     'settings the first is within noise of the second (Table 3).')
lead('A dDTF-GL variant is first or level with the first on ' + f'{len(dd_level)} of 9 settings',
     '(' + ', '.join(SHORT[d] for d in dd_level) + '). The per-dataset set is clearly first on STEW 2-class '
     f'({kf("STEW-rest", "ddtf-gl-pd")} against {MLABEL[ranked("STEW-rest", "kfold", t.res)[1]["model"]]} '
     f'{kf("STEW-rest", ranked("STEW-rest", "kfold", t.res)[1]["model"])}, {fmt_p(p_value("STEW-rest", "kfold", ranked("STEW-rest", "kfold", t.res)[0], ranked("STEW-rest", "kfold", t.res)[1], t.per_run))}; '
     'its blocks there are wavelet energy and coherence between channels), and first on SEED '
     f'({kf("SEED", "ddtf-gl-pd")}, level with the shared set).')
lead('Motor imagery: the new blocks lift dDTF-GL from last to the middle.', f'With the slow waveform below ~4 Hz both new settings reach '
     f'{rng(min(score(d, m) for d in MI[:1] for m in NEW), max(score(d, m) for d in MI[:1] for m in NEW))} on BCI-IV-2a and '
     f'{rng(min(score(d, m) for d in MI[1:] for m in NEW), max(score(d, m) for d in MI[1:] for m in NEW))} on PhysioNet-MI, '
     f'{rng(min(gain_mi), max(gain_mi), sign="+")} over dDTF-GL+ ({fmt_p(p_mi_plus).replace("p = ", "p ≤ ")}), but stay below the best '
     f'network on both ({fmt_p(p_mi_first).replace("p = ", "p ≤ ")}).')
lead('Sleep staging still belongs to the sequence models.', f'L-SeqSleepNet (κ {kf("SleepEDF", "lseqsleepnet")}), braindecode\'s '
     'DeepSleepNet, LaBraM-Base, ATCNet and CBraMod are level at the top; the best dDTF-GL variant that classifies each 30-s epoch '
     f'alone is {ORD[t.rank[("SleepEDF", "kfold", best_ddtf("SleepEDF"))][0]]} ({kf("SleepEDF", best_ddtf("SleepEDF"))})'
     + (f'; given the neighbouring epochs the networks see, {ORD[t.rank[("SleepEDF", "kfold", "ddtf-gl-pdx")][0]]} '
        f'({kf("SleepEDF", "ddtf-gl-pdx")}, Table 6).' if score('SleepEDF', 'ddtf-gl-pdx') is not None else '.'))
def firsts(m):
    return ' and '.join(SHORT[ds] for ds in DATASETS if t.rank.get((ds, 'kfold', m), (99,))[0] == 1) or 'no setting'


def place(ds, m):
    r, n = t.rank[(ds, 'kfold', m)]
    return 'last' if r == n else 'second to last' if r == n - 1 else ORD[r]


lead('Foundation models.', f'LaBraM-Base is first on {firsts("labram")} and in the top three on {lab_top3} of 9 settings; '
     f'CBraMod is first on {firsts("cbramod")} and {place("MentalArithmetic", "cbramod")} on MentalArithmetic.')

para(T_SUB, 'The dDTF-GL variants')
rows = []
for ds in DATASETS:
    rows.append([SHORT[ds]] + [(na(m, ds) or (f'{kf(ds, m)} ({rank(ds, m)})' if score(ds, m) is not None else 'running')) for m in DDTF])
caption('Table 4. Subject K-fold score (rank / n among all models; setting: Table 1) of dDTF-GL (the paper\'s chain), dDTF-GL+ (its four blocks and chain '
        'tuned per dataset), and the feature search\'s shared set, per-dataset sets and motor-imagery set (wava+rtime+asym, every dataset).')
table(['Setting', 'dDTF-GL', 'dDTF-GL+', 'Shared set', 'Per-dataset set', 'Motor-imagery set'], rows, [1300, 1550, 1550, 1550, 1600, 1550])
rows = [[SHORT[ds]] + [alone_cell(ds, v) for v in DDTF] for ds in DATASETS]
caption('Table 5. Each dDTF-GL variant ranked alone with the eight other methods (no other dDTF-GL variant in the field): score (rank / n).')
table(['Setting', 'dDTF-GL', 'dDTF-GL+', 'Shared set', 'Per-dataset set', 'Motor-imagery set'], rows, [1300, 1550, 1550, 1550, 1600, 1550])
lead('Alone with the other models,', 'each variant is first or level with the first on: ' +
     '; '.join(f'{MLABEL[v].replace("dDTF-GL ", "")} {len(alone_level(v))} of {sum(1 for ds in DATASETS if alone(ds, v))}'
               for v in DDTF if any(alone(ds, v) for ds in DATASETS)) +
     ' settings run (p ≥ 0.05 against the first). Every grid is in SUMMARY.md, Section 2.')
gains = {ds: max(score(ds, m) for m in NEW if score(ds, m) is not None) - score(ds, 'ddtf-gl-plus')
         for ds in DATASETS if any(score(ds, m) is not None for m in NEW)}
up = sorted((g, ds) for ds, g in gains.items() if g > 0.01)[::-1]
lead('The new blocks help most where dDTF-GL+ was weakest.', 'Best new setting against dDTF-GL+: ' +
     ', '.join(f'{SHORT[ds]} +{g:.3f}' for g, ds in up) + '; elsewhere within ±0.01. Neither new setting uses the dDTF maps themselves: '
     'the shared set is wavelet energy, the slow waveform, asymmetry and 1-s variance; the per-dataset sets add coherence on both STEW tasks '
     'and use the maps\' graph summaries on Mumtaz2016 and SEED-V.')
both = [ds for ds in DATASETS if score(ds, 'ddtf-gl-pd') is not None and score(ds, 'ddtf-gl-shared') is not None]
diff = {ds: score(ds, 'ddtf-gl-shared') - score(ds, 'ddtf-gl-pd') for ds in both}
lead('One set for every dataset is nearly enough.', f'The shared set is within 0.01 of the per-dataset sets on '
     f'{sum(1 for v in diff.values() if abs(v) <= 0.01)} of {len(both)} settings; elsewhere: ' +
     ', '.join(f'{SHORT[ds]} ' + f'{v:+.3f}'.replace('-', '−') for ds, v in diff.items() if abs(v) > 0.01) + ' (shared minus per-dataset).')
lead('A caveat for the comparison.', 'The new settings\' blocks and chains, like dDTF-GL+\'s, were chosen on the fixed splits\' '
     'validation subjects, some of whom are test subjects in these folds, and from 14 candidate blocks; the networks ran with fixed '
     'recipes. A search inside each fold would remove that advantage.')

# the per-dataset set, extended (added 2026-12-04; fs_improve.py): only once every fold of the four datasets is in
_af = os.path.join(FOLDS, 'results', 'pdx_ablation.json')
ABL = json.load(open(_af)) if os.path.exists(_af) else {}
PDX_DONE = all(score(ds, 'ddtf-gl-pdx') is not None for ds in PDX)
if PDX_DONE:
    def chosen(ds):
        cnt = {}
        for c in ABL[ds]['chosen'].values():
            cnt[c] = cnt.get(c, 0) + 1
        return ', '.join(f'{CAND.get(c, c)} ×{n}' for c, n in sorted(cnt.items(), key=lambda kv: -kv[1]))

    def pdx_p(ds):
        return fmt_p(p_value(ds, 'kfold', t.res[(ds, 'kfold', 'ddtf-gl-pd')], t.res[(ds, 'kfold', 'ddtf-gl-pdx')], t.per_run))

    rows = [[SHORT[ds], f'{kf(ds, "ddtf-gl-pd")} ({rank(ds, "ddtf-gl-pd")})', f'{kf(ds, "ddtf-gl-pdx")} ({rank(ds, "ddtf-gl-pdx")})',
             f'{score(ds, "ddtf-gl-pdx") - score(ds, "ddtf-gl-pd"):+.3f} ({pdx_p(ds)})'.replace('-', '−'), chosen(ds)] for ds in PDX]
    caption('Table 6. The per-dataset set, extended (added 2026-12-04), on the four settings where the per-dataset set ranked third or '
            'lower alone with the other models. Seven candidates per dataset, fixed in advance: the per-dataset set alone or with new raw '
            'features (entropy / fractal / 1/f numbers per channel; wPLI between channels) or generated ones fitted on the fold\'s '
            'training subjects (tangent-space and CSP features of the band covariances; Sleep-EDF-78: the ±1 / ±2 neighbouring epochs '
            'inside the 20-epoch sequence the sleep networks see, HMM smoothing). Each fold chose one by 3-fold cross-validation over its '
            'non-test subjects; score (rank / n among all models), change and Wilcoxon p against the per-dataset set.')
    table(['Setting', 'Per-dataset set', 'Extended', 'Change (p)', 'Chosen in the folds'], rows, [1300, 1500, 1500, 1500, 3300])
    _sl = t.res[('SleepEDF', 'kfold', 'ddtf-gl-pdx')]
    _top = ranked('SleepEDF', 'kfold', t.res)
    _lev = [r for r in _top[:_top.index(_sl)] if p_value('SleepEDF', 'kfold', r, _sl, t.per_run) >= 0.05]
    _below = [r for r in _top[:_top.index(_sl)] if r not in _lev]
    lead('Sleep-EDF-78: the neighbouring epochs close most of the gap.', f'With the context the networks already had, κ goes from '
         f'{kf("SleepEDF", "ddtf-gl-pd")} to {kf("SleepEDF", "ddtf-gl-pdx")} ({pdx_p("SleepEDF")}), level with '
         + (', '.join(MLABEL[r['model']] for r in _lev[:-1]) + ' and ' + MLABEL[_lev[-1]['model']] if len(_lev) > 1 else MLABEL[_lev[0]['model']])
         + ', and below only '
         + ', '.join(f'{MLABEL[r["model"]]} ({fmt_p(p_value("SleepEDF", "kfold", r, _sl, t.per_run))})' for r in _below)
         + f'. HMM smoothing alone reaches {ABL["SleepEDF"]["ablation"]["hmm"]["pooled"]["kappa"]:.3f}: the gap was context, not features.')
    _xf = os.path.join(FOLDS, 'results', 'xgb_tuning.json')
    if os.path.exists(_xf):
        _x = json.load(open(_xf))
        lead('XGBoost tuning does not help either.', 'Tuning the classifier of the settings below the top three (18 candidates: the base, '
             'early stopping on the fold\'s validation subjects, 16 random settings of depth, min_child_weight, subsampling, L2 and class '
             'weights; the best validation κ kept per fold and seed, as the networks keep their best epoch): '
             + '; '.join(f"{SHORT[o['dataset']]} {MLABEL[o['base']].replace('dDTF-GL ', '')} {o['base_score']:.3f} → {o['tuned_score']:.3f} "
                         f"({fmt_p(o['p'])}, rank {o['rank_before'][0]} → {o['rank_after'][0]})" for o in _x)
             + f". The best candidate with hindsight adds at most {max(o['best_candidate'][1] - o['base_score'] for o in _x):.3f}: the "
             'classifier is not the bottleneck.')
    lead('Motor imagery and MentalArithmetic: no gain.', 'Tangent-space and CSP features, the standard motor-imagery features, score '
         'below the per-dataset set across subjects on both motor-imagery datasets, and the folds mostly kept the set alone or added the '
         f'entropy block. On MentalArithmetic the folds split between CSP and tangent space, which score '
         f'{ABL["MentalArithmetic"]["ablation"]["csp"]["pooled"]["balanced_acc"]:.3f} and '
         f'{ABL["MentalArithmetic"]["ablation"]["ts"]["pooled"]["balanced_acc"]:.3f} over all folds (ablation, not a selection): with about '
         'ten subjects per inner group, the choice between close candidates is noise.')

# compute (added 2026-12-06): FLOPs of every model and variant, and the fewest FLOPs at the best dDTF-GL variant's rank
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
rows, kept, level = [], 0, []
for ds in DATASETS:
    bc = cheapest_same_rank(t, ds)
    if bc is None:
        continue
    (rk, n, bv, bs, bf, br), (_, _, cv, cs, cf, cr) = bc
    if cv == bv:
        rows.append([SHORT[ds].replace('MentalArithmetic', 'Mental-Arithmetic'), f'{MLABEL[bv].replace("dDTF-GL ", "")} ({rk} / {n})', f'{bs:.3f}', fmt_mflops(bf), 'already the cheapest', '', '', ''])
        continue
    pv = p_value(ds, 'kfold', br, cr, t.per_run)
    kept += 1
    if pv is not None and pv >= 0.05:
        level.append(f'{SHORT[ds]} (÷{bf / cf:,.0f})')
    rows.append([SHORT[ds], f'{MLABEL[bv].replace("dDTF-GL ", "")} ({rk} / {n})', f'{bs:.3f}', fmt_mflops(bf),
                 f'{MLABEL[cv].replace("dDTF-GL ", "")} ({rk} / {n})', f'{cs:.3f} ({fmt_p(pv)})', fmt_mflops(cf), f'÷{bf / cf:,.0f}'])
caption('Table 8. Fewer FLOPs at the same rank: for each setting the best dDTF-GL variant (its rank alone with the other methods under '
        'subject K-fold, then its score) and, among the variants with that same rank, the one with the fewest FLOPs; p: Wilcoxon over '
        'the (seed, fold) runs against the best variant. Read off the test results: a description, not a selection.')
table(['Setting', 'Best variant (rank)', 'Score', 'MFLOPs', 'Same rank, fewest FLOPs', 'Score (p)', 'MFLOPs', 'FLOPs'], rows,
      [1450, 1850, 650, 850, 1800, 1150, 850, 600])
lead('The rank holds with fewer FLOPs on ' + f'{kept} of 9 settings.', 'The score stays level with the best variant on '
     + (', '.join(level) if level else 'none') + '; elsewhere the cheaper variant keeps the rank with a lower score. A cost-aware '
     'choice made inside each fold (the cheapest configuration within the search\'s own 0.005 tolerance of the best inner score) is '
     'running with the nested search.')

# the best dDTF-GL setting per dataset with every method (added 2026-12-07)
para(T_SUB, 'Best dDTF-GL setting per dataset, with every method')
rows, bold = [], []
for ds in DATASETS:
    bs = best_setting(t, ds)
    if bs is None:
        continue
    line, mrows = bs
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
caption('Figure C. Table 9 drawn: for each dataset the rank alone with the other methods (1 = best, top) against inference FLOPs per '
        'sample (log scale); the best dDTF-GL setting in orange, every other method in grey with its name, marker shape by kind of model. '
        'Up and to the left is better: higher rank at lower cost.')

para(T_SUB, 'What changed from the fixed splits')
figure(os.path.join(FIGS, 'fig_slopes.png'), 6.4)
caption('Figure B. Score on the fixed split (left) and under subject K-fold (right; Table 1) for every model, per dataset; the dDTF-GL '
        'variants in colour, every other model grey. STEW is not shown: its fixed split was already its 7 folds.')
mumtaz_drop = [fixed[m]['Mumtaz2016'] - score('Mumtaz2016', m) for m in fixed if 'Mumtaz2016' in fixed[m] and score('Mumtaz2016', m) is not None]
lead(f'The first place changes on {len(changed)} of the seven fixed-split datasets', '(' + ', '.join(SHORT[d] for d in changed) + '). '
     f'Mumtaz2016\'s 11 fixed test subjects were easy: every model is {min(mumtaz_drop):.2f}–{max(mumtaz_drop):.2f} lower across folds, '
     'and DGCNN\'s clear lead there (0.962) does not survive.')

para(T_SUB, 'Conclusion')
para(T_PLAIN, 'Cross-validated over all subjects, no model wins everywhere. With the feature search\'s blocks, the no-network dDTF-GL '
     f'chain is first or level with the first on {len(dd_level)} of 9 settings and leaves the bottom of the motor-imagery tables, while '
     'the sequence models keep sleep staging and the networks keep the first places on motor imagery.')
if PDX_DONE:
    para(T_PLAIN, f'Given the neighbouring epochs the sleep networks see, the per-dataset set reaches κ {kf("SleepEDF", "ddtf-gl-pdx")} on '
         'Sleep-EDF-78, near the sleep models; new channel-wise and covariance features did not help on motor imagery.')
para(T_PLAIN, 'The comparison still credits the dDTF-GL variants with a search on validation data that the networks did not get; '
     'LOSO and a search inside each fold are next.')
put(copy.deepcopy(T_TBL_P_AFTER))

# ---------------- IV. plan ----------------
section('IV. Plan for next week')
para(T_PLAN, 'Finish LOSO and report it next to K-fold: ATCNet\'s Sleep-EDF-78 folds on CARC ('
     + ('done 12/4' if (t.res.get(('SleepEDF', 'loso', 'bd-atcnet')) or {}).get('pooled') else 'about 12/4') + '), the other networks on '
     'Sleep-EDF-78 and ATCNet on SEED / SEED-V (about 12/6), the new dDTF-GL settings (about 12/5), L-SeqSleepNet on Sleep-EDF-78 after.')
if not PDX_DONE:
    para(T_PLAN, 'dDTF-GL per-dataset set, extended (running on CARC): new raw features (entropy / fractal / 1/f per channel, wPLI '
         'between channels) and generated ones (tangent-space and CSP features of the band covariances; Sleep-EDF-78: the neighbouring '
         'epochs of the 20-epoch sequence the networks see, HMM smoothing), chosen inside each fold, on the four datasets where the '
         'per-dataset set ranks third or lower.')
else:
    para(T_PLAN, 'dDTF-GL: give every variant the neighbouring epochs on Sleep-EDF-78 (the networks\' context); choose the extension '
         'with repeated inner cross-validation where its candidates are close (MentalArithmetic).')
para(T_PLAN, 'dDTF-GL: the nested per-dataset search (tuned inside each K-fold fold, so no configuration sees a test subject) on CARC; '
     'the per-dataset search on SEED-V and STEW 3-level (running).')
para(T_PLAN, 'Rewrite the review paper\'s results on subject K-fold.')

# ---------------- appendix: the feature pool (added 2026-12-07) ----------------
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
