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
from summary_tables import DATASETS, MLABEL, SHORT, Tables, fmt_p, head, na, p_value, ranked  # noqa: E402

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
    p.add_run().add_picture(path, width=Inches(width_in))


# ---------------- numbers used in the text ----------------
DDTF = ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd')
NEW = ('ddtf-gl-shared', 'ddtf-gl-pd')
N_NET = sum(1 for r in json.load(open(os.path.join(REPO, 'tools/folds/results/runs.json')))
            if not r['model'].startswith('ddtf') and not (r['dataset'].startswith('STEW') and r['protocol'] == 'kfold'))
firsts = {ds: ranked(ds, 'kfold', t.res)[0]['model'] for ds in DATASETS}
n_first_models = len(set(firsts.values()))
level = [ds for ds in DATASETS if (lambda rk: len(rk) > 1 and (p_value(ds, 'kfold', rk[0], rk[1], t.per_run) or 0) >= 0.05)(ranked(ds, 'kfold', t.res))]
FIX_FIRST = {ds: max(((m, v[ds]) for m, v in fixed.items() if ds in v), key=lambda kv: kv[1])[0] for ds in DATASETS}
changed = [ds for ds in DATASETS if not ds.startswith('STEW') and firsts[ds] != FIX_FIRST[ds]]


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
pending = [f'{MLABEL[m]} on {SHORT[ds]}' for ds in DATASETS for m in NEW if not na(m, ds) and score(ds, m) is None]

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
     'about 15 h per fold, up to 36 at a time); the other Sleep-EDF-78 networks run on mcl-server2 and ATCNet on SEED / SEED-V on mcl-server.')
para(T_TASK, 'Docs. ', 'SUMMARY.md, README.md, RESULTS.md and the method READMEs rank the new settings with every model; the tables and '
     'figures below are regenerated from the runs (tools/folds).')

# ---------------- II. feedback ----------------
section('II. Feedback and Interaction')
para(T_FBHDR, 'Prof. Kuo’s Feedback'); put(copy.deepcopy(T_EMPTY))
para(T_FBHDR, 'Labmates Feedback'); put(copy.deepcopy(T_EMPTY)); put(copy.deepcopy(T_EMPTY))

# ---------------- III. report ----------------
section('III. Report')
para(T_SUB, 'Every model under subject K-fold')
lead('The ranking.', 'Figure A shows every model\'s rank and score on every setting, with the two new dDTF-GL settings as the last two rows; '
     'Table 2 the first two per setting and the best dDTF-GL variant.')
figure(os.path.join(FIGS, 'fig_ranks.png'), 6.4)
caption('Figure A. Rank under subject K-fold (1 = best of n, darkest) and score of every model on every setting. bd: braindecode\'s '
        'implementation. L-SeqSleepNet runs on Sleep-EDF-78 only; the per-dataset sets exist only where the search ran'
        + ('; still running: ' + ', '.join(pending) if pending else '') + '.')
rows = []
for ds in DATASETS:
    rk = ranked(ds, 'kfold', t.res)
    a, b = rk[0]['model'], rk[1]['model']
    m = best_ddtf(ds)
    p = p_first(ds, m)
    rows.append([SHORT[ds], f'{MLABEL[a]} {kf(ds, a)}', f'{MLABEL[b]} {kf(ds, b)} ({pbest(ds, b)})',
                 f'{MLABEL[m].replace("dDTF-GL ", "")} {kf(ds, m)} ({rank(ds, m)}{"" if p is None else ", " + fmt_p(p)})'])
caption('Table 2. Subject K-fold: the first two models of each setting (Wilcoxon p of the second against the first over the (seed, fold) '
        'runs) and the best of the four dDTF-GL variants (rank / n, p against the first). Balanced accuracy; Sleep-EDF-78 κ; STEW accuracy.')
table(['Setting', 'First', 'Second (vs. first)', 'Best dDTF-GL variant (rank, vs. first)'], rows, [1400, 2000, 2600, 3000])
lead('The first place moves from dataset to dataset.', f'{WORD[n_first_models]} different models are first somewhere; on {len(level)} of 9 '
     'settings the first is within noise of the second (Table 2).')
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
     'DeepSleepNet, LaBraM-Base, ATCNet and CBraMod are level at the top; the best dDTF-GL variant, which classifies each 30-s epoch '
     f'alone, is {ORD[t.rank[("SleepEDF", "kfold", best_ddtf("SleepEDF"))][0]]} ({kf("SleepEDF", best_ddtf("SleepEDF"))}).')
lead('Foundation models.', f'LaBraM-Base is first on MentalArithmetic and STEW 3-level and in the top three on {lab_top3} of 9 settings; '
     'CBraMod is first on PhysioNet-MI and last on MentalArithmetic.')

para(T_SUB, 'The four dDTF-GL variants')
rows = []
for ds in DATASETS:
    rows.append([SHORT[ds]] + [(na(m, ds) or (f'{kf(ds, m)} ({rank(ds, m)})' if score(ds, m) is not None else 'running')) for m in DDTF])
caption('Table 3. Subject K-fold score (rank / n among all models) of dDTF-GL (the paper\'s chain), dDTF-GL+ (its four blocks and chain '
        'tuned per dataset), the shared set and the per-dataset sets of the feature search.')
table(['Setting', 'dDTF-GL', 'dDTF-GL+', 'Shared set', 'Per-dataset set'], rows, [1500, 1850, 1850, 1850, 1950])
gains = {ds: max(score(ds, m) for m in NEW if score(ds, m) is not None) - score(ds, 'ddtf-gl-plus')
         for ds in DATASETS if any(score(ds, m) is not None for m in NEW)}
up = sorted((g, ds) for ds, g in gains.items() if g > 0.01)[::-1]
lead('The new blocks help most where dDTF-GL+ was weakest.', 'Best new setting against dDTF-GL+: ' +
     ', '.join(f'{SHORT[ds]} +{g:.3f}' for g, ds in up) + '; elsewhere within ±0.01. Neither new setting uses the dDTF maps themselves: '
     'the shared set is wavelet energy, the slow waveform, asymmetry and 1-s variance; the per-dataset sets add coherence on STEW 2-class '
     'and use the maps\' graph summaries on Mumtaz2016.')
both = [ds for ds in DATASETS if score(ds, 'ddtf-gl-pd') is not None and score(ds, 'ddtf-gl-shared') is not None]
diff = {ds: score(ds, 'ddtf-gl-shared') - score(ds, 'ddtf-gl-pd') for ds in both}
lead('One set for every dataset is nearly enough.', f'The shared set is within 0.01 of the per-dataset sets on '
     f'{sum(1 for v in diff.values() if abs(v) <= 0.01)} of {len(both)} settings; elsewhere: ' +
     ', '.join(f'{SHORT[ds]} {v:+.3f}'.replace('-', '−') for ds, v in diff.items() if abs(v) > 0.01) + ' (shared minus per-dataset).')
lead('A caveat for the comparison.', 'The new settings\' blocks and chains, like dDTF-GL+\'s, were chosen on the fixed splits\' '
     'validation subjects, some of whom are test subjects in these folds, and from 14 candidate blocks; the networks ran with fixed '
     'recipes. A search inside each fold would remove that advantage.')

para(T_SUB, 'What changed from the fixed splits')
figure(os.path.join(FIGS, 'fig_slopes.png'), 6.4)
caption('Figure B. Score on the fixed split (left) and under subject K-fold (right) for every model, per dataset; the four dDTF-GL '
        'variants in colour, every other model grey. STEW is not shown: its fixed split was already its 7 folds.')
mumtaz_drop = [fixed[m]['Mumtaz2016'] - score('Mumtaz2016', m) for m in fixed if 'Mumtaz2016' in fixed[m] and score('Mumtaz2016', m) is not None]
lead(f'The first place changes on {len(changed)} of the seven fixed-split datasets', '(' + ', '.join(SHORT[d] for d in changed) + '). '
     f'Mumtaz2016\'s 11 fixed test subjects were easy: every model is {min(mumtaz_drop):.2f}–{max(mumtaz_drop):.2f} lower across folds, '
     'and DGCNN\'s clear lead there (0.962) does not survive.')

para(T_SUB, 'Conclusion')
para(T_PLAIN, 'Cross-validated over all subjects, no model wins everywhere. With the feature search\'s blocks, the no-network dDTF-GL '
     f'chain is first or level with the first on {len(dd_level)} of 9 settings and leaves the bottom of the motor-imagery tables, while '
     'the sequence models keep sleep staging and the networks keep the first places on motor imagery.')
para(T_PLAIN, 'The comparison still credits the dDTF-GL variants with a search on validation data that the networks did not get; '
     'LOSO and a search inside each fold are next.')
put(copy.deepcopy(T_TBL_P_AFTER))

# ---------------- IV. plan ----------------
section('IV. Plan for next week')
para(T_PLAN, 'Finish LOSO and report it next to K-fold: ATCNet\'s Sleep-EDF-78 folds on CARC (about 12/4), the other networks on '
     'Sleep-EDF-78 and ATCNet on SEED / SEED-V (about 12/6), the new dDTF-GL settings (about 12/5), L-SeqSleepNet on Sleep-EDF-78 after.')
para(T_PLAN, 'Add the shared set\'s SEED-V and STEW 3-level results as they land (running).')
para(T_PLAN, 'dDTF-GL: tune inside each K-fold fold, so no configuration sees a test subject.')
para(T_PLAN, 'Rewrite the review paper\'s results on subject K-fold.')

d.save(OUT)
print('wrote', OUT)
