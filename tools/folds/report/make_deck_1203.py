"""The 2026-12-03 deck (subject K-fold complete; the dDTF-GL feature-search settings ranked with every model). Base: the 12/3 deck
itself (docs/reports/subject-cv/2026-12-03_subject-cv_weekly-slides.pptx, 11 slides; first made from the 2026-11-29 deck with its
status slide duplicated twice for the setting and variant slides, pptx skill add_slide.py): its shapes are found by name and every text,
table and picture is rewritten. Numbers from tools/folds/results through summary_tables.Tables, as make_report_1203.py.
usage: python make_deck_1203.py <repo> <figures dir> <base.pptx> <out.pptx>"""
import copy
import json
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

REPO, FIGS, BASE, OUT = sys.argv[1:5]
sys.path.insert(0, os.path.join(REPO, 'tools/folds'))
from summary_tables import (CAND, DATASETS, EXPLAIN, HERE as FOLDS, MLABEL, MODELS, PDX, SHORT, SHORTDEF, Tables,  # noqa: E402
                            FEATURES, best_setting, cheapest_same_rank, feature_use, flops_grid, fmt_mflops, fmt_p, head,
                            load_flops, na, p_value, ranked)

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
assert len(S) == 18, ('the base deck has 18 slides since 2026-12-07 (slide 9: the per-dataset set, extended; 10-11: FLOPs; 12-13: the '
                      'best dDTF-GL setting per dataset; 14: rank against FLOPs; 17: appendix, the feature pool), made by duplicating '
                      'slides with the pptx skill\'s add_slide.py')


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




# ---------------- numbers (as make_report_1203.py) ----------------
DDTF = ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi')
NEW = ('ddtf-gl-shared', 'ddtf-gl-pd')
MI = ('BCIC-IV-2a', 'PhysioNet-MI')
WORD = {2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight', 9: 'Nine'}
fixed = json.load(open(os.path.join(REPO, 'tools/folds/fixed_split.json')))['scores']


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
    return max((score(ds, m), m) for m in DDTF if score(ds, m) is not None)[1]


def p_first(ds, m):
    rk = ranked(ds, 'kfold', t.res)
    r = t.res[(ds, 'kfold', m)]
    return None if r is rk[0] else p_value(ds, 'kfold', rk[0], r, t.per_run)


def rng(a, b, fmt='{:.2f}', sign=''):
    x, y = (sign + fmt).format(a), (sign + fmt).format(b)
    return x if x == y else f'{x}–{y}'


firsts = {ds: ranked(ds, 'kfold', t.res)[0]['model'] for ds in DATASETS}
level = [ds for ds in DATASETS if (lambda rk: (p_value(ds, 'kfold', rk[0], rk[1], t.per_run) or 0) >= 0.05)(ranked(ds, 'kfold', t.res))]
dd_level = [ds for ds in DATASETS if p_first(ds, best_ddtf(ds)) is None or p_first(ds, best_ddtf(ds)) >= 0.05]
gain_mi = [score(ds, m) - score(ds, 'ddtf-gl-plus') for ds in MI for m in NEW]
FIX_FIRST = {ds: max(((m, v[ds]) for m, v in fixed.items() if ds in v), key=lambda kv: kv[1])[0] for ds in DATASETS}
# compared among the models with both a fixed-split and a K-fold score (a variant first under K-fold that never ran on the fixed
# split, as the per-dataset set on SEED-V, is not a change of first place)
KF_FIRST = {ds: next((r['model'] for r in ranked(ds, 'kfold', t.res) if ds in fixed.get(r['model'], {})), None) for ds in DATASETS}
changed = [ds for ds in DATASETS if not ds.startswith('STEW') and KF_FIRST[ds] != FIX_FIRST[ds]]
pending = [f'{SHORT[ds]}' for ds in DATASETS if not na('ddtf-gl-shared', ds) and score(ds, 'ddtf-gl-shared') is None]
stew2 = ranked('STEW-rest', 'kfold', t.res)

# 1 title
set_text(S[0].shapes[0], 'Weekly Meeting: Subject K-Fold Complete — the dDTF-GL Feature-Search Settings Ranked with Every Model')
S[0].notes_slide.notes_text_frame.paragraphs[0].runs[0].text = (
    'Subject K-fold complete for every model; the dDTF-GL feature search\'s shared and per-dataset settings run on the same folds and '
    'join the ranking; LOSO under way, ATCNet\'s Sleep-EDF-78 LOSO on USC CARC.')
for r in S[0].notes_slide.notes_text_frame.paragraphs[0].runs[1:]:
    r.text = ''

# 2 status
s = S[1]
set_text(shape(s, 'Title'), 'Status: K-fold complete, LOSO running')
set_text(shape(s, 'Subtitle'), 'Every model on the same pinned subject folds of all 8 datasets; the new dDTF-GL settings on the same folds and seeds')
table(s, ['Runs', 'Where', 'Status'],
      [['K-fold, every model', 'mcl-server, mcl-server2', 'complete (12/3)'],
       ['K-fold, dDTF-GL shared / per-dataset / motor-imagery sets', 'mcl-server (CPU)',
        'complete' + (f'; still running: {", ".join(pending)}' if pending else '')
        + ('' if all(score(ds, 'ddtf-gl-pd') is not None for ds in ('SEED-V', 'STEW-rating3')) else '; per-dataset search on SEED-V, STEW 3-level running')],
       ['K-fold, per-dataset set extended; nested search', 'USC CARC (CPU nodes)', 'running'],
       ['LOSO, ATCNet on Sleep-EDF-78 (78 folds)', 'USC CARC (Slurm array)',
        'complete (12/4)' if (t.res.get(('SleepEDF', 'loso', 'bd-atcnet')) or {}).get('pooled') else 'about 12/4'],
       ['LOSO, other networks on Sleep-EDF-78', 'mcl-server2',
        'complete (12/5)' if all((t.res.get(('SleepEDF', 'loso', m)) or {}).get('pooled') for m in ('eegnet', 'conformer', 'bd-deepsleepnet', 'dgcnn'))
        else 'about 12/6'],
       ['LOSO, ATCNet on SEED / SEED-V', 'mcl-server', 'about 12/6'],
       ['LOSO, dDTF-GL shared / per-dataset sets (716 runs)', 'mcl-server (CPU)', 'running'],
       ['LOSO, L-SeqSleepNet on Sleep-EDF-78', 'mcl-server', 'after the above'],
       ['LOSO, every other model and dataset', '–', 'complete']],
      [2.9, 1.9, 2.1])
set_text(shape(s, 'Header'), 'What changed')
set_lead(shape(s, 'Findings'), [
    ('K-fold is complete.', 'ATCNet and L-SeqSleepNet finished Sleep-EDF-78, ATCNet its seeds 1–2 on SEED / SEED-V.'),
    ('Two dDTF-GL settings join.', 'The feature search\'s shared set (one block set for every dataset) and per-dataset sets (blocks and '
     'chain chosen per dataset on validation subjects), on the same folds and seeds as every model.'),
    ('LOSO moves to CARC.', 'ATCNet\'s 78 Sleep-EDF-78 folds, about three weeks on mcl-server, as one Slurm array on V100 / P100 nodes.')])
takeaway(s, 'every model is now cross-validated over all subjects; LOSO follows within days.')

# 3 K-fold setting
s = S[2]
set_text(shape(s, 'Title'), 'The setting of every result: subject K-fold')
set_text(shape(s, 'Subtitle'), 'Pinned subject folds (tools/folds), the same for every model; each subject is a test subject once')
rows = []
for ds in DATASETS:
    fj = json.load(open(os.path.join(FOLDS, ('STEW' if ds.startswith('STEW') else ds) + '.json')))
    f = fj['kfold'][{'STEW-rest': 'rest-task', 'STEW-rating3': 'rating3'}[ds]] if ds.startswith('STEW') else fj['kfold']
    rows.append([SHORT[ds], str(len({x for g in f for x in g['test']})), str(len(f)),
                 f'{len(f[0]["train"])} / {len(f[0]["val"])} / {len(f[0]["test"])}', {'Mumtaz2016': 'class', 'SleepEDF': 'age'}.get(ds, '–'),
                 '0' if ds == 'SleepEDF' else '0–4' if ds.startswith('STEW') else '0–2',
                 {'balanced_acc': 'bal. acc.', 'kappa': 'κ', 'accuracy': 'accuracy'}[head(ds)]])
table(s, ['Setting', 'Subj.', 'K', 'Fold 0: train / val / test', 'Strata', 'Seeds', 'Score'], rows, [1.3, 0.55, 0.4, 1.75, 0.65, 0.6, 0.75],
      size=7.5)
set_text(shape(s, 'Header'), 'How each model is run')
set_lead(shape(s, 'Findings'), [
    ('Folds:', 'each subject tested once; 20% of the non-test subjects validate, the rest train. Networks keep the best validation '
     'epoch; dDTF-GL variants have no epochs.'),
    ('Windows:', 'every model, dDTF-GL included, reads the same samples (STEW 4 s, SEED 1 s, Sleep 30-s epochs, CBraMod\'s trials '
     'elsewhere); on Sleep-EDF-78 the networks also see neighbouring epochs, dDTF-GL does not.'),
    ('Metric (per dataset, same for every model):', 'balanced accuracy (CBraMod\'s benchmark, SEED); κ on Sleep-EDF-78, whose stages are '
     'very unequal; accuracy on STEW (its pipeline, the dDTF-GL paper).'),
    ('Seeds:', '"0–2" = three runs per fold; "0" = one (Sleep-EDF-78: 10 long folds, seed spread ≤ 0.005 κ); STEW 0–4 (its earlier '
     'runs on the same folds).'),
    ('Strata:', 'folds balanced by class (Mumtaz2016: patients / controls) or by age (Sleep-EDF-78); "–" = random.'),
    ('Score:', 'test predictions of a seed\'s folds pooled into one score, mean over seeds; Wilcoxon over the (seed, fold) runs '
     '(exact, or normal approximation when there are ties).')])
takeaway(s, 'every K-fold number in this deck comes from these folds, seeds and scoring.')

# 4 dDTF-GL variants
s = S[3]
set_text(shape(s, 'Title'), 'The dDTF-GL variants and how they differ')
set_text(shape(s, 'Subtitle'), 'The same kind of chain (standardise, feature selection, projections, XGBoost); different features and tuning')
rows = [[MLABEL.get(v, v)] + list(SHORTDEF[v][:4]) for v in ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx', 'ddtf-gl-nested', 'ddtf-gl-nested-g0',
                                                       'ddtf-gl-nested-all')]
table(s, ['Variant', 'Feature blocks', 'How chosen', 'Chain', 'Chosen on'], rows, [1.35, 1.6, 1.55, 1.15, 1.25], size=7)
set_text(shape(s, 'Header'), 'Differences')
set_lead(shape(s, 'Findings'), [
    ('How they differ:', 'dDTF-GL is fixed; dDTF-GL+ tunes 4 blocks per dataset; the per-dataset set tunes 14; the shared and '
     'motor-imagery sets use one set for every dataset; nested tunes inside each fold.'),
    ('Block = feature type:', 'computed for every channel / band, so many numbers per window (band power: 210 on BCI-IV-2a; dDTF maps '
     '2,205). Searches pick whole types; the chain\'s DFT step can then pick single numbers.'),
    ('The 4:', 'dDTF maps, their graph summaries, band power per window, band power per 1-s segment.'),
    ('The 14:', 'those 4 + wav, wavt (wavelet energy), wava (slow waveform < 4 Hz), ratio, rtime (band-power ratios), asym, stat, statt '
     '(statistics), coh, icoh (coherence).'),
    ('"1–3 of 14":', 'the blocks the per-dataset search kept per dataset (e.g. STEW 2-class wav + coh).'),
    ('Nested:', 'chosen inside each K-fold fold by 3-fold CV on that fold\'s non-test subjects; no test subject used to choose.')])
takeaway(s, 'the variants differ in features and in how much is tuned per dataset, and on which subjects.')

# 5 Figure A
s = S[4]
set_text(shape(s, 'Title'), 'Every model under subject K-fold')
set_text(shape(s, 'Subtitle'), 'Subject K-fold (slide 3); rank (1 = best of n, darkest) and score; dDTF-GL variants: slide 4')
picture(s, os.path.join(FIGS, 'fig_ranks.png'))
set_text(shape(s, 'Header'), 'Findings')
set_lead(shape(s, 'Findings'), [
    (f'{WORD[len(set(firsts.values()))]} different firsts;', f'on {len(level)} of 9 settings the first is within noise of the second.'),
    ('The per-dataset set is first on ' + ', '.join(SHORT[ds] for ds in DATASETS if ranked(ds, 'kfold', t.res)[0]['model'] == 'ddtf-gl-pd') + ',',
     'clearly on STEW 2-class (' + f'{score("STEW-rest", "ddtf-gl-pd"):.3f} vs. {score("STEW-rest", stew2[1]["model"]):.3f}, '
     f'{fmt_p(p_value("STEW-rest", "kfold", stew2[0], stew2[1], t.per_run))}) and STEW 3-level ({score("STEW-rating3", "ddtf-gl-pd"):.3f} vs. '
     f'{score("STEW-rating3", ranked("STEW-rating3", "kfold", t.res)[1]["model"]):.3f}, '
     f'{fmt_p(p_value("STEW-rating3", "kfold", *ranked("STEW-rating3", "kfold", t.res)[:2], t.per_run))}).'),
    ('Motor imagery:', f'the new settings reach {rng(min(score(MI[0], m) for m in NEW), max(score(MI[0], m) for m in NEW))} and '
     f'{rng(min(score(MI[1], m) for m in NEW), max(score(MI[1], m) for m in NEW))}, from last to the middle; still below the best network.'),
    ('Sleep-EDF-78:', 'L-SeqSleepNet first, four more models level with it.')])
takeaway(s, 'no model wins everywhere; a dDTF-GL variant is first or level with the first on ' + f'{len(dd_level)} of 9.')

# 6 Table: first two per setting
s = S[5]
set_text(shape(s, 'Title'), 'The first two per setting, and the best dDTF-GL variant')
set_text(shape(s, 'Subtitle'), 'Subject K-fold (slide 3); Wilcoxon p against the first over the (seed, fold) runs; rank / n')
rows = []
for ds in DATASETS:
    rk = ranked(ds, 'kfold', t.res)
    a, b = rk[0]['model'], rk[1]['model']
    m = best_ddtf(ds)
    p = p_first(ds, m)
    lab = lambda x: MLABEL[x].replace('dDTF-GL ', '')
    rows.append([SHORT[ds], f'{lab(a)} {kf(ds, a)}', f'{lab(b)} {kf(ds, b)} ({pbest(ds, b)})',
                 f'{lab(m)} {kf(ds, m)} ({rank(ds, m)}{"" if p is None else ", " + fmt_p(p)})'])
table(s, ['Setting', 'First', 'Second (vs. first)', 'Best dDTF-GL variant'], rows, [1.15, 1.75, 2.05, 2.25], size=7.5)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    (f'A dDTF-GL variant is first or level on {len(dd_level)} of 9:', ', '.join(SHORT[d] for d in dd_level) + '.'),
    ('Not on motor imagery or sleep:', 'the networks keep BCI-IV-2a and PhysioNet-MI, the sequence models Sleep-EDF-78.'),
    ('SEED-V', 'is near chance for every model (0.26–0.29, chance 0.20).')])
takeaway(s, 'with searched features the no-network chain ranks with the best models on state tasks.')

# 7 Figure B
s = S[6]
set_text(shape(s, 'Title'), 'What changed from the fixed splits')
set_text(shape(s, 'Subtitle'), 'Fixed split → subject K-fold, every model per dataset; the four dDTF-GL variants in colour')
picture(s, os.path.join(FIGS, 'fig_slopes.png'))
set_text(shape(s, 'Header'), 'Findings')
mz = [fixed[m]['Mumtaz2016'] - score('Mumtaz2016', m) for m in fixed if 'Mumtaz2016' in fixed[m] and score('Mumtaz2016', m) is not None]
set_lead(shape(s, 'Findings'), [
    (f'The first place changes on {len(changed)} of 7 datasets,', 'mostly among models already within noise of each other.'),
    ('Mumtaz2016\'s 11 fixed test subjects were easy:', f'every model is {min(mz):.2f}–{max(mz):.2f} lower across folds.'),
    ('The new settings hold up:', 'their fixed-split gains on motor imagery and STEW survive cross-validation.')])
takeaway(s, 'a fixed split of a few subjects can decide a ranking; cross-validation over subjects does not.')

# 8 dDTF variants alone
s = S[7]
set_text(shape(s, 'Title'), 'Each dDTF-GL variant alone with the other models')
set_text(shape(s, 'Subtitle'), 'Subject K-fold (slide 3): each variant (slide 4) ranked with the eight other methods only; score (rank / n)')
rows = [[SHORT[ds]] + [alone_cell(ds, v) for v in DDTF] for ds in DATASETS]
table(s, ['Setting', 'dDTF-GL', 'dDTF-GL+', 'Shared set', 'Per-dataset set', 'MI set'], rows, [1.05, 1.0, 1.0, 1.0, 1.1, 0.95], size=7)
gains = {ds: max(score(ds, m) for m in NEW if score(ds, m) is not None) - score(ds, 'ddtf-gl-plus')
         for ds in DATASETS if any(score(ds, m) is not None for m in NEW)}
up = sorted((g, ds) for ds, g in gains.items() if g > 0.01)[::-1]
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('First or level with the first, alone:', '; '.join(f'{MLABEL[v].replace("dDTF-GL ", "")} {len(alone_level(v))} of '
     f'{sum(1 for ds in DATASETS if alone(ds, v))}' for v in DDTF if any(alone(ds, v) for ds in DATASETS)) + '.'),
    ('Gains over dDTF-GL+:', ', '.join(f'{SHORT[ds]} +{g:.2f}' for g, ds in up) + '; elsewhere within ±0.01.'),
    ('Not the dDTF maps:', 'the shared set is wavelet energy, the slow waveform, asymmetry and 1-s variance; the per-dataset sets add '
     'coherence on both STEW tasks and the maps\' graph summaries on Mumtaz2016 and SEED-V.'),
    ('Caveat:', 'blocks and chains chosen on the fixed splits\' validation subjects, from 14 candidates; the networks ran fixed recipes.')])
takeaway(s, 'the features decide: the dDTF maps lead on Mumtaz2016, coherence helps on STEW, band power and waveform elsewhere.')

# 9 the per-dataset set, extended (added 2026-12-04, fs_improve.py)
s = S[8]
_af = os.path.join(FOLDS, 'results', 'pdx_ablation.json')
ABL = json.load(open(_af)) if os.path.exists(_af) else {}
PDX_DONE = all(score(ds, 'ddtf-gl-pdx') is not None for ds in PDX)
set_text(shape(s, 'Title'), 'The per-dataset set, extended')
set_text(shape(s, 'Subtitle'), 'Where it ranked third or lower: 7 fixed candidates, one chosen in each fold by inner CV on non-test subjects')
if PDX_DONE:
    def _chosen(ds):
        cnt = {}
        for c in ABL[ds]['chosen'].values():
            cnt[c] = cnt.get(c, 0) + 1
        return ', '.join(f'{CAND.get(c, c).replace("per-dataset set alone", "set alone")} ×{n}' for c, n in sorted(cnt.items(), key=lambda kv: -kv[1]))
    rows = [[SHORT[ds], f'{score(ds, "ddtf-gl-pd"):.3f}', f'{score(ds, "ddtf-gl-pdx"):.3f}',
             (f'{score(ds, "ddtf-gl-pdx") - score(ds, "ddtf-gl-pd"):+.3f} ('.replace('-', '−')
              + fmt_p(p_value(ds, 'kfold', t.res[(ds, 'kfold', 'ddtf-gl-pd')], t.res[(ds, 'kfold', 'ddtf-gl-pdx')], t.per_run)) + ')'),
             _chosen(ds)] for ds in PDX]
    table(s, ['Setting', 'Per-dataset set', 'Extended', 'Change (p)', 'Chosen in the folds'], rows, [1.2, 1.0, 0.9, 1.1, 2.0], size=7.5)
    _sl = t.res[('SleepEDF', 'kfold', 'ddtf-gl-pdx')]
    _top = ranked('SleepEDF', 'kfold', t.res)
    _above = _top[:_top.index(_sl)]
    _lev = [MLABEL[r['model']] for r in _above if p_value('SleepEDF', 'kfold', r, _sl, t.per_run) >= 0.05]
    _blw = [r for r in _above if MLABEL[r['model']] not in _lev]
    set_text(shape(s, 'Header'), 'What it shows')
    set_lead(shape(s, 'Findings'), [
        ('Candidates:', 'the set alone, or with new raw features (entropy / fractal / 1/f; wPLI) or generated ones fitted on the fold\'s '
         'training subjects (tangent space, CSP; sleep: ±1 / ±2 neighbouring epochs in the 20-epoch sequence, HMM).'),
        ('Sleep-EDF-78:', f'every fold chose the ±2-epoch context: κ {score("SleepEDF", "ddtf-gl-pd"):.3f} → {score("SleepEDF", "ddtf-gl-pdx"):.3f}, '
         f'level with {", ".join(_lev[:-1]) + " and " + _lev[-1] if len(_lev) > 1 else _lev[0]}; below only ' + ', '.join(f'{MLABEL[r["model"]]} ({fmt_p(p_value("SleepEDF", "kfold", r, _sl, t.per_run))})' for r in _blw) + '.'),
        ('Motor imagery:', 'no gain; tangent space and CSP score below the set alone across subjects.'),
        ('XGBoost tuning (18 settings, chosen on validation):', (lambda x: (', '.join(
            f"{SHORT[o['dataset']]} {MLABEL[o['base']].replace('dDTF-GL ', '').replace('per-dataset set, extended', 'extended')} "
            f"{o['tuned_score'] - o['base_score']:+.3f}".replace('-0.', '−0.') for o in x) + '; ranks unchanged.') if x else 'running.')(
            json.load(open(os.path.join(FOLDS, 'results', 'xgb_tuning.json'))) if os.path.exists(os.path.join(FOLDS, 'results',
                                                                                                              'xgb_tuning.json')) else [])),
        ('MentalArithmetic:', f'folds split between CSP ({ABL["MentalArithmetic"]["ablation"]["csp"]["pooled"]["balanced_acc"]:.3f} over all '
         f'folds) and tangent space ({ABL["MentalArithmetic"]["ablation"]["ts"]["pooled"]["balanced_acc"]:.3f}): selection noise with '
         '~10 subjects per inner group (ablation scores, not a selection).')])
    takeaway(s, 'on sleep the gap to the networks was context, not features; new features did not help motor imagery.')
else:
    set_text(shape(s, 'Header'), 'Status')
    set_lead(shape(s, 'Findings'), [('Running on CARC:', 'results enter this slide when every fold is in.')])
    takeaway(s, 'the extension is chosen inside each fold, so no test subject steers it.')
s.notes_slide.notes_text_frame.text = ('The per-dataset set, extended (model ddtf-gl-pdx, methods/ddtf-gl/experiments/feature-search/code/'
                                       'fs_improve.py). Scores: subject K-fold, pooled over folds, mean over seeds; p: Wilcoxon over the '
                                       '(seed, fold) runs against the per-dataset set. Full ablation: SUMMARY.md.')

# 10 FLOPs per sample (added 2026-12-06)
s = S[9]
set_text(shape(s, 'Title'), 'Compute: inference FLOPs per sample')
set_text(shape(s, 'Subtitle'), 'MFLOPs per trial or window (Sleep-EDF-78: per 30-s epoch); dDTF-GL variants counted on the features they use')
hdr, frows = flops_grid(MODELS)
hdr = [h.replace('STEW (2-class / 3-level)', 'STEW 2 / 3').replace('MentalArithmetic', 'Arithmetic').replace('Mumtaz2016', 'Mumtaz').replace('Sleep-EDF-78', 'Sleep-EDF') for h in hdr]
frows = [[r[0].replace('dDTF-GL per-dataset set, extended', 'dDTF-GL per-dataset, ext.')] + r[1:] for r in frows]
table(s, hdr, frows, [1.65] + [0.62] * 7 + [0.72], size=6.5, y=1.15)
_mf = load_flops()
_var = [_mf(ds, v) for ds in DATASETS for v in ('ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx') if _mf(ds, v) is not None]
_rest = [x for x in _var if x <= 100]
_eeg = [_mf(ds, 'eegnet') for ds in DATASETS if _mf(ds, 'eegnet') is not None]
_lab = [_mf(ds, 'labram') for ds in DATASETS if _mf(ds, 'labram') is not None]
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Counted on what is used:', 'only the feature types a configuration uses, shared work once; the classifier on the selected features.'),
    ('The dDTF maps are the only large cost:', f'without them the variants need {fmt_mflops(min(_rest))}–{fmt_mflops(max(_rest))} MFLOPs '
     f'(EEGNet {fmt_mflops(min(_eeg))}–{fmt_mflops(max(_eeg))}, LaBraM-Base {fmt_mflops(min(_lab))}–{fmt_mflops(max(_lab))}).'),
    ('Next largest:', 'the RBF SVM projection of the BCI-IV-2a and STEW per-dataset sets (an upper bound).')])
takeaway(s, 'without the dDTF maps the no-network chain is cheaper than every network but DGCNN.')
s.notes_slide.notes_text_frame.text = ('FLOPs: tools/count_flops.py (networks, dDTF-GL, dDTF-GL+) and tools/flops_gl.py (the feature search\'s '
                                       'variants, from their K-fold runs). A used feature type is counted whole.')

# 11 fewer FLOPs at the same rank (added 2026-12-06)
s = S[10]
set_text(shape(s, 'Title'), 'Fewer FLOPs at the same rank')
set_text(shape(s, 'Subtitle'), 'Best dDTF-GL variant (rank alone with the other methods) and the cheapest variant with that same rank')
rows, kept, level = [], 0, []
for ds in DATASETS:
    bc = cheapest_same_rank(t, ds)
    if bc is None:
        continue
    (rk, n, bv, bs, bf, br), (_, _, cv, cs, cf, cr) = bc
    short = lambda m: MLABEL[m].replace('dDTF-GL per-dataset set, extended', 'per-dataset, ext.').replace('dDTF-GL ', '')
    if cv == bv:
        rows.append([SHORT[ds], f'{short(bv)} ({rk})', fmt_mflops(bf), 'already the cheapest', '', '', ''])
        continue
    pv = p_value(ds, 'kfold', br, cr, t.per_run)
    kept += 1
    if pv is not None and pv >= 0.05:
        level.append(SHORT[ds])
    rows.append([SHORT[ds], f'{short(bv)} ({rk})', fmt_mflops(bf), f'{short(cv)} ({rk})', f'{cs - bs:+.3f} ({fmt_p(pv)})'.replace('-', '−'),
                 fmt_mflops(cf), f'÷{bf / cf:,.0f}'])
table(s, ['Setting', 'Best variant (rank)', 'MFLOPs', 'Same rank, fewest FLOPs', 'Score Δ (p)', 'MFLOPs', 'FLOPs'], rows,
      [1.0, 1.55, 0.55, 1.5, 1.05, 0.55, 0.45], size=6.5, y=1.15)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    (f'Rank kept with fewer FLOPs on {kept} of 9:', 'score level with the best on ' + (', '.join(level) if level else 'none')
     + '; elsewhere the rank holds with a lower score.'),
    ('Largest saving:', 'dropping the dDTF maps (Mumtaz2016, SEED-V).'),
    ('A description, not a selection:', 'read off the test results; the cost-aware choice inside each fold (cheapest within the '
     'search\'s 0.005 tolerance) runs with the nested search.')])
takeaway(s, 'the rank rarely needs the expensive configuration.')
s.notes_slide.notes_text_frame.text = ('Same rank = the same rank alone with the other methods under subject K-fold. Score Δ: cheaper minus '
                                       'best variant; p: Wilcoxon over the (seed, fold) runs.')

# 12 the best dDTF-GL setting per dataset (added 2026-12-07)
s = S[11]
set_text(shape(s, 'Title'), 'Best dDTF-GL setting per dataset')
set_text(shape(s, 'Subtitle'), 'Best rank alone with the other methods (equal rank: fewer FLOPs); its features and settings; K-fold setting: slide 3')
BEST = {ds: best_setting(t, ds) for ds in DATASETS}
rows = []
for ds in DATASETS:
    if BEST[ds] is None:
        continue
    r = next(x for x in BEST[ds][1] if x[7])
    rows.append([SHORT[ds], MLABEL[r[2]].replace('dDTF-GL per-dataset set, extended', 'per-dataset, ext.').replace('dDTF-GL ', ''), r[3],
                 r[4].split('; ')[0], f'{r[5]:.3f}', f'{r[0]} / {r[1]}', fmt_mflops(r[6])])
table(s, ['Setting', 'dDTF-GL setting', 'Features', 'Chain', 'Score', 'Rank', 'MFLOPs'], rows, [0.85, 0.95, 2.05, 1.6, 0.42, 0.42, 0.5],
      size=5.8, y=1.1)
set_text(shape(s, 'Header'), 'What it shows')
_first = [SHORT[ds] for ds in DATASETS if BEST[ds] and next(x for x in BEST[ds][1] if x[7])[0] == 1]
set_lead(shape(s, 'Findings'), [
    (f'First on {len(_first)} of 9:', ', '.join(_first) + '.'),
    ('Cheap:', 'every best setting here needs ' + (lambda v: f'{fmt_mflops(min(v))}–{fmt_mflops(max(v))}')(
        [next(x for x in BEST[d][1] if x[7])[6] for d in DATASETS if BEST[d]]) + ' MFLOPs per sample'
     + ('; none uses the dDTF maps.' if not any('dDTF' in next(x for x in BEST[d][1] if x[7])[3] for d in DATASETS if BEST[d]) else '.')),
    ('Picked from the test results:', 'what the family can reach; the nested search gives one procedure\'s number.')])
takeaway(s, 'a few band-power, wavelet and coherence features carry the state tasks at a fraction of a network\'s compute.')
s.notes_slide.notes_text_frame.text = ('Features: the feature types of the setting\'s configuration (fold 0, seed 0); chain: projections and '
                                       'XGBoost; the full table, with every method\'s input: SUMMARY.md and report Table 9.')

# 13 every method by dataset: rank and FLOPs (added 2026-12-07)


def mf_range(ms):
    _m = load_flops()
    v = [_m(d, m) for d in DATASETS for m in ms if _m(d, m) is not None]
    return f'{fmt_mflops(min(v))}–{fmt_mflops(max(v))}'


s = S[12]
set_text(shape(s, 'Title'), 'Every method by dataset: rank and FLOPs')
set_text(shape(s, 'Subtitle'), 'Rank alone with the best dDTF-GL setting (slide 12) · MFLOPs per sample; subject K-fold (slide 3)')
hdr = ['Model'] + [SHORT[ds].replace('MentalArithmetic', 'Arithmetic').replace('Mumtaz2016', 'Mumtaz').replace('Sleep-EDF-78', 'Sleep-EDF')
                   for ds in DATASETS]
others = [m for m in MODELS if not m.startswith('ddtf')]
grid = [['Best dDTF-GL setting']]
for ds in DATASETS:
    r = next(x for x in BEST[ds][1] if x[7]) if BEST[ds] else None
    grid[0].append(f'{r[0]} · {fmt_mflops(r[6])}' if r else '–')
for m in others:
    row = [MLABEL[m]]
    for ds in DATASETS:
        r = next((x for x in BEST[ds][1] if x[2] == m), None) if BEST[ds] else None
        row.append(f'{r[0]} · {fmt_mflops(r[6])}' if r else 'n.a.')
    grid.append(row)
table(s, hdr, grid, [1.3] + [0.6] * 9, size=6, y=1.1)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('Each cell:', 'rank among the 8 methods (9 on Sleep-EDF) · MFLOPs per sample.'),
    ('Cost per sample:', f'foundation models {mf_range(("labram", "cbramod"))}, the other networks '
     f'{mf_range(("eegnet", "conformer", "bd-atcnet", "bd-deepsleepnet", "lseqsleepnet", "dgcnn"))} MFLOPs.'),
    ('Same ranking as slide 12:', 'the best dDTF-GL setting and the other methods, no other dDTF-GL variant.')])
takeaway(s, f'rank and cost side by side: the best dDTF-GL setting is first on {len(_first)} of 9 settings.')
s.notes_slide.notes_text_frame.text = 'Ranks from the subject K-fold scores; FLOPs: tools/count_flops.py and tools/flops_gl.py.'

# 14 Figure C: rank against FLOPs (added 2026-12-07)
s = S[13]
set_text(shape(s, 'Title'), 'Rank against compute, per dataset')
set_text(shape(s, 'Subtitle'), 'Rank alone with the other methods (1 = best, top) against inference MFLOPs per sample (log); the best dDTF-GL '
         'setting (slide 12) in orange')
fr = shape(s, 'Frame')
fr.left, fr.top, fr.width, fr.height = Inches(0.35), Inches(0.98), Inches(12.6), Inches(5.3)
for nm in ('Header', 'Findings'):              # absent when the base deck is this script's own earlier output
    for sh in [x for x in s.shapes if x.name.startswith(nm)]:
        sh._element.getparent().remove(sh._element)
picture(s, os.path.join(FIGS, 'fig_rank_flops_wide.png'))
_cheaper = set()
for ds in DATASETS:
    if BEST[ds]:
        _b = next(x for x in BEST[ds][1] if x[7])
        _cheaper |= {MLABEL[x[2]] for x in BEST[ds][1] if not x[7] and x[6] is not None and x[6] < _b[6]}
takeaway(s, f'up and to the left is better: the best dDTF-GL setting is first on {len(_first)} of 9 datasets, and '
         + (f'only {" and ".join(sorted(_cheaper))} is ever cheaper.' if 0 < len(_cheaper) <= 2 else 'among the cheapest methods everywhere.'))
s.notes_slide.notes_text_frame.text = ('Figure C (tools/folds/report/make_figs.py): the numbers of slides 12-13 and report Table 9. Marker '
                                       'shape: kind of model; every other method in grey with its name.')

# 15 LOSO so far
s = S[14]
set_text(shape(s, 'Title'), 'LOSO so far, next to K-fold')
set_text(shape(s, 'Subtitle'), 'Score (rank / n among the models done); LOSO for the new settings and several networks still running')
rows = []
for ds in DATASETS:
    rows.append([SHORT[ds]] + [t.score(ds, p, m).replace(' ᵃ', '') if not na(m, ds) else na(m, ds)
                               for m in ('ddtf-gl', 'ddtf-gl-plus') for p in ('kfold', 'loso')])
table(s, ['Setting', 'dDTF-GL K-fold', 'dDTF-GL LOSO', 'dDTF-GL+ K-fold', 'dDTF-GL+ LOSO'], rows, [1.3, 1.4, 1.4, 1.4, 1.4], size=7.5,
      y=1.15)
set_text(shape(s, 'Header'), 'What it shows')
set_lead(shape(s, 'Findings'), [
    ('The score barely depends on the protocol:', 'K-fold and LOSO within 0.03 for dDTF-GL and dDTF-GL+ everywhere.'),
    ('The rank does:', 'under LOSO every model trains on more subjects; the LOSO ranks fill in as the runs finish.'),
    ('Next:', 'the new settings\' LOSO (716 runs) and the remaining networks, then both protocols side by side.')])
takeaway(s, 'K-fold is the protocol; LOSO is reported next to it as it completes.')

# 16 conclusion
s = S[15]
set_text(shape(s, 'Subtitle'), 'Subject K-fold complete; the dDTF-GL feature-search settings ranked with every model; LOSO under way')
finds = [sh for sh in s.shapes if sh.name.startswith('Findings')]
set_lead(finds[0], [
    ('Comparison:', 'cross-validated over all subjects, no model wins everywhere; most first places are within noise of the second.'),
    ('dDTF-GL:', f'with the feature search\'s blocks the no-network chain is first or level with the first on {len(dd_level)} of 9 settings, '
     'clearly first on STEW 2-class, and leaves the bottom of the motor-imagery tables.'),
    ('Still the networks\':', 'motor imagery (EEG Conformer, CBraMod) and sleep staging (L-SeqSleepNet, with four models level'
     + (f'; the per-dataset set given the same context, κ {score("SleepEDF", "ddtf-gl-pdx"):.3f}, is level with all but L-SeqSleepNet' if PDX_DONE else '')
     + ').'),
    ('Fairness:', 'the dDTF-GL variants had a search on validation data that the networks did not.')])
set_lead(finds[1], [
    ('LOSO:', 'finish (about 12/4–12/6) and report it next to K-fold.'),
    (('Sleep context:', 'give every dDTF-GL variant the neighbouring epochs the networks see.') if PDX_DONE else
     ('Per-dataset set, extended:', 'new raw (entropy, wPLI) and generated features (tangent space, CSP; sleep: neighbouring epochs, '
      'HMM), chosen inside each fold, where it ranks third or lower (running on CARC).')),
    ('dDTF-GL:', 'the nested search (tuned inside each K-fold fold, so no configuration sees a test subject) on CARC.'),
    ('Paper:', 'rewrite the review\'s results on subject K-fold.')])
takeaway(s, 'searched features make the no-network chain competitive on state tasks; the search itself must move inside the folds.')
# 17 appendix: the feature pool (added 2026-12-07)
s = S[16]
set_text(shape(s, 'Title'), 'Appendix: the feature pool of the dDTF-GL variants')
set_text(shape(s, 'Subtitle'), 'Raw: computed from each window alone; generated: fitted on a run\'s training subjects; size on BCI-IV-2a; '
         'descriptions: report Appendix A')
for nm in ('Header', 'Findings'):              # absent when the base deck is this script's own earlier output
    for sh in [x for x in s.shapes if x.name.startswith(nm)]:
        sh._element.getparent().remove(sh._element)
_use = feature_use()
_short = {'ddtf-gl': 'dDTF-GL', 'ddtf-gl-plus': 'GL+', 'ddtf-gl-shared': 'shared', 'ddtf-gl-pd': 'per-dataset', 'ddtf-gl-mi': 'MI set',
          'ddtf-gl-pdx': 'extended'}
rows = [[f'{name} ({code})', chan, kind.replace(' (fitted on the training subjects)', ' (fitted)'), time_, size, bci, pool,
         ', '.join(f'{_short[v]} ({len(d)})' for v, d in _use.get(code, {}).items()) or 'not chosen']
        for code, name, what, chan, kind, time_, size, bci, stew, pool in FEATURES]
_gf = table(s, ['Feature (code)', 'Channels', 'Raw / generated', 'Time scale', 'Size', 'BCI-IV-2a', 'From',
                'Used by (variant: number of datasets)'], rows, [2.2, 2.1, 1.6, 1.25, 1.3, 0.75, 1.3, 2.1], x=0.35, y=1.05, size=6)
for _r in _gf.table.rows:                      # 23 rows: tighter than table()'s 0.25 in, so the takeaway stays clear
    _r.height = Inches(0.2)
takeaway(s, 'in-channel band power, wavelet and waveform features dominate the chosen sets; the dDTF maps themselves only in dDTF-GL and '
         'dDTF-GL+ (their graph summaries also in the per-dataset set on Mumtaz2016 and SEED-V).')
s.notes_slide.notes_text_frame.text = ('Feature pool: tools/folds/summary_tables.py FEATURES; full table with descriptions: SUMMARY.md "The feature '
                                       'pool" and report Appendix A.')

prs.save(OUT)
print('wrote', OUT)
