"""The dDTF-GL per-dataset feature-search report (docs/reports/ddtf-gl/<date>_ddtf-gl_weekly-report.docx), built on the
2026-11-29 dDTF-GL report as the formatting template. Every number comes from ../../results through perds_data.py (report.json,
baselines.json, ranking_perds.json, perds_<target>.json), the figures from ../../results/figures (fs_figs.py).
  usage: python make_report_perds.py docs/reports/ddtf-gl/2026-11-29_ddtf-gl_weekly-report.docx <out.docx> <MM/DD/YYYY>
"""
import copy, os, sys
from xml.sax.saxutils import escape
import docx
from docx.shared import Inches
from docx.text.paragraph import Paragraph
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from perds_data import (FIN, MR, N_NEW_FINAL, N_NEW_SEARCH, NAME, PD, RES, ROW, SHORT, TARGETS, base, pv, rep, sgn,  # noqa: E402
                        welch)

TEMPLATE, OUT, DATE = sys.argv[1], sys.argv[2], sys.argv[3]
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
q = lambda t: f'{{{W}}}{t}'

doc = docx.Document(TEMPLATE)
body = doc.element.body
els = list(body.iterchildren())
T = {k: els[i] for k, i in dict(blank=0, header=1, rule=3, sec=4, bullet=6, kuo=13, fb_blank=14, labmates=15, fb_blank2=17,
                                    h=21, body=22, tcap=26, tbl=27, after_tbl=28, img=47, fcap=48, plan=80).items()}
assert 'Prof. Kuo' in Paragraph(T['kuo'], doc).text and 'Labmates' in Paragraph(T['labmates'], doc).text
assert Paragraph(T['tcap'], doc).text.startswith('Table 1.') and Paragraph(T['fcap'], doc).text.startswith('Figure A.')
assert Paragraph(T['plan'], doc).text.startswith('Leave-one-subject-out')
sect = body.find(q('sectPr'))
for e in els:
    if e is not sect: body.remove(e)
out = []


def add(e): out.append(e); return e


def para(proto, lead='', rest=''):
    p = copy.deepcopy(T[proto])
    runs = p.findall(q('r'))
    if len(runs) >= 2:
        for r in runs[2:]: p.remove(r)
        runs[0].find(q('t')).text = lead
        runs[1].find(q('t')).text = rest
        for r in runs[:2]: r.find(q('t')).set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        if not lead: p.remove(runs[0])
    else:
        runs[0].find(q('t')).text = lead + rest
    return add(p)


def blank(proto='blank'): return add(copy.deepcopy(T[proto]))


def cell(text, w, header, bold, align):
    shd = '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>' if header else ''
    b = '<w:b/><w:bCs/>' if (header or bold) else '<w:bCs/>'
    return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}<w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/><w:jc w:val="{align}"/>'
            f'<w:rPr><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr></w:pPr><w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:eastAsia="Times New Roman" '
            f'w:hAnsi="Times New Roman" w:cs="Times New Roman"/>{b}<w:sz w:val="16"/><w:szCs w:val="16"/><w:lang w:val="en-US"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p></w:tc>')


def table(widths, rows, bold=(), align=None):
    """widths in twips, summing to 8640 (the template's table width); rows[0] = header; column 0 bold like the template."""
    assert sum(widths) == 8640, sum(widths)
    align = align or ['left'] + ['center'] * (len(widths) - 1)
    trs = []
    for i, row in enumerate(rows):
        tr = '<w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>' if i == 0 else '<w:trPr><w:cantSplit/></w:trPr>'
        tr += ''.join(cell(t, w, i == 0, c == 0 or (i, c) in bold, 'center' if i == 0 else align[c]) for c, (t, w) in enumerate(zip(row, widths)))
        trs.append(f'<w:tr>{tr}</w:tr>')
    tblpr = etree.tostring(T['tbl'].find(q('tblPr'))).decode()
    grid = ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    x = f'<w:tbl xmlns:w="{W}">{tblpr}<w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>'
    add(etree.fromstring(x))
    blank('after_tbl')


def figure(path, caption):
    p = add(copy.deepcopy(T['img']))
    for r in p.findall(q('r')): p.remove(r)
    Paragraph(p, doc).add_run().add_picture(path, width=Inches(6.0))
    para('fcap', '', caption)


def f3(v): return f'{v:.3f}'


def names(ts): return ', '.join(SHORT[t] for t in ts[:-1]) + (' and ' if len(ts) > 1 else '') + SHORT[ts[-1]] if ts else 'none'


R = ROW
UP = [t for t in TARGETS if R[t]['pc'] > R[t]['gp'] and R[t]['p_pc_gp'] < 0.05]
LEVEL = [t for t in TARGETS if R[t]['p_pc_gp'] >= 0.05]
DOWN = [t for t in TARGETS if R[t]['pc'] < R[t]['gp'] and R[t]['p_pc_gp'] < 0.05]
CHAINED = [t for t in TARGETS if not R[t]['chain_same']]
FIRST = [t for t in TARGETS if R[t]['rank'][0] == 1]

# ---------------------------------------------------------------- header
blank()
hdr = add(copy.deepcopy(T['header']))
ts = [t for t in hdr.iter(q('t'))]
assert ts[1].text.startswith('Report #')
ts[1].text = f'Report # – {DATE}'
blank()

# ---------------------------------------------------------------- I
add(copy.deepcopy(T['rule'])); para('sec', 'I. Task achieved Last Week'); add(copy.deepcopy(T['rule']))
para('bullet', 'Per-dataset feature search. ', 'For each of the seven datasets, its own greedy search over all 14 feature blocks on the '
     'validation subjects, then dDTF-GL+\'s chain stages on the chosen blocks, then seeds 0–4 on the test subjects '
     f'({N_NEW_SEARCH} new validation runs, {N_NEW_FINAL} test runs). dDTF-GL+ had only chosen among six preset sets of its own four blocks.')
para('bullet', 'Result. ', f'With blocks and chain chosen per dataset, dDTF-GL is above dDTF-GL+ on {len(UP)} of 7 datasets '
     f'({names(UP)}) and level on {names(LEVEL)}' + (f', below on {names(DOWN)}' if DOWN else '') + '. '
     f'It is first of all models on {names(FIRST)}, and reaches {f3(R["BCIC-IV-2a"]["pc"])} on BCI-IV-2a, level with EEGNet '
     f'({f3(R["BCIC-IV-2a"]["other"][1])}, p {pv(R["BCIC-IV-2a"]["rank"][2]["p"])}).')
para('bullet', 'Per dataset vs. shared. ', 'Choosing blocks per dataset pays most where one family dominates a dataset: coherence on '
     f'STEW ({f3(R["STEW-rest"]["sh"])} → {f3(R["STEW-rest"]["pf"])}) and the motor imagery blocks on BCI-IV-2a '
     f'({f3(R["BCIC-IV-2a"]["sh"])} → {f3(R["BCIC-IV-2a"]["pf"])}); on PhysioNet-MI the shared set was already as good.')
para('bullet', 'Ranking. ', f"Mean rank over the seven datasets: per-dataset blocks with tuned chain {MR['Per-dataset, tuned chain']:.1f}, "
     f"with the fixed chain {MR['Per-dataset blocks']:.1f}, LaBraM-Base {MR['LaBraM-Base']:.1f}, shared set {MR['Shared set']:.1f}, "
     f"dDTF-GL+ {MR['dDTF-GL+']:.1f}: the best two of all models on the fixed splits.")
para('bullet', 'Repository. ', 'The feature search is in methods/ddtf-gl/experiments/feature-search: code, every run, the results and the '
     'scripts that make these figures, this report and the slides; code/reproduce.sh collect recomputes every number from the runs.')

# ---------------------------------------------------------------- II
add(copy.deepcopy(T['rule'])); para('sec', 'II. Feedback and Interaction'); add(copy.deepcopy(T['rule']))
add(copy.deepcopy(T['kuo'])); blank('fb_blank'); add(copy.deepcopy(T['labmates'])); blank('fb_blank'); blank('fb_blank2')

# ---------------------------------------------------------------- III
add(copy.deepcopy(T['rule'])); para('sec', 'III. Report'); add(copy.deepcopy(T['rule']))

para('h', 'The question')
para('body', 'Each earlier version left one part untuned. ', 'dDTF-GL+ (11/20) tuned its chain per dataset but chose its blocks from '
     'six preset sets of four blocks; the shared set (11/29) chose blocks from all 14, once for all datasets, with the chain fixed. '
     'This week both are chosen per dataset, on the validation subjects only (Table 1): which blocks each dataset wants, and how much '
     'the chain adds on top of them.')
para('tcap', '', 'Table 1. What each dDTF-GL variant chooses. Fixed chain: standardise, all features (no DFT, no AXB), LNT projections, '
     'XGBoost with depth 3, 500 trees, learning rate 0.1.')
table([1900, 3240, 1100, 2400],
      [['Variant', 'Feature blocks', 'Per dataset', 'Chain'],
       ['dDTF-GL', 'the dDTF maps', 'no', 'the paper\'s: DFT 0.5, AXB, LNT'],
       ['dDTF-GL+ (11/20)', 'one of six preset sets of ddtf, graph, spec, spect', 'yes', 'tuned: four stages'],
       ['Shared set (11/29)', 'wav+wava+asym+statt: greedy over all 14 blocks, all seven datasets at once', 'no', 'fixed'],
       ['Per-dataset blocks', 'greedy over all 14 blocks, each dataset alone', 'yes', 'fixed'],
       ['+ tuned chain', 'the same blocks', 'yes', 'dDTF-GL+\'s stages on top']],
      bold={(4, 0), (5, 0)}, align=['left', 'left', 'center', 'left'])

para('h', 'Protocol')
para('body', 'Block search. ', 'Start from the dataset\'s best single block in the 11/29 screen; each step adds the block that raises the '
     'dataset\'s validation score most (κ; AUROC on Mumtaz2016 and MentalArithmetic, the checkpoint metrics of every model in those '
     'pipelines), and only if it adds at least 0.005, so simpler sets win ties. Candidates within 0.001 of each other are tied and the one '
     'with the lower validation log loss wins; this only decides Mumtaz2016, where ddtf and graph both reach AUROC 1.000 alone and every addition to graph 0.999 or more.')
para('body', 'Chain stages. ', 'dDTF-GL+\'s own rules (tune.py), in order: projections (LNT; + LDA; + linear SVM; + RBF SVM; LDA and SVMs '
     'without LNT), feature counts (DFT keeps 0.1–1 of the features, AXB on or off), XGBoost (depth 3 or 6, 500 or 1,000 trees); a '
     'candidate replaces the current chain only with a strictly higher validation score.')
para('body', 'Same data. ', 'Windows, subject splits, search seeds and metrics are those of the 11/29 report (its Table 2); runs the shared '
     'searches had already made are reused. The final runs use seeds 0–4 and are scored once on the test subjects; p is Welch\'s t-test '
     'over seeds.')

para('h', 'What each dataset chose')
rows = [['Dataset', 'Block search (validation score)', 'Stopped at', 'Chain chosen (validation)']]
for t in TARGETS:
    r = R[t]
    pathtxt = ' → '.join(f'{lab} {v:.3f}' for lab, v in r['steps'])
    stop = f'{r["stop"][0]} {r["stop"][1]:.3f}' if r['stop'] else f'{len(r["steps"]) - 1} steps (limit)'
    ch = r['chain_desc'] + ('' if r['chain_same'] else f': {r["val_chain"]:.3f}')
    rows.append([NAME[t], pathtxt, stop, ch])
para('tcap', '', 'Table 2. The per-dataset searches. Block search: the best single block, then each block added, with the validation score '
     '(κ; AUROC on Mumtaz2016 and MentalArithmetic). Stopped at: the best next block, which added less than 0.005. Chain: what the '
     'chain stages changed against the fixed chain.')
table([1700, 3040, 1500, 2400], rows, align=['left', 'left', 'left', 'left'])
SIZES = ', '.join(f"{SHORT[t]} {len(R[t]['feat'].split('+'))}" for t in TARGETS)
para('body', 'Small sets. ', f'Every dataset stops at one to three blocks ({SIZES}), fewer than the shared set\'s four. Wavelet energy (wav) '
     'is in five of the seven sets; coherence enters only on STEW, and the dDTF features only on Mumtaz2016, by a tie-break.')

para('h', 'Test results')
figure(f'{RES}/figures/fig_perds_doc.png', 'Figure A. dDTF-GL+ (green), the shared set (blue), the per-dataset blocks with the fixed chain '
       '(purple ring) and with the tuned chain (purple), against the best other model in each pipeline (black tick). Subject-independent '
       'test sets, mean over seeds 0–4; the numbers: dDTF-GL+ → per-dataset blocks with tuned chain.')
rows = [['Dataset', 'dDTF-GL+', 'Shared set', 'Per-dataset blocks', '+ tuned chain', 'Δ vs. dDTF-GL+ (p)', 'Best other']]
bold = set()
for i, t in enumerate(TARGETS, 1):
    r = R[t]
    rows.append([NAME[t], f3(r['gp']), f3(r['sh']), f3(r['pf']), f3(r['pc']), f"{sgn(r['pc'] - r['gp'])} ({pv(r['p_pc_gp']).replace('= ', '')})",
                 f"{r['other'][0]} {r['other'][1]:.3f}"])
    vals = {1: r['gp'], 2: r['sh'], 3: r['pf'], 4: r['pc']}
    bold.add((i, max(vals, key=vals.get)))
para('tcap', '', 'Table 3. Test scores: balanced accuracy, accuracy on STEW, κ on Sleep-EDF-78 (all 21,080 test epochs; best other: '
     'the 20,976 common epochs), mean over seeds 0–4. Bold: the best of the four dDTF-GL variants. p: Welch\'s t-test of the tuned chain '
     'against dDTF-GL+.')
table([1700, 860, 860, 1080, 980, 1360, 1800], rows, bold=bold)


def vs_best(t):
    """The tuned per-dataset setting against the best model of the pipeline: (rank, n, best model, p)."""
    i, n, row = R[t]['rank']
    from perds_data import RK
    best = RK['datasets'][t]['rows'][0]
    return i, n, best['model'].replace(' (bd)', ''), best['mean'], row['p']


st, ma, mi, sl = R['STEW-rest'], R['MentalArithmetic'], R['BCIC-IV-2a'], R['SleepEDF']
mi_i, _, mi_best, mi_bv, mi_p = vs_best('BCIC-IV-2a')
para('body', 'Where choosing per dataset pays. ', f'STEW takes coherence, its best single block in the screen, with wavelet energy: '
     f'{f3(st["pf"])} with the fixed chain and {f3(st["pc"])} with the tuned one, {sgn(st["pc"] - st["gp"])} over dDTF-GL+ and '
     f'{sgn(st["pc"] - st["other"][1])} over LaBraM-Base, the best other model (p {pv(st["p_pc_gp"])} against dDTF-GL+). The shared '
     f'search did try coh: at its step 2, wav+wava+coh raised STEW\'s validation κ to 0.733 (with asym: 0.621) but lowered both motor '
     f'imagery datasets, MentalArithmetic and SEED, so the shared set took asym. MentalArithmetic takes wav+asym ({f3(ma["pf"])}; '
     f'{f3(ma["pc"])} with AXB on), {sgn(ma["pc"] - ma["gp"])} over dDTF-GL+ (p {pv(ma["p_pc_gp"])}). BCI-IV-2a picks the motor imagery '
     f'set again, and the chain (LDA and both SVMs on top of LNT, deeper trees) lifts it to {f3(mi["pc"])}, '
     + (f'level with {mi_best} ({mi_bv:.3f}, p {pv(mi_p)}).' if mi_p is not None and mi_p >= 0.05 else
        f'rank {mi_i} of the pipeline ({mi_best} {mi_bv:.3f}).')
     + f' Smaller gains: SEED takes wav+stat ({f3(R["SEED"]["pf"])}, {sgn(R["SEED"]["pf"] - R["SEED"]["sh"])} over the shared set, '
       f'p {pv(R["SEED"]["p_pf_sh"])}), and Sleep-EDF wav+ratio+rtime, level with dDTF-GL+ until the chain is tuned.')
ph, mu, se = R['PhysioNet-MI'], R['Mumtaz2016'], R['SEED']
para('body', 'Where it does not. ', f'On PhysioNet-MI the per-dataset set (wav+wava+rtime, {f3(ph["pf"])}) is level with the shared set '
     f'({f3(ph["sh"])}, p {pv(ph["p_pf_sh"])}): its search added rtime where the shared one added asym and statt. On Mumtaz2016 the validation subjects cannot tell sets apart (AUROC 1.000), the log-loss tie-break picks '
     f'graph, the dDTF flow summaries, and the result ({f3(mu["pf"])}) is level with dDTF-GL+ ({f3(mu["gp"])}, p {pv(welch(rep[f"pd_feat_Mumtaz2016"]["targets"]["Mumtaz2016"]["per_seed"], base["Mumtaz2016"]["ddtf-gl-plus"]["per_seed"]))}), '
     'whose blocks are the dDTF maps and graph as well.')
gains = {t: R[t]['pc'] - R[t]['pf'] for t in CHAINED}
para('body', 'The chain adds little. ', f'The chain stages changed the chain on {len(CHAINED)} of 7 datasets ({names(CHAINED)}); on test '
     f'they add {min(gains.values()):+.3f} to {max(gains.values()):+.3f}, most on Sleep-EDF ({f3(sl["pf"])} → {f3(sl["pc"])}: LDA and deeper '
     'trees). Most of the gain over dDTF-GL+ comes from the blocks.' if CHAINED else 'The chain stages changed nothing.')

para('h', 'Results by method, updated: ranks with the per-dataset settings')
para('body', 'The rank grid. ', 'Figure B is the 11/29 rank grid with the two per-dataset settings added to the models tuned here; every '
     'other entry is scored as before (Sleep-EDF: κ on the 20,976 common test epochs). STEW\'s 3 levels and SEED-V were not run in the '
     'feature searches (n.r.), so those two columns rank the other nine models only.')
figure(f'{RES}/figures/fig_ranks_perds_doc.png', 'Figure B. Rank by mean in each shared pipeline (1 = best of n; darker = better), with '
       'the shared and motor imagery sets of 11/29 and this week\'s per-dataset blocks, with the fixed and the tuned chain. Metrics: balanced '
       'accuracy; accuracy on STEW; κ on Sleep-EDF-78. ATCNet and DeepSleepNet: braindecode\'s. n.a.: L-SeqSleepNet runs on sleep only; '
       'n.r.: not run in the feature searches. SEED-V\'s subject split is at chance for every model, so its ranks are noise.')
order = sorted(MR, key=MR.get)
DISP = {'Per-dataset, tuned chain': 'per-dataset blocks with tuned chain', 'Per-dataset blocks': 'with fixed chain', 'Shared set': 'shared set'}
para('body', 'Mean rank. ', 'Over the seven settings every new row ran: ' + ', '.join(f'{DISP.get(m_, m_)} {MR[m_]:.1f}' for m_ in order[:6])
     + f'. The tuned per-dataset setting is first on {names(FIRST)}, third on BCI-IV-2a and SEED, and weakest on Sleep-EDF '
     f'({R["SleepEDF"]["rank"][0]} of {R["SleepEDF"]["rank"][1]}), where most models above it see sequences of epochs.')

para('h', 'Caveats')
para('body', 'Seven configurations, not one. ', 'The per-dataset version is a search per dataset, as dDTF-GL+ is; it measures what tuning '
     'per dataset can add. The answer to the one-representation goal stays the shared set.')
para('body', 'Small validation sets. ', 'BCI-IV-2a chooses on two validation subjects and tests on two; Mumtaz2016\'s validation AUROC '
     'saturates, so its choice is a tie-break; each greedy step rests on one or two search seeds.')
para('body', 'Seed spread. ', f'MentalArithmetic varies most across seeds (SD {ma["pc_sd"]:.3f} with the tuned chain), so its gain over '
     'dDTF-GL+ is less certain than its size suggests.')
para('body', 'Fixed splits. ', 'These are the fixed subject-independent splits of the 11/20 grid. Since 11/29 the repository\'s protocol '
     'is subject K-fold (subject-cv); none of the new dDTF-GL settings has run there yet.')

para('h', 'Conclusion')
para('body', '', f'Choosing blocks per dataset from the 14 is what dDTF-GL+ was missing: with them dDTF-GL is above dDTF-GL+ on '
     f'{len(UP)} of 7 datasets and first of all models on {names(FIRST)}. The blocks do the work; the chain adds at most '
     f'{max(gains.values()) if gains else 0:.3f}.')
GAP = {t: R[t]['pc'] - R[t]['sh'] for t in TARGETS}
NEAR = [t for t in TARGETS if GAP[t] <= 0.02]
para('body', '', 'The datasets disagree on what they need: coherence for STEW, the slow waveform with band-power asymmetry and time course '
     f'for motor imagery, wavelet energy on five of seven. The shared set is within 0.02 of the per-dataset version on {names(NEAR)} and '
     f'{min(GAP[t] for t in TARGETS if t not in NEAR):.2f}–{max(GAP.values()):.2f} below it on the others, most on BCI-IV-2a and STEW.')
blank()

# ---------------------------------------------------------------- IV
add(copy.deepcopy(T['rule'])); para('sec', 'IV. Plan for next week'); add(copy.deepcopy(T['rule']))
para('plan', '', 'Run the shared set and the per-dataset settings under subject K-fold, the repository\'s protocol since 11/29, so they '
     'can enter SUMMARY.md and the review paper.')
para('plan', '', 'Leave-one-subject-out on BCI-IV-2a, since its split tests on two people.')
para('plan', '', 'The eye-movement control for wava: central channels only against frontal channels only.')
para('plan', '', 'STEW\'s coherence: check that it is not volume conduction (icoh alone, and coherence of distant channel pairs only).')

for e in out: sect.addprevious(e)
for b in list(body.iter(q('bookmarkStart'))) + list(body.iter(q('bookmarkEnd'))): b.getparent().remove(b)  # cloned prototypes repeat bookmark ids
xml = etree.tostring(doc.element).decode()
for rId, rel in list(doc.part.rels.items()):
    if rel.reltype.endswith('/image') and f'"{rId}"' not in xml:
        doc.part.drop_rel(rId)
doc.save(OUT)
print('saved', OUT)
