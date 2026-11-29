"""The 2026-11-29 dDTF-GL feature-search report (docs/reports/ddtf-gl/2026-11-29_ddtf-gl_weekly-report.docx), built on the
2026-11-20 review-paper report as the formatting template. Every number comes from ../../results (report.json,
baselines.json, ranking.json), the figures from ../../results/figures (fs_figs.py).
  usage: python make_report.py docs/reports/review-paper/2026-11-20_review-paper_weekly-report.docx <out.docx>
"""
import copy, json, os, sys
from xml.sax.saxutils import escape
import docx
from docx.shared import Inches
from docx.text.paragraph import Paragraph
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, '../../results'))
TEMPLATE, OUT = sys.argv[1], sys.argv[2]
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
q = lambda t: f'{{{W}}}{t}'

rep = json.load(open(f'{RES}/report.json'))
base = json.load(open(f'{RES}/baselines.json'))
RK = json.load(open(f'{RES}/ranking.json'))
doc = docx.Document(TEMPLATE)
body = doc.element.body
els = list(body.iterchildren())
T = {k: els[i] for k, i in dict(blank=0, header=1, rule=3, sec=4, bullet=6, kuo=13, fb_blank=14, labmates=15, fb_blank2=17,
                                    h=21, body=22, tcap=26, tbl=27, after_tbl=28, img=40, fcap=41, plan=70).items()}
assert 'Prof. Kuo' in Paragraph(T['kuo'], doc).text and 'Labmates' in Paragraph(T['labmates'], doc).text
assert Paragraph(T['tcap'], doc).text.startswith('Table 1.') and Paragraph(T['fcap'], doc).text.startswith('Figure A.')
assert Paragraph(T['plan'], doc).text.startswith('Draft the review')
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


def pv(p): return '< 0.001' if p < 0.001 else f'= {p:.3f}' if p < 0.01 else f'= {p:.2f}'


def m(label, t): return rep[label]['targets'][t]


# ---------------------------------------------------------------- header
blank()
hdr = add(copy.deepcopy(T['header']))
ts = [t for t in hdr.iter(q('t'))]
assert ts[1].text.startswith('Report #')
ts[1].text = 'Report # – 11/29/2026'
blank()

# ---------------------------------------------------------------- I
add(copy.deepcopy(T['rule'])); para('sec', 'I. Task achieved Last Week'); add(copy.deepcopy(T['rule']))
para('bullet', 'dDTF-GL feature search. ', 'Added ten feature blocks in the four families asked for (wavelet features, band-power ratios, statistical features '
     'and a coherence matrix) next to dDTF-GL+\'s four; chose combinations on the validation subjects only (826 runs on 7 targets) and scored six '
     'selected sets once on the test subjects, seeds 0–4 (270 runs). Code and outputs live in ~/gl-feature-search on mcl-server; the repository code is unchanged.')
para('bullet', 'Motor imagery. ', 'wava+rtime+asym, the slow wavelet waveform with two band-power blocks, lifts dDTF-GL+ from 0.335 to 0.509 on BCI-IV-2a '
     'and from 0.490 to 0.604 on PhysioNet-MI, within 0.02 of EEGNet and CBraMod.')
para('bullet', 'One shared representation. ', 'wav+wava+asym+statt, chosen by a greedy search over all seven targets, beats dDTF-GL on six of seven datasets '
     'and matches or beats dDTF-GL+ on four, with one configuration where dDTF-GL+ used seven.')
para('bullet', 'Ranking. ', 'Ranked with every model of the rank grid, the shared set has the second-best mean rank over the seven datasets, after LaBraM-Base: first on MentalArithmetic, second on PhysioNet-MI, third on STEW and SEED. The MI set is third on BCI-IV-2a.')

# ---------------------------------------------------------------- II
add(copy.deepcopy(T['rule'])); para('sec', 'II. Feedback and Interaction'); add(copy.deepcopy(T['rule']))
add(copy.deepcopy(T['kuo'])); blank('fb_blank'); add(copy.deepcopy(T['labmates'])); blank('fb_blank'); blank('fb_blank2')

# ---------------------------------------------------------------- III
add(copy.deepcopy(T['rule'])); para('sec', 'III. Report'); add(copy.deepcopy(T['rule']))

para('h', 'Goal and selection rules')
para('body', 'The goal. ', 'Lift dDTF-GL and dDTF-GL+ on motor imagery without losing what they do well elsewhere, with four new feature families: wavelet '
     'features, band-power ratios, statistical features and a coherence matrix. dDTF-GL+ (11/20 report) had beaten dDTF-GL on 8 of 10 targets, mostly '
     'through band power, but stayed at 0.335 on BCI-IV-2a and 0.490 on PhysioNet-MI, against 0.53–0.63 for the best networks.')
para('body', 'Three rules, in order. ', 'Validation only: every choice is made on the validation subjects, and the test subjects are scored once. One '
     'representation, at least three datasets: the best outcome is a single fixed feature set that works on at least three datasets, not a different search '
     'result per dataset. Simpler wins ties: when two sets score the same within noise, the one with fewer blocks and features is kept.')

para('h', 'Ten new feature blocks')
para('body', 'What was added. ', 'Each block is computed once per dataset from the windows of its shared pipeline and can be combined with any other '
     '(Table 1). wava is the motor imagery idea of the 11/25 isolated test: the slow, time-locked waveform that band power throws away, here as wavelet '
     'coefficients. A block a dataset cannot have is left out there: per-second blocks on SEED\'s 1-s windows, mirror pairs on Sleep-EDF\'s two bipolar channels.')
para('tcap', '', 'Table 1. Feature blocks. C: channels; S: whole seconds per window; L: wavelet levels; T: samples; P: mirror channel pairs. Bands: 1–3, '
     '4–7, 8–13, 14–30, 31–50 Hz. Last column: features on BCI-IV-2a. Bold: the blocks of the shared set.')
table([1000, 700, 4360, 1500, 1080],
      [['Family', 'Block', 'What it measures', 'Size', 'BCI-IV-2a'],
       ['Existing', 'ddtf', 'dDTF connectivity maps, 5 bands', '5·C²', '2,205'],
       ['Existing', 'graph', 'out-, in-, net and self-flow of the maps', '20·C', '420'],
       ['Existing', 'spec', 'log band power and relative power, whole window', '10·C', '210'],
       ['Existing', 'spect', 'log band power per 1-s segment', '5·C·S', '420'],
       ['Wavelet', 'wav', 'db4 DWT down to ~4 Hz: log energy, relative energy and kurtosis per sub-band', '3·C·(L+1)', '378'],
       ['Wavelet', 'wavt', 'wavelet sub-band energy in each 1-s part', 'C·(L+1)·S', '504'],
       ['Wavelet', 'wava', 'the approximation coefficients: the slow, time-locked waveform below ~4 Hz', 'C·T/2^L', '525'],
       ['Ratio', 'ratio', 'log ratio of every pair of bands (e.g. θ/β), whole window', '10·C', '210'],
       ['Ratio', 'rtime', 'each 1-s segment\'s band power over the window\'s (change within the trial)', '5·C·S', '420'],
       ['Ratio', 'asym', 'left over right band power of mirror pairs (C3/C4, FC1/FC2 …), window and per second', '5·P·(1+S)', '200'],
       ['Statistical', 'stat', 'log variance, skewness, kurtosis, Hjorth mobility and complexity, line length, zero crossings, peak-to-peak', '8·C', '168'],
       ['Statistical', 'statt', 'log variance and Hjorth parameters per 1-s segment', '3·C·S', '252'],
       ['Coherence', 'coh', 'magnitude-squared coherence of every channel pair, per band', '5·C(C−1)/2', '1,050'],
       ['Coherence', 'icoh', 'imaginary coherency per pair and band, blind to zero-lag volume conduction', '5·C(C−1)/2', '1,050']],
      bold={(i, 1) for i in (5, 7, 10, 12)}, align=['left', 'left', 'left', 'center', 'center'])

para('h', 'Protocol')
para('body', 'Same data, splits and metrics. ', 'Every run uses the windows, subject splits and metrics of dDTF-GL, dDTF-GL+ and the networks in each '
     'shared pipeline (Table 2); only the feature blocks change. SEED-V is left out: every model is at chance there across subjects.')
para('tcap', '', 'Table 2. Targets, splits and metrics. Selection uses the checkpoint metric of the networks in that pipeline, on the validation subjects; '
     'the test metric is the one reported for every model.')
table([1700, 2780, 1460, 1000, 1700],
      [['Target', 'Split', 'Selection (validation)', 'Search seeds', 'Reported (test)'],
       ['BCI-IV-2a', 'CBraMod\'s 5 / 2 / 2 subjects', 'κ', '0, 1', 'balanced accuracy'],
       ['PhysioNet-MI', 'CBraMod\'s 70 / 19 / 20 subjects', 'κ', '0', 'balanced accuracy'],
       ['Mumtaz2016', 'CBraMod\'s subject split', 'AUROC', '0', 'balanced accuracy'],
       ['MentalArithmetic', 'CBraMod\'s subject split', 'AUROC', '0, 1', 'balanced accuracy'],
       ['STEW rest vs. task', '7-fold GroupKFold, validation = the next fold', 'κ, pooled over folds', '0', 'accuracy, pooled'],
       ['Sleep-EDF-78', '62 / 8 / 8 subjects', 'κ', '0', 'κ'],
       ['SEED, subject split', 'subject split; the search trains on every 4th window', 'κ', '0', 'balanced accuracy']],
      align=['left', 'left', 'center', 'center', 'center'])
para('body', 'The chain is fixed ', 'while features are compared: standardise, keep all features (no DFT selection, no AXB), add LNT projections, XGBoost '
     'with depth 3, 500 trees and learning rate 0.1. The repository\'s gl_plus.fit_predict runs unchanged from a read-only snapshot.')
para('body', 'The search. ', '(1) Every block alone on every target (210 runs). (2) Greedy forward selection: add the block that raises the validation '
     'objective most, and stop when none adds enough. It runs once on motor imagery (mean κ of BCI-IV-2a and PhysioNet-MI; stop below +0.005) and once on '
     'all seven targets (the mean over targets of (score − chance) / (best single block − chance); stop below +0.01); 616 runs in all. (3) The selected sets '
     'run on seeds 0–4 and are scored once on the test subjects (270 runs), with Welch\'s t-test over seeds against dDTF-GL+.')

para('h', 'Motor imagery: the waveform leads, band power adds to it')
para('body', 'wava leads on its own. ', 'In the screen, wava reaches validation κ 0.334 on BCI-IV-2a and 0.375 on PhysioNet-MI; no other block passes 0.21 '
     'on either. Across subjects the imagined movements are told apart by the slow waveform locked to the cue, not by window-level band power, as in the 11/25 test.')
para('tcap', '', 'Table 3. Greedy selection on motor imagery: validation κ (BCI-IV-2a: seeds 0–1; PhysioNet-MI: seed 0).')
table([700, 2740, 1300, 1300, 1300, 1300],
      [['Step', 'Representation', 'BCI-IV-2a κ', 'PhysioNet-MI κ', 'Mean κ', 'Change'],
       ['0', 'wava', '0.334', '0.375', '0.354', '—'],
       ['1', '+ asym', '0.357', '0.377', '0.367', '+0.013'],
       ['2', '+ rtime', '0.372', '0.394', '0.383', '+0.016'],
       ['3', '+ graph (not kept)', '0.351', '0.407', '0.379', '−0.004']],
      align=['center', 'left', 'center', 'center', 'center', 'center'])
para('body', 'Band power helps on top of it. ', 'asym, the left–right difference of mu/beta power (the lateralised desynchronisation), and rtime, the '
     'change of power second by second after the cue, add 0.029 κ for 620 more features on BCI-IV-2a. Step 3 was not kept: graph helped PhysioNet-MI '
     '(+0.013) and hurt BCI-IV-2a (−0.021). So band power is not what hurts motor imagery: alone it carries little across subjects, but in these two forms '
     'it adds to the waveform.')


def ms(label, t, p=True):
    v = m(label, t)
    return f"{v['mean']:.3f} ± {v['sd']:.3f}" + (f" (p {pv(v['p_ddtf-gl-plus'])})" if p else '')


def bs(key, t):
    v = base[t][key]; return f"{v['mean']:.3f} ± {v['sd']:.3f}"


para('tcap', '', 'Table 4. Motor imagery on the test subjects: balanced accuracy, mean ± SD over seeds 0–4; Welch p against dDTF-GL+.')
table([3240, 2700, 2700],
      [['Representation', 'BCI-IV-2a', 'PhysioNet-MI'],
       ['dDTF-GL (the paper\'s chain)', bs('ddtf-gl', 'BCIC-IV-2a'), bs('ddtf-gl', 'PhysioNet-MI')],
       ['dDTF-GL+ (tuned per dataset)', bs('ddtf-gl-plus', 'BCIC-IV-2a'), bs('ddtf-gl-plus', 'PhysioNet-MI')],
       ['wava', ms('mi_wava', 'BCIC-IV-2a'), ms('mi_wava', 'PhysioNet-MI')],
       ['wava+rtime+asym (motor imagery set)', ms('mi_greedy', 'BCIC-IV-2a'), ms('mi_greedy', 'PhysioNet-MI')],
       ['wav+wava+asym+statt (shared set)', ms('univ_greedy3', 'BCIC-IV-2a'), ms('univ_greedy3', 'PhysioNet-MI')],
       ['Best network', 'EEGNet 0.529', 'CBraMod 0.627']],
      bold={(4, 1), (4, 2)})
para('body', 'Within 0.02 of the networks. ', 'wava+rtime+asym lifts dDTF-GL+ by 0.174 on BCI-IV-2a and by 0.113 on PhysioNet-MI, closing the gap to '
     'the best network from 0.194 and 0.136 to 0.020 and 0.023. The band-power blocks matter more on test than on validation: on BCI-IV-2a they add 0.119 '
     'on test against about 0.02 on validation, with only two test subjects. The set is narrow: on the other five datasets it is 0.04–0.20 below dDTF-GL+ '
     '(Table 6), so it is a motor imagery set, not the shared one.')

para('h', 'Across datasets: one shared set')
figure(f'{RES}/figures/fig_screen_doc.png', 'Figure A. Validation score of each block alone as a share of the best block on that dataset, (score − chance) / '
       '(best − chance), with chance κ 0 or AUROC 0.5. –: block not available on that dataset. Bold: the blocks of the shared set.')
para('body', 'No block leads everywhere. ', 'wav (wavelet sub-band energy) is the best single block on MentalArithmetic and Sleep-EDF, reaches at least '
     '0.86 of the best on five of the seven datasets and falls short only on motor imagery. wava is its mirror image: the best on both motor imagery '
     'datasets, 0.23–0.68 on MentalArithmetic, STEW, Sleep-EDF and SEED. coh leads STEW and stat leads SEED; Mumtaz2016 barely separates anything (8 of '
     'the 14 blocks reach AUROC 1.0). The dDTF maps rank 11th of 14 by mean share.')
para('tcap', '', 'Table 5. Greedy selection on all seven targets: mean share of the best single block (validation) and the runner-up at each step.')
table([700, 2740, 1500, 1300, 2400],
      [['Step', 'Set', 'Mean share', 'Change', 'Runner-up'],
       ['0', 'wav', '0.803', '—', 'stat alone 0.728'],
       ['1', '+ wava', '0.957', '+0.154', '+ asym 0.838'],
       ['2', '+ asym', '0.987', '+0.030', '+ statt 0.973'],
       ['3', '+ statt', '0.998', '+0.011', '+ wavt 0.988'],
       ['4', '+ stat (not kept)', '0.995', '−0.003', '+ wavt 0.995']],
      align=['center', 'left', 'center', 'center', 'left'])
para('body', 'What each block brings. ', 'wava brings motor imagery in, asym mostly lifts STEW and SEED, and statt (log variance and Hjorth parameters per '
     'second) lifts STEW again (κ 0.621 to 0.647) and BCI-IV-2a; its gain of 0.011 only just clears the bar. Adding rtime instead, which would make the '
     'union of the shared and motor imagery sets, scored 0.983 at step 3, below step 2\'s 0.987. At step 4 every fifth block lowered the score, so the '
     'search stopped at four blocks: 1,355 features on BCI-IV-2a, against 2,205 for the dDTF maps alone.')
figure(f'{RES}/figures/fig_test_doc.png', 'Figure B. dDTF-GL (grey) → dDTF-GL+ (green) → the shared set wav+wava+asym+statt (blue) per dataset, with the '
       'motor imagery set (orange ring) and the best other model in the same pipeline (black tick). Subject-independent test sets; mean over seeds 0–4.')

TG = [('BCIC-IV-2a', 'BCI-IV-2a', 'EEGNet 0.529'), ('PhysioNet-MI', 'PhysioNet-MI', 'CBraMod 0.627'), ('Mumtaz2016', 'Mumtaz2016', 'DGCNN 0.962'),
      ('MentalArithmetic', 'MentalArithmetic', 'ATCNet (bd) 0.695'), ('STEW-rest', 'STEW rest vs. task (acc.)', 'LaBraM-Base 0.818'),
      ('SleepEDF', 'Sleep-EDF-78 (κ)', 'LaBraM-Base 0.773'), ('SEED', 'SEED, subject split', 'LaBraM-Base 0.582')]
rows = [['Dataset', 'dDTF-GL', 'dDTF-GL+', 'Shared set', 'Δ vs. dDTF-GL+', 'MI set', 'Best other']]
for t, name, best in TG:
    sh = m('univ_greedy3', t); gp = base[t]['ddtf-gl-plus']['mean']
    mi = m('mi_greedy' if t in rep['mi_greedy']['targets'] else 'mi_greedy_rest', t)['mean']
    d = sh['mean'] - gp
    rows.append([name, f"{base[t]['ddtf-gl']['mean']:.3f}", f'{gp:.3f}', f"{sh['mean']:.3f}",
                 f"{'+' if d >= 0 else '−'}{abs(d):.3f} (p {pv(sh['p_ddtf-gl-plus'])})", f'{mi:.3f}', best])
para('tcap', '', 'Table 6. Test scores: balanced accuracy unless noted, mean over seeds 0–4; Welch p against dDTF-GL+. Shared set: wav+wava+asym+statt '
     '(Sleep-EDF without asym, SEED without statt); MI set: wava+rtime+asym. Best other: the best other model in that pipeline.')
table([1900, 820, 820, 950, 1500, 750, 1900], rows, bold={(i, 3) for i in range(1, 8)})
para('body', 'One set, close to seven tuned configurations. ', 'The shared set beats dDTF-GL on six of seven datasets (all but Mumtaz2016). Against '
     'dDTF-GL+, which chose its own blocks and chain for each dataset, it gains clearly on both motor imagery datasets, is level on MentalArithmetic '
     '(p = 0.12) and SEED, and is 0.004–0.018 behind on STEW, Sleep-EDF and Mumtaz2016. It is above ATCNet on MentalArithmetic and within 0.01 of '
     'CBraMod on PhysioNet-MI and of LaBraM-Base on STEW. SEED runs without statt, so its scores are the three-block set\'s.')
para('body', 'The fourth block is worth it. ', 'Against step 2\'s wav+wava+asym, statt adds 0.017 on BCI-IV-2a, 0.013 on Mumtaz2016, 0.005 on STEW and '
     '0.004 κ on Sleep-EDF (Welch p ≤ 0.025 each) and changes nothing beyond seed noise on the other three. The result is better, not the same, so the '
     'simpler-wins-ties rule does not apply.')
para('body', 'No dDTF block survives. ', 'The dDTF flow summaries (graph) were offered at every greedy step and never chosen; the dDTF maps led only on '
     'Mumtaz2016, where eight blocks tie at AUROC 1.0; and the coherence blocks were never selected.')

NEWSET = ('Shared set', 'MI set')


def rank_table(targets, caption):
    cols = [RK['datasets'][t] for t in targets]
    n = max(len(c['rows']) for c in cols)
    rows = [['Rank'] + [c['name'] for c in cols]]
    bold = set()
    for i in range(n):
        row = [str(i + 1)]
        for j, c in enumerate(cols, 1):
            if i < len(c['rows']):
                r = c['rows'][i]
                row.append(f"{r['model']} {r['mean']:.4f}" + ('' if r['p'] is None else f" (p {pv(r['p'])})"))
                if r['model'] in NEWSET: bold.add((i + 1, j))
            else:
                row.append('')
        rows.append(row)
    w0 = 620; w = (8640 - w0) // len(cols); ws = [w0] + [w] * len(cols); ws[-1] += 8640 - sum(ws)
    para('tcap', '', caption)
    table(ws, rows, bold=bold, align=['center'] + ['left'] * len(cols))


MR = {d['model']: d['mean_rank'] for d in RK['mean_rank']}
para('h', 'Results by method, updated: ranks with the new settings')
para('body', 'The rank grid. ', 'Figure C is the rank grid of the 11/17 and 11/20 reports (SUMMARY.md Section 3) with the two new settings added '
     'to the models tuned here: each model\'s rank by mean in every shared pipeline, one entry per model. The repository models are read with '
     'tools/compare_methods.py, compare_stew.py, compare_sleepedf.py and compare_seed.py, and their order is that of the 11/20 grid; the new settings '
     'are scored the same way (Sleep-EDF: κ on the 20,976 common test epochs). The feature search did not run STEW\'s 3 levels or SEED-V (n.r.), so '
     'those two columns rank the other nine models only.')
figure(f'{RES}/figures/fig_ranks_doc.png', 'Figure C. Rank by mean in each shared pipeline (1 = best of n; darker = better), with the two new settings. '
       'Metrics: balanced accuracy; accuracy on STEW; κ on Sleep-EDF-78. Shared set: dDTF-GL\'s chain on wav+wava+asym+statt, one configuration for '
       'every dataset; MI set: the same chain on wava+rtime+asym. ATCNet and DeepSleepNet: braindecode\'s. n.a.: L-SeqSleepNet runs on sleep only; '
       'n.r.: not run in the feature search. SEED-V\'s subject split is at chance for every model, so its ranks are noise.')
para('body', 'The shared set is the second-best entry overall. ', 'It is first on MentalArithmetic (0.736; level with dDTF-GL+, p = 0.12, and '
     'ATCNet, p = 0.27), second on PhysioNet-MI (0.620, level with CBraMod, p = 0.17) and third on STEW and SEED. Its mean rank over the seven '
     f"settings both new rows ran is {MR['Shared set']:.1f}, after LaBraM-Base ({MR['LaBraM-Base']:.1f}) and ahead of CBraMod, ATCNet and dDTF-GL+ ({MR['CBraMod']:.1f} each). "
     'It is weakest on BCI-IV-2a (8th) and Sleep-EDF (7th): there it classifies each epoch alone, while the five models above it other than '
     'dDTF-GL+ see sequences of epochs.')
para('body', 'The MI set is for motor imagery only. ', 'It is third on BCI-IV-2a (0.509, level with the first, EEGNet: p = 0.32). On PhysioNet-MI '
     'the shared set is ahead of it (0.620 vs. 0.604), and on the other five datasets it ranks 6th to 11th.')

para('h', 'Caveats')
para('body', 'Two test subjects on BCI-IV-2a. ', 'CBraMod\'s split leaves two test subjects, and the seeds vary only the classifier, so a tight seed '
     'spread says nothing about how the gain carries to other people; a leave-one-subject-out check over all nine subjects would.')
para('body', 'Possible eye movements in wava. ', 'Activity below ~4 Hz includes slow eye movements, PhysioNet-MI shows its target on the left or right '
     'of the screen, and the pipeline removes no EOG. wava on central channels only (around C3, Cz, C4) against frontal channels only would separate the two.')
para('body', 'Greedy steps near the noise. ', 'Steps of 0.01–0.016 on validation rest on one or two search seeds; their test effects point the same '
     'way, but the size of each step is uncertain.')
para('body', 'The chain was fixed. ', 'dDTF-GL+ tuned its chain per dataset, so part of the shortfall on STEW, Sleep-EDF and Mumtaz2016 may be the chain, '
     'not the features. On Sleep-EDF, κ recomputed from the committed predictions differs from the repository\'s summary in the fourth decimal (dDTF-GL '
     '0.5590 vs. 0.5595, dDTF-GL+ 0.7211 vs. 0.7207); the comparisons here use the recomputed values.')

para('h', 'Conclusion')
para('body', '', 'For motor imagery, what dDTF-GL lacked is the slow, cue-locked waveform: a wavelet block that keeps it, with left–right asymmetry and '
     'the time course of band power on top, brings the no-network pipeline to within 0.02 of EEGNet and CBraMod on both datasets.')
para('body', '', 'For the one-representation goal, wav+wava+asym+statt works on all seven datasets with one configuration: at or above the '
     'per-dataset-tuned dDTF-GL+ on four and within 0.02 on the other three. Of the four families asked for, wavelet features, band-power ratios and '
     'statistical features are in it; the coherence matrix and every dDTF block are not. Ranked with every model, it has the '
     'second-best mean rank over the seven datasets, after LaBraM-Base.')
blank()

# ---------------------------------------------------------------- IV
add(copy.deepcopy(T['rule'])); para('sec', 'IV. Plan for next week'); add(copy.deepcopy(T['rule']))
para('plan', '', 'Leave-one-subject-out on BCI-IV-2a for the motor imagery and shared sets, since the current split tests on two people.')
para('plan', '', 'The eye-movement control for wava: central channels only against frontal channels only.')
para('plan', '', 'The chain check for the shared set (DFT selection, AXB, LDA projections, deeper trees), set aside until a representation was chosen; '
     'and wav+wava+asym+statt+ddtf on Mumtaz2016, the one dataset where the dDTF maps led.')
para('plan', '', 'Bring the search into the repository as methods/ddtf-gl/experiments/feature-search, so the shared set can enter SUMMARY.md and the '
     'review paper\'s dDTF-GL+ rows.')

for e in out: sect.addprevious(e)
for b in list(body.iter(q('bookmarkStart'))) + list(body.iter(q('bookmarkEnd'))): b.getparent().remove(b)  # cloned prototypes repeat bookmark ids
xml = etree.tostring(doc.element).decode()
for rId, rel in list(doc.part.rels.items()):
    if rel.reltype.endswith('/image') and f'"{rId}"' not in xml:
        doc.part.drop_rel(rId)
doc.save(OUT)
print('saved', OUT)
