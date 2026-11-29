"""The 2026-11-29 dDTF-GL feature-search deck (docs/reports/ddtf-gl/2026-11-29_ddtf-gl_weekly-slides.pptx), built on the
2026-11-20 review-paper deck as the formatting template. Every number comes from ../../results (report.json,
baselines.json, ranking.json), the figures from ../../results/figures (fs_figs.py).
  usage: python make_deck.py docs/reports/review-paper/2026-11-20_review-paper_weekly-slides.pptx <out.pptx>
"""
import copy, json, os, sys
from xml.sax.saxutils import escape
from lxml import etree
from pptx import Presentation
from pptx.util import Emu, Inches

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, '../../results'))
TEMPLATE, OUT = sys.argv[1], sys.argv[2]
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
NS = {'a': A, 'p': P, 'r': R}
EMU = 914400

rep = json.load(open(f'{RES}/report.json'))
base = json.load(open(f'{RES}/baselines.json'))
RK = json.load(open(f'{RES}/ranking.json'))


def m(label, t): return rep[label]['targets'][t]


prs = Presentation(TEMPLATE)
S = list(prs.slides)  # template slides 1..11 -> S[0..10]


def shape(slide, name):
    for sh in slide.shapes:
        if sh.name == name: return sh
    raise KeyError(name)


def set_runs(sh, *texts):
    """Keep the shape's first paragraph formatting; put texts into its runs in order (extra runs removed)."""
    p = sh._element.find('.//a:p', NS)
    runs = p.findall('a:r', NS)
    for r, t in zip(runs, texts): r.find('a:t', NS).text = t
    for r in runs[len(texts):]: p.remove(r)


def set_paras(sh, items):
    """items: list of (bold lead, rest) -> one paragraph each, styled as the shape's first paragraph."""
    body = sh._element.find('.//p:txBody', NS)
    ps = body.findall('a:p', NS)
    proto = ps[0]
    for p in ps: body.remove(p)
    for lead, rest in items:
        p = copy.deepcopy(proto)
        runs = p.findall('a:r', NS)
        if len(runs) == 1:  # plain paragraph prototype: clone the run for a bold lead
            r2 = copy.deepcopy(runs[0]); p.append(r2); runs = [runs[0], r2]
        for r in runs[2:]: p.remove(r)
        runs[0].find('a:rPr', NS).set('b', '1'); runs[1].find('a:rPr', NS).set('b', '0')
        runs[0].find('a:t', NS).text = lead
        runs[1].find('a:t', NS).text = rest
        if not lead: p.remove(runs[0])
        body.append(p)


def cell_xml(text, header, bold, align, sz):
    fill = '3F3F3F' if header else 'FFFFFF'
    col = 'FFFFFF' if header else '0B0B0B'
    return (f'<a:tc><a:txBody><a:bodyPr wrap="square"/><a:lstStyle/><a:p><a:pPr algn="{align}"/>'
            f'<a:r><a:rPr lang="en-US" sz="{sz}" b="{1 if (header or bold) else 0}" dirty="0"><a:solidFill><a:srgbClr val="{col}"/></a:solidFill>'
            f'<a:latin typeface="Arial"/><a:cs typeface="Arial"/></a:rPr><a:t>{escape(text)}</a:t></a:r></a:p></a:txBody>'
            f'<a:tcPr marL="45720" marR="45720" marT="18288" marB="18288" anchor="ctr"><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill></a:tcPr></a:tc>')


def set_table(sh, x, y, widths, rows, row_h, sz=900, bold_cells=(), align=None):
    """rows[0] = header. widths in inches. bold_cells: set of (r, c); column 0 is bold in the body like the template."""
    ws = [int(w * EMU) for w in widths]
    align = align or ['l'] + ['ctr'] * (len(widths) - 1)
    trs = []
    for i, row in enumerate(rows):
        cells = ''.join(cell_xml(txt, i == 0, (c == 0) or ((i, c) in bold_cells), 'ctr' if i == 0 else align[c], sz) for c, txt in enumerate(row))
        trs.append(f'<a:tr h="{int(row_h * EMU)}">{cells}</a:tr>')
    grid = ''.join('<a:gridCol w="%d"/>' % w for w in ws)
    tbl = (f'<a:tbl xmlns:a="{A}"><a:tblPr firstRow="1" bandRow="1"><a:tableStyleId>{{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}}</a:tableStyleId></a:tblPr>'
           f'<a:tblGrid>{grid}</a:tblGrid>{"".join(trs)}</a:tbl>')
    gd = sh._element.find('.//a:graphicData', NS)
    gd.remove(gd.find('a:tbl', NS)); gd.append(etree.fromstring(tbl))
    sh.left, sh.top, sh.width, sh.height = Inches(x), Inches(y), Emu(sum(ws)), Inches(row_h * len(rows))


def place_box(sh, x, y, w, h):
    sh.left, sh.top, sh.width, sh.height = Inches(x), Inches(y), Inches(w), Inches(h)


def content(slide, title, subtitle, header, findings, takeaway, hname='Header 4', fname='Findings 5', tname='Takeaway 6'):
    set_runs(shape(slide, 'Title 1'), title)
    set_runs(shape(slide, 'Subtitle 2'), subtitle)
    set_runs(shape(slide, hname), header)
    set_paras(shape(slide, fname), findings)
    set_runs(shape(slide, tname), 'Takeaway: ', takeaway)


def swap_picture(slide, pic_name, path, descr):
    pic = shape(slide, pic_name)
    _, rId = slide.part.get_or_add_image_part(path)
    pic._element.find('.//a:blip', NS).set(f'{{{R}}}embed', rId)
    pic._element.find('.//p:cNvPr', NS).set('descr', descr)
    return pic


def fit_picture(pic, frame, path, x, y, w, h, pad=0.1):
    """Frame at (x, y, w, h) inches; picture inside it, aspect kept, centred."""
    from PIL import Image
    iw, ih = Image.open(path).size
    place_box(frame, x, y, w, h)
    aw, ah = w - 2 * pad, h - 2 * pad
    s = min(aw / iw, ah / ih)
    pw, ph = iw * s, ih * s
    place_box(pic, x + pad + (aw - pw) / 2, y + pad + (ah - ph) / 2, pw, ph)


def clone_slide(src):
    new = prs.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes): shp._element.getparent().remove(shp._element)
    tree = new.shapes._spTree
    for el in src.shapes._spTree:
        if etree.QName(el).localname in ('sp', 'pic', 'graphicFrame', 'grpSp', 'cxnSp'): tree.append(copy.deepcopy(el))
    return new


def f3(v): return f'{v:.3f}'


# ---------------------------------------------------------------- slide 1: title
s = S[0]
set_runs(shape(s, 'Google Shape;67;p2'), 'Weekly Meeting: dDTF-GL — Feature Search for Motor Imagery and One Shared Representation')
notes = s.notes_slide.notes_text_frame
notes.paragraphs[0].runs[0].text = ('dDTF-GL feature search: ten new feature blocks (wavelet, band-power ratio, statistical, coherence) chosen on '
                                    'validation data only; a motor imagery set and one representation shared by seven datasets; seeds 0–4 on the test subjects.')

# ---------------------------------------------------------------- slide 2: what I ran
s = S[1]
content(s, 'dDTF-GL Feature Search: What I Ran',
        'Goal: lift dDTF-GL and dDTF-GL+ on motor imagery, ideally with one representation that works on at least three datasets',
        'What I found',
        [('Motor imagery: ', 'wava+rtime+asym lifts dDTF-GL+ from 0.335 to 0.509 on BCI-IV-2a and from 0.490 to 0.604 on PhysioNet-MI, within 0.02 of EEGNet and CBraMod.'),
         ('The slow waveform does it: ', 'the wavelet approximation below ~4 Hz, locked to the cue, leads on both datasets; band power adds on top of it (left–right asymmetry, change within the trial) but carries little alone.'),
         ('One shared set: ', 'wav+wava+asym+statt, chosen on all seven targets: ahead of dDTF-GL+ on both motor imagery datasets, level on MentalArithmetic and SEED, less than 0.02 behind on the other three, with one configuration instead of seven.'),
         ('Families: ', 'wavelet, band-power ratio and statistical blocks were selected; coherence and every dDTF block never were.')],
        'one fixed set beats dDTF-GL on 6 of 7 datasets and matches or beats dDTF-GL+ on 4; for motor imagery alone, a three-block set reaches network level.')
set_table(shape(s, 'Table 3'), 0.45, 1.42, [1.75, 4.05, 0.8],
          [['Experiment', 'Data and protocol', 'Runs'],
           ['Feature blocks', '10 new blocks in 4 families next to dDTF-GL+\'s 4, on every window of 7 shared pipelines', '—'],
           ['Block screen', 'every block alone on every target; validation subjects, search seeds', '210'],
           ['Two greedy searches', 'motor imagery: mean κ of BCI-IV-2a and PhysioNet-MI, stop below +0.005; all 7 targets: mean share of the best block, stop below +0.01', '616'],
           ['Final runs', '6 selected sets, seeds 0–4, test subjects, scored by each pipeline\'s collector', '270']],
          0.52, align=['l', 'l', 'ctr'])

# ---------------------------------------------------------------- slide 3: features
s = S[2]
content(s, 'Ten New Feature Blocks in the Four Families Asked For',
        'C = channels, S = whole seconds per window, L = wavelet levels, P = mirror channel pairs; bands 1–3, 4–7, 8–13, 14–30, 31–50 Hz',
        'Why these',
        [('Wavelet: ', 'wava keeps the slow, cue-locked waveform that band power throws away, the motor imagery finding of the 2026-11-25 test.'),
         ('Band-power ratios: ', 'asym is the lateralised mu/beta desynchronisation; rtime is the change of power within the trial.'),
         ('Statistical: ', 'variance, Hjorth parameters and shape statistics, per window (stat) and per second (statt).'),
         ('Coherence: ', 'pairwise synchrony per band; icoh ignores zero-lag volume conduction.'),
         ('Left out where impossible: ', 'per-second blocks on SEED\'s 1-s windows, mirror pairs on Sleep-EDF\'s two bipolar channels.')],
        'every block is computed once per dataset and combined freely; the rest of dDTF-GL\'s chain is unchanged.')
FEAT = [['Family', 'Block', 'What it measures', 'BCI-IV-2a'],
        ['Existing', 'ddtf', 'dDTF connectivity maps, 5 bands (5·C²)', '2,205'],
        ['Existing', 'graph', 'out-, in-, net and self-flow of the maps (20·C)', '420'],
        ['Existing', 'spec', 'log + relative band power, whole window (10·C)', '210'],
        ['Existing', 'spect', 'log band power per 1-s segment (5·C·S)', '420'],
        ['Wavelet', 'wav', 'db4 DWT to ~4 Hz: log energy, relative energy, kurtosis per sub-band', '378'],
        ['Wavelet', 'wavt', 'sub-band energy in each 1-s part', '504'],
        ['Wavelet', 'wava', 'approximation coefficients: the slow waveform below ~4 Hz', '525'],
        ['Ratio', 'ratio', 'log ratio of every pair of bands (e.g. θ/β), whole window', '210'],
        ['Ratio', 'rtime', 'each second\'s band power over the window\'s', '420'],
        ['Ratio', 'asym', 'left over right band power of mirror pairs (C3/C4 …)', '200'],
        ['Statistical', 'stat', 'log variance, skewness, kurtosis, Hjorth, line length, zero crossings, peak-to-peak', '168'],
        ['Statistical', 'statt', 'log variance and Hjorth parameters per 1-s segment', '252'],
        ['Coherence', 'coh', 'magnitude-squared coherence, every pair and band', '1,050'],
        ['Coherence', 'icoh', 'imaginary coherency, every pair and band', '1,050']]
set_table(shape(s, 'Table 3'), 0.35, 1.05, [0.95, 0.6, 4.55, 0.85], FEAT, 0.31, sz=800,
          bold_cells={(i, 1) for i in (5, 7, 10, 12)}, align=['l', 'l', 'l', 'ctr'])
place_box(shape(s, 'Header 4'), 7.65, 1.05, 5.23, 0.30)
place_box(shape(s, 'Findings 5'), 7.65, 1.45, 5.23, 4.70)

# ---------------------------------------------------------------- slide 4: protocol
s = S[3]
content(s, 'Protocol: Search on Validation Subjects, Test Once',
        'Same windows, subject splits and metrics as dDTF-GL, dDTF-GL+ and the networks; only the feature blocks change',
        'The search',
        [('Chain fixed: ', 'standardise, all features (no DFT, no AXB), LNT projections, XGBoost depth 3, 500 trees, learning rate 0.1.'),
         ('1. Screen: ', 'every block alone on every target.'),
         ('2. Greedy, motor imagery: ', 'add the block that raises the mean κ of BCI-IV-2a and PhysioNet-MI most; stop below +0.005.'),
         ('3. Greedy, all targets: ', 'objective = mean over 7 targets of (score − chance) / (best single block − chance); stop below +0.01.'),
         ('4. Test once: ', 'selected sets on seeds 0–4; Welch p over seeds against dDTF-GL+.'),
         ('Isolation: ', 'code and outputs in ~/gl-feature-search on mcl-server; the repository\'s gl_plus.fit_predict used unchanged from a snapshot.')],
        'no test subject enters any choice: 826 validation runs choose, 270 test runs report.')
set_table(shape(s, 'Table 3'), 0.35, 1.42, [1.45, 2.2, 1.25, 0.75, 1.35],
          [['Target', 'Split', 'Selection (validation)', 'Search seeds', 'Reported (test)'],
           ['BCI-IV-2a', 'CBraMod\'s 5 / 2 / 2 subjects', 'κ', '0, 1', 'balanced acc.'],
           ['PhysioNet-MI', 'CBraMod\'s 70 / 19 / 20 subjects', 'κ', '0', 'balanced acc.'],
           ['Mumtaz2016', 'CBraMod\'s subject split', 'AUROC', '0', 'balanced acc.'],
           ['MentalArithmetic', 'CBraMod\'s subject split', 'AUROC', '0, 1', 'balanced acc.'],
           ['STEW rest vs. task', '7-fold GroupKFold, validation = next fold', 'κ, pooled', '0', 'accuracy, pooled'],
           ['Sleep-EDF-78', '62 / 8 / 8 subjects', 'κ', '0', 'κ'],
           ['SEED', 'subject split; search trains on every 4th window', 'κ', '0', 'balanced acc.']],
          0.45, sz=800)
place_box(shape(s, 'Header 4'), 7.65, 1.05, 5.23, 0.30)
place_box(shape(s, 'Findings 5'), 7.65, 1.45, 5.23, 4.70)

# ---------------------------------------------------------------- slide 6 (template): MI validation
s = S[5]
content(s, 'Motor Imagery: the Slow Waveform Leads, Band Power Adds to It',
        'Validation κ (BCI-IV-2a: seeds 0–1; PhysioNet-MI: seed 0); greedy forward selection on the mean of the two',
        'Patterns',
        [('wava alone leads: ', 'κ 0.334 and 0.375; no other block passes 0.21 on either dataset.'),
         ('Then asym, then rtime: ', 'the left–right mu/beta asymmetry (+0.013), then how power changes second by second after the cue (+0.016): 620 features for +0.029 κ.'),
         ('Stopped at step 3: ', 'graph helped PhysioNet-MI (+0.013) and hurt BCI-IV-2a (−0.021).'),
         ('Band power is not what hurts motor imagery: ', 'alone it carries little across subjects; in these two forms it adds to the waveform.')],
        'for motor imagery, the waveform first, then the lateralisation and time course of band power.')
set_table(shape(s, 'Table 3'), 0.45, 1.42, [0.55, 2.15, 1.1, 1.15, 1.0, 0.95],
          [['Step', 'Representation', 'BCI-IV-2a κ', 'PhysioNet-MI κ', 'Mean κ', 'Change'],
           ['0', 'wava', '0.334', '0.375', '0.354', '—'],
           ['1', '+ asym', '0.357', '0.377', '0.367', '+0.013'],
           ['2', '+ rtime', '0.372', '0.394', '0.383', '+0.016'],
           ['3', '+ graph (not kept)', '0.351', '0.407', '0.379', '−0.004'],
           ['', 'best other block alone', '< 0.21', '< 0.21', '', '']],
          0.45, align=['ctr', 'l', 'ctr', 'ctr', 'ctr', 'ctr'])

# ---------------------------------------------------------------- slide 7 (template): MI test
s = S[6]
def ms(label, t):
    v = m(label, t); return f"{v['mean']:.3f} ± {v['sd']:.3f}"
def bs(key, t):
    v = base[t][key]; return f"{v['mean']:.3f} ± {v['sd']:.3f}"
content(s, 'Motor Imagery on Test: Within 0.02 of the Best Networks',
        'Balanced accuracy on the test subjects, mean ± SD over seeds 0–4; Welch p against dDTF-GL+',
        'Findings',
        [('+0.174 and +0.113 over dDTF-GL+ (p < 0.001): ', 'the gap to the best network shrinks from 0.194 and 0.136 to 0.020 and 0.023.'),
         ('Band power matters more on test: ', 'on BCI-IV-2a asym and rtime add 0.119 on test against about 0.02 on validation; there are only two test subjects.'),
         ('Narrow: ', 'the same set loses 0.04–0.20 on every other dataset, so it is a motor imagery set, not the shared one.'),
         ('Seeds vary only the classifier: ', 'the p-values rule out training noise, not a different pair of test subjects.')],
        'with the waveform block, a no-network pipeline reaches network level on motor imagery.',
        fname='Findings 5', tname='Takeaway 6')
set_table(shape(s, 'Table 3'), 0.35, 1.42, [2.75, 1.85, 1.85],
          [['Representation', 'BCI-IV-2a', 'PhysioNet-MI'],
           ['dDTF-GL (the paper\'s chain)', bs('ddtf-gl', 'BCIC-IV-2a'), bs('ddtf-gl', 'PhysioNet-MI')],
           ['dDTF-GL+ (tuned per dataset)', bs('ddtf-gl-plus', 'BCIC-IV-2a'), bs('ddtf-gl-plus', 'PhysioNet-MI')],
           ['wava', ms('mi_wava', 'BCIC-IV-2a'), ms('mi_wava', 'PhysioNet-MI')],
           ['wava+rtime+asym (MI set)', ms('mi_greedy', 'BCIC-IV-2a'), ms('mi_greedy', 'PhysioNet-MI')],
           ['wav+wava+asym+statt (shared set)', ms('univ_greedy3', 'BCIC-IV-2a'), ms('univ_greedy3', 'PhysioNet-MI')],
           ['Best network', 'EEGNet 0.529', 'CBraMod 0.627']],
          0.48, bold_cells={(4, 1), (4, 2)})
place_box(shape(s, 'Header 4'), 7.25, 1.05, 5.63, 0.30)
place_box(shape(s, 'Findings 5'), 7.25, 1.45, 5.63, 4.70)

# ---------------------------------------------------------------- slide 9 (template): screen figure
s = S[8]
content(s, 'Across Datasets: No Block Leads Everywhere',
        'Validation score of each block alone as a share of the best block on that dataset, (score − chance) / (best − chance); bold: the shared set\'s blocks',
        'Reading the grid',
        [('wav is the broadest: ', 'best on MentalArithmetic and Sleep-EDF, at least 0.86 of the best on five of seven, short only on motor imagery.'),
         ('wava is its mirror image: ', 'best on both motor imagery datasets, 0.23–0.68 on MentalArithmetic, STEW, Sleep-EDF and SEED.'),
         ('Leaders elsewhere: ', 'coh on STEW, stat on SEED; Mumtaz2016 saturates (8 blocks at AUROC 1.0).'),
         ('The dDTF maps: ', '11th of 14 by mean share.')],
        'no single block serves all seven datasets, so a shared set has to combine blocks.',
        hname='Header 5', fname='Findings 6', tname='Takeaway 7')
fig = f'{RES}/figures/fig_screen_slide.png'
pic = swap_picture(s, 'Picture 4', fig, 'fig_screen_slide.png')
fit_picture(pic, shape(s, 'Frame 3'), fig, 0.45, 1.05, 8.40, 4.80)

# ---------------------------------------------------------------- new: all-target greedy (clone of slide 2's frame)
g = clone_slide(S[1])
content(g, 'One Shared Set: Greedy Search Over All Seven Datasets',
        'Objective: mean over 7 targets of the set\'s share of the best single block (validation); a block is kept only if it adds at least 0.01',
        'What each step did',
        [('wava brings motor imagery in, ', 'asym mostly lifts STEW and SEED, statt lifts STEW again (κ 0.621 → 0.647) and BCI-IV-2a.'),
         ('Not the union: ', 'adding rtime, the motor imagery set\'s block, scored 0.983 at step 3, below step 2\'s 0.987.'),
         ('Step 4 found nothing: ', 'every fifth block lowered the objective (the best, stat, to 0.995).'),
         ('Never chosen: ', 'coh and graph (the dDTF flow summaries) at any step; the dDTF maps ranked 11th of 14 in the screen.')],
        'the search settles on wav+wava+asym+statt: 1,355 features on BCI-IV-2a, against 2,205 for the dDTF maps alone.')
set_table(shape(g, 'Table 3'), 0.45, 1.42, [0.55, 2.35, 1.15, 0.9, 1.85],
          [['Step', 'Set', 'Mean share', 'Change', 'Runner-up'],
           ['0', 'wav', '0.803', '—', 'stat 0.728'],
           ['1', '+ wava', '0.957', '+0.154', '+ asym 0.838'],
           ['2', '+ asym', '0.987', '+0.030', '+ statt 0.973'],
           ['3', '+ statt', '0.998', '+0.011', '+ wavt 0.988'],
           ['4', '+ stat (not kept)', '0.995', '−0.003', '+ wavt 0.995']],
          0.5, align=['ctr', 'l', 'ctr', 'ctr', 'l'])

# ---------------------------------------------------------------- slide 5 (template): test figure
s = S[4]
content(s, 'The Shared Set on Test: Ahead on Motor Imagery, Within 0.02 Elsewhere',
        'dDTF-GL → dDTF-GL+ → one shared set, against the best other model in each pipeline; subject-independent test sets, seeds 0–4',
        'Findings',
        [('vs. dDTF-GL: ', 'ahead on 6 of 7 (all but Mumtaz2016).'),
         ('vs. dDTF-GL+: ', '+0.039 on BCI-IV-2a and +0.130 on PhysioNet-MI (p < 0.001); level on MentalArithmetic (p = 0.12) and SEED; 0.004–0.018 behind on STEW, Sleep-EDF and Mumtaz2016.'),
         ('vs. the networks: ', 'above ATCNet on MentalArithmetic; within 0.01 of CBraMod (PhysioNet-MI) and LaBraM-Base (STEW).'),
         ('statt earns its place: ', '+0.004 to +0.017 over wav+wava+asym on four datasets (p ≤ 0.025), level on the other three.')],
        'one fixed representation replaces seven tuned configurations at a cost under 0.02 on three datasets.',
        hname='Header 5', fname='Findings 6', tname='Takeaway 7')
fig = f'{RES}/figures/fig_test_slide.png'
pic = swap_picture(s, 'Picture 4', fig, 'fig_test_slide.png')
fit_picture(pic, shape(s, 'Frame 3'), fig, 0.45, 1.05, 8.40, 4.10)

# ---------------------------------------------------------------- new: rank grid (clone of the screen-figure slide's frame)
MR = {d['model']: d['mean_rank'] for d in RK['mean_rank']}
gr = clone_slide(S[8])
content(gr, 'Results by Method, Updated: Ranks With the New Settings',
        'Rank by mean in each shared pipeline (1 = best of n); the 11/20 grid with the two new dDTF-GL settings added; n.r. = not run in the search',
        'Reading the grid',
        [('Shared set: ', 'top three on PhysioNet-MI, MentalArithmetic (1st), STEW 2-class and SEED; 7th–8th on BCI-IV-2a and Sleep-EDF.'),
         ('MI set: ', '3rd on BCI-IV-2a and 5th on PhysioNet-MI; 6th–11th elsewhere.'),
         ('Mean rank over the seven settings both ran: ', f"LaBraM-Base {MR['LaBraM-Base']:.1f}, shared set {MR['Shared set']:.1f}, then CBraMod, ATCNet and dDTF-GL+ {MR['CBraMod']:.1f}."),
         ('Same order as 11/20 ', 'for every other model; the new rows only push some of them down.')],
        'one fixed dDTF-GL setting ranks second overall by mean, after LaBraM-Base.',
        hname='Header 5', fname='Findings 6', tname='Takeaway 7')
fig = f'{RES}/figures/fig_ranks_slide.png'
pic = swap_picture(gr, 'Picture 4', fig, 'fig_ranks_slide.png')
fit_picture(pic, shape(gr, 'Frame 3'), fig, 0.45, 1.05, 8.40, 5.10)

# ---------------------------------------------------------------- slide 10: conclusion
s = S[9]
set_runs(shape(s, 'Title 1'), 'Conclusion and Next Steps')
set_runs(shape(s, 'Subtitle 2'), 'Ten new feature blocks, two greedy searches on validation data, six sets tested on seeds 0–4')
set_runs(shape(s, 'Header 3'), 'Conclusion')
set_paras(shape(s, 'Findings 4'),
          [('Motor imagery: ', 'the slow, cue-locked waveform (wava) is what dDTF-GL lacked; with asym and rtime it reaches 0.509 and 0.604, within 0.02 of the networks.'),
           ('One representation: ', 'wav+wava+asym+statt works on all seven datasets (three were asked): at or above dDTF-GL+ on four, within 0.02 on three, with one configuration; second-best mean rank of all models, after LaBraM-Base.'),
           ('dDTF: ', 'no dDTF block survives either search, and coherence is never selected.'),
           ('Hold loosely: ', 'BCI-IV-2a has two test subjects, and slow eye movements are not yet ruled out in wava.')])
set_runs(shape(s, 'Header 5'), 'Next week')
set_paras(shape(s, 'Findings 6'),
          [('', 'Leave-one-subject-out on BCI-IV-2a for both sets (the current split tests on two people).'),
           ('', 'Eye-movement control: wava on central channels only (C3, Cz, C4) against frontal channels only.'),
           ('', 'Chain check for the shared set: DFT selection, AXB, LDA projections, deeper trees.'),
           ('', 'wav+wava+asym+statt+ddtf on Mumtaz2016, the one dataset where the dDTF maps led.')])
set_runs(shape(s, 'Takeaway 7'), 'Takeaway: ', 'a wavelet-based representation lifts dDTF-GL on six of seven datasets and closes most of the motor imagery gap, without the dDTF maps.')

# ---------------------------------------------------------------- order: drop template slide 8, put the clone before the test figure
sld = prs.slides._sldIdLst
ids = list(sld)
order = [0, 1, 2, 3, 5, 6, 8, 11, 4, 12, 9, 10]   # 11 = greedy clone, 12 = rank-grid clone
drop = ids[7]
prs.part.drop_rel(drop.get(f'{{{R}}}id'))
for el in ids: sld.remove(el)
for i in order: sld.append(ids[i])
prs.save(OUT)
print('saved', OUT, len(prs.slides._sldIdLst), 'slides')
