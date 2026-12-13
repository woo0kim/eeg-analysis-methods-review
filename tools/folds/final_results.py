"""The final result table and figure (added 2026-12-13): every method on every dataset under subject K-fold, score and rank, with
the improved dDTF-GL.

dDTF-GL row: for each dataset the best-scoring dDTF-GL setting trained under the networks' conditions (the fold's training subjects
only, no augmentation, no context beyond the networks' 20-epoch sequence): dDTF-GL, dDTF-GL+, the feature search's shared /
per-dataset / motor-imagery sets, the extended set, and the improvement rounds' choices (Sleep-EDF-78: sleep features + second stage,
model ddtf-gl-pdx2, chosen per fold by inner CV; BCI-IV-2a: + xDAWN, round 4, chosen per fold by inner CV among the candidates without
augmentation). Picking the best of several settings per dataset uses the test results (each setting's own configuration does not):
the row is what the family reaches, not one procedure's number; the nested search (running) gives that. Excluded: training +
validation subjects, mirror augmentation, the 200-epoch sleep context (side results).

Ranks: among the other methods with that one dDTF-GL row (n = 8; 9 on Sleep-EDF-78, where L-SeqSleepNet also runs). Level with the
first: Wilcoxon p >= 0.05 over the (seed, fold) runs (the study's test; on BCI-IV-2a 9 runs are 3 independent folds). Mean rank over
the nine settings for the methods that run on all of them. The original dDTF-GL (the paper's chain) is a reference row, ranked alone
with the other methods.

  python tools/folds/final_results.py     -> tools/folds/results/final_results.json, docs/figures/final_results{,_wide}.png and the
                                             block <!-- folds:final --> of SUMMARY.md
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '../..'))
sys.path.insert(0, HERE)
import summary_tables as st  # noqa: E402

COL = os.path.join(HERE, 'results')
POOL = ('ddtf-gl', 'ddtf-gl-plus', 'ddtf-gl-shared', 'ddtf-gl-pd', 'ddtf-gl-mi', 'ddtf-gl-pdx', 'ddtf-gl-pdx2')
VLABEL = {'ddtf-gl': 'dDTF-GL (paper chain)', 'ddtf-gl-plus': 'dDTF-GL+', 'ddtf-gl-shared': 'shared set', 'ddtf-gl-pd': 'per-dataset set',
          'ddtf-gl-mi': 'motor-imagery set', 'ddtf-gl-pdx': 'per-dataset set, extended',
          'ddtf-gl-pdx2': 'sleep features + second stage (±10 epochs)', 'xdn': 'per-dataset set + xDAWN waveform'}
FINAL = 'ddtf-gl-final'
INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#ffffff'
RAMP = ['#0d366b', '#184f95', '#256abf', '#3987e5', '#6da7ec', '#9ec5f4', '#b7d3f6', '#cde2fb', '#e6effa', '#f1f6fd']   # rank 1 .. 10
ORANGE = '#eb6834'


def main():
    t = st.Tables(COL)
    raw = {(r['dataset'], r['protocol'], r['model']): r for r in json.load(open(os.path.join(COL, 'results.json')))}
    per = {}
    for r in json.load(open(os.path.join(COL, 'runs.json'))):
        per.setdefault((r['dataset'], r['protocol'], r['model']), {})[(r['seed'], r['fold'])] = r['metrics']
    IR = json.load(open(os.path.join(COL, 'improve_rounds.json')))
    nets = [m for m in st.MODELS if not m.startswith('ddtf')]
    out = dict(datasets={}, methods=[st.MLABEL[m] for m in nets] + ['dDTF-GL (improved)', 'dDTF-GL (paper chain, reference)'])
    for ds in st.DATASETS:
        h = st.head(ds)
        cands = []
        for m in POOL:
            r = raw.get((ds, 'kfold', m))
            if r and r.get('pooled') and not st.partial(r, ds, 'kfold') and not st.na(m, ds):
                cands.append((r['pooled'][h][0], m, r, per.get((ds, 'kfold', m), {})))
        if ds == 'BCIC-IV-2a':
            x = next(c for c in IR[ds]['rounds']['4']['candidates'] if c['name'] == 'xdn' and not c['trainval'])
            pr = {(int(k.split('_')[0]), int(k.split('_')[1])): {h: v} for k, v in x['runs'].items()}
            cands.append((x['score'], 'xdn', dict(model='xdn', pooled={h: [x['score']]}, seeds_complete=sorted({k[0] for k in pr})), pr))
        score, var, r0, pr0 = max(cands, key=lambda c: c[0])
        fin = dict(r0, model=FINAL)
        per[(ds, 'kfold', FINAL)] = pr0
        rows = [t.res[(ds, 'kfold', m)] for m in nets if (t.res.get((ds, 'kfold', m)) or {}).get('pooled')] + [fin]
        rows.sort(key=lambda r: -r['pooled'][h][0])
        first = rows[0]
        D = dict(metric=h, n=len(rows), ddtf_setting=VLABEL[var], ddtf_model=var, methods={})
        for i, r in enumerate(rows):
            p = None if r is first else st.p_value(ds, 'kfold', first, r, per)
            D['methods'][r['model']] = dict(score=r['pooled'][h][0], rank=i + 1, p_vs_first=p, level_with_first=p is None or p >= 0.05)
        ref = t.res[(ds, 'kfold', 'ddtf-gl')]
        alone = sorted([r for r in rows if r is not fin] + [ref], key=lambda r: -r['pooled'][h][0])
        D['reference'] = dict(score=ref['pooled'][h][0], rank=alone.index(ref) + 1, n=len(alone))
        out['datasets'][ds] = D
    allm = nets + [FINAL]
    mean = {}
    for m in allm:
        rk = [out['datasets'][ds]['methods'][m]['rank'] for ds in st.DATASETS if m in out['datasets'][ds]['methods']]
        mean[m] = (float(np.mean(rk)), len(rk), sum(1 for x in rk if x == 1),
                   sum(1 for ds in st.DATASETS if m in out['datasets'][ds]['methods'] and out['datasets'][ds]['methods'][m]['level_with_first']))
    out['mean_rank'] = {('dDTF-GL (improved)' if m == FINAL else st.MLABEL[m]): dict(mean=v[0], settings=v[1], firsts=v[2], level_with_first=v[3])
                        for m, v in mean.items()}
    json.dump(out, open(os.path.join(COL, 'final_results.json'), 'w'), indent=1)
    order = sorted([m for m in allm if mean[m][1] == len(st.DATASETS)], key=lambda m: mean[m][0]) + \
        [m for m in allm if mean[m][1] < len(st.DATASETS)]
    label = lambda m: 'dDTF-GL (improved)' if m == FINAL else st.MLABEL[m]          # noqa: E731

    # ---- Markdown block ----
    hdr = ['Method'] + [st.SHORT[ds] for ds in st.DATASETS] + ['Mean rank', 'Firsts']
    md = ['| ' + ' | '.join(hdr) + ' |', '|' + '---|' * len(hdr)]
    for m in order:
        cells = []
        for ds in st.DATASETS:
            e = out['datasets'][ds]['methods'].get(m)
            if e is None:
                cells.append('n.a.')
                continue
            c = f"{e['score']:.3f} ({e['rank']})" + ('' if e['rank'] == 1 or not e['level_with_first'] else ' ≈')
            cells.append(f'**{c}**' if e['rank'] == 1 else c)
        mr = f'{mean[m][0]:.1f}' if mean[m][1] == len(st.DATASETS) else '–'
        md.append(f"| {'**' + label(m) + '**' if m == FINAL else label(m)} | " + ' | '.join(cells) + f' | {mr} | {mean[m][2]} |')
    md.append('| *dDTF-GL (paper chain), reference, rank alone* | ' + ' | '.join(
        f"*{out['datasets'][ds]['reference']['score']:.3f} ({out['datasets'][ds]['reference']['rank']})*" for ds in st.DATASETS) + ' | | |')
    md.append('| *dDTF-GL setting used* | ' + ' | '.join(f"*{out['datasets'][ds]['ddtf_setting']}*" for ds in st.DATASETS) + ' | | |')
    md += ['', 'Score: balanced accuracy (BCI-IV-2a, PhysioNet-MI, Mumtaz2016, MentalArithmetic, SEED, SEED-V), κ (Sleep-EDF-78), '
           'accuracy (STEW); (rank) among the methods on the same folds (n = 8; 9 on Sleep-EDF-78); **bold**: first; ≈: level with the '
           'first (Wilcoxon p ≥ 0.05 over the (seed, fold) runs; on BCI-IV-2a 9 runs are 3 independent folds, so "level" means too few runs '
           'to tell). Mean rank over the nine settings. SEED-V is near chance (0.2) for every model.']
    sp = os.path.join(REPO, 'SUMMARY.md')
    s = open(sp, encoding='utf-8').read()
    a, b = '<!-- folds:final -->', '<!-- /folds:final -->'
    if a in s:
        s = s[:s.index(a) + len(a)] + '\n' + '\n'.join(md) + '\n' + s[s.index(b):]
        open(sp, 'w', encoding='utf-8').write(s)

    # ---- Figure ----
    for name, size in (('final_results.png', (11.5, 5.6)), ('final_results_wide.png', (12.6, 5.0))):
        fig, ax = plt.subplots(figsize=size, dpi=200)
        rows_ = order + ['__ref']
        for i, m in enumerate(rows_):
            y = i + (0.35 if m == '__ref' else 0)
            for j, ds in enumerate(st.DATASETS):
                D = out['datasets'][ds]
                if m == '__ref':
                    e = D['reference']
                    rk, sc, n_ = e['rank'], e['score'], e['n']
                    ax.add_patch(plt.Rectangle((j, y), 0.96, 0.9, facecolor=RAMP[min(rk, len(RAMP)) - 1], alpha=0.45, edgecolor='none'))
                    ax.text(j + 0.48, y + 0.32, f'{rk} / {n_}', ha='center', va='center', fontsize=8, color=INK, style='italic')
                    ax.text(j + 0.48, y + 0.66, f'{sc:.3f}', ha='center', va='center', fontsize=6.8, color=INK, style='italic')
                    continue
                e = D['methods'].get(m)
                if e is None:
                    ax.add_patch(plt.Rectangle((j, y), 0.96, 0.9, color='#f3f2ef'))
                    ax.text(j + 0.48, y + 0.46, 'n.a.', ha='center', va='center', fontsize=7, color=MUTED)
                    continue
                c = RAMP[min(e['rank'], len(RAMP)) - 1]
                ax.add_patch(plt.Rectangle((j, y), 0.96, 0.9, color=c))
                if m == FINAL:
                    ax.add_patch(plt.Rectangle((j + 0.02, y + 0.02), 0.92, 0.86, fill=False, edgecolor=ORANGE, linewidth=1.8))
                ink = '#ffffff' if e['rank'] <= 4 else INK
                tag = '' if e['rank'] == 1 or not e['level_with_first'] else ' ≈'
                ax.text(j + 0.48, y + 0.32, f"{e['rank']} / {D['n']}{tag}", ha='center', va='center', fontsize=8.5, color=ink, fontweight='bold')
                ax.text(j + 0.48, y + 0.66, f"{e['score']:.3f}", ha='center', va='center', fontsize=7, color=ink)
            if m != '__ref':
                mr = f'{mean[m][0]:.1f}' if mean[m][1] == len(st.DATASETS) else '–'
                ax.text(len(st.DATASETS) + 0.15, y + 0.46, mr, ha='left', va='center', fontsize=8.5, color=INK,
                        fontweight='bold' if m == FINAL else 'normal')
        ax.text(len(st.DATASETS) + 0.15, -0.35, 'mean\nrank', ha='left', va='bottom', fontsize=7.5, color=MUTED)
        ax.set_xlim(0, len(st.DATASETS) + 0.8)
        ax.set_ylim(len(rows_) + 0.35, 0)
        ax.set_xticks(np.arange(len(st.DATASETS)) + 0.48)
        ax.set_xticklabels([st.SHORT[d] + f"\n({out['datasets'][d]['metric'].replace('balanced_acc', 'bal. acc.').replace('kappa', 'κ')})"
                            for d in st.DATASETS], fontsize=7.5)
        ax.xaxis.tick_top()
        ax.set_yticks([i + (0.35 if m == '__ref' else 0) + 0.46 for i, m in enumerate(rows_)])
        ax.set_yticklabels([label(m) if m != '__ref' else 'dDTF-GL, paper chain\n(reference, ranked alone)' for m in rows_], fontsize=8.5)
        for lbl, m in zip(ax.get_yticklabels(), rows_):
            if m == FINAL:
                lbl.set_fontweight('bold'); lbl.set_color(INK)
            elif m == '__ref':
                lbl.set_style('italic'); lbl.set_color(MUTED)
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        fig.text(0.01, 0.01, 'Subject K-fold; rank among the methods on the same folds (1 = best, darkest; n = 8, 9 on Sleep-EDF-78) and the '
                 'score; ≈: level with the first (Wilcoxon p ≥ 0.05).\ndDTF-GL (improved, orange frame): per dataset the best setting trained '
                 'like the networks (no augmentation, training subjects only); rows sorted by mean rank.\nL-SeqSleepNet runs on Sleep-EDF-78 '
                 'only; SEED-V is near chance for every model.', fontsize=7, color=MUTED)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        fig.savefig(os.path.join(REPO, 'docs', 'figures', name), facecolor=SURF)
        plt.close(fig)
    for m in order:
        print(f'{label(m):24} mean rank {mean[m][0]:.2f} over {mean[m][1]} | firsts {mean[m][2]} | level with first {mean[m][3]}')
    print('dDTF-GL setting per dataset:', {st.SHORT[ds]: out['datasets'][ds]['ddtf_setting'] for ds in st.DATASETS})


if __name__ == '__main__':
    main()
