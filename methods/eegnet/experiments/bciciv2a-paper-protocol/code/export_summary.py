"""results/results.json (analyze.py) -> results/summary.csv in the repository schema (docs/adding-an-experiment.md).
Paper values are read off the EEGNet paper's Fig. 3 (within-subject) and Fig. 5 (cross-subject); the paper gives no table."""
import csv
import json
import os
import sys

out = sys.argv[1]
rows = json.load(open(os.path.join(out, 'results.json')))
PROTO = {'within': 'within-subject, 4-fold blockwise, training session (288 trials)',
         'within-both': 'within-subject, 4-fold blockwise, both sessions (576 trials)',
         'cross': 'cross-subject, 5 train / 3 val subjects, test = held-out subject session E, 10 repeats x 9'}
SRC = {'within': 'Fig. 3 (read off)', 'within-both': 'Fig. 3 (read off)', 'cross': 'Fig. 5 (read off)'}
with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['method', 'dataset', 'protocol', 'setting', 'metric', 'paper_mean', 'paper_std', 'paper_source', 'ours_mean', 'ours_std',
                'n_runs', 'headline'])
    for r in rows:
        w.writerow(['EEGNet', 'BCI-IV-2a', PROTO[r['protocol']],
                    f"braindecode {r['variant']}, the EEGNet paper's protocol and training (128 Hz, 4-40 Hz, [0.5, 2.5] s, Adam, 500 epochs, lowest val loss)",
                    'accuracy', r['paper'], '', SRC[r['protocol']], round(r['accuracy'], 4), round(r['se'], 4), r['n_runs'],
                    int(r['variant'] == 'EEGNet-8,2' and r['protocol'] in ('within-both', 'cross'))])
print('wrote', os.path.join(out, 'summary.csv'))
