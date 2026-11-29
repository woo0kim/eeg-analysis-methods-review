"""Validation scores (search seeds, the screen's chain) and both search objectives for any representations.
  python fs_val.py wav+wava+rtime+asym wav+wava [--workers 3 --threads 3]
Runs only what is missing; writes results/val_extra.json."""
import argparse
from fs_common import canon, load, save
from fs_search import ALL, CHAIN0, execute, jobs_for, objective, ref_scores, score_table

ap = argparse.ArgumentParser()
ap.add_argument('reps', nargs='+')
ap.add_argument('--workers', type=int, default=3)
ap.add_argument('--threads', type=int, default=3)
a = ap.parse_args()
reps = [canon(r) for r in a.reps]
execute([j for r in reps for t in ALL for j in jobs_for(t, r, CHAIN0, 'none')], a.workers, a.threads)
tab, ref = score_table(reps, ALL), ref_scores()
out = load('val_extra.json', {})
for r in reps:
    out[r] = dict(per_target={t: tab[(r, t)] for t in ALL}, all=objective(r, 'all', tab, ref, ALL), mi=objective(r, 'mi', tab, ref, ALL))
    print(f'{r:24s} all {out[r]["all"]:.4f}  mi {out[r]["mi"]:.4f}  ' + '  '.join(f'{t} {v:.4f}' for t, v in out[r]['per_target'].items()), flush=True)
save('val_extra.json', out)
