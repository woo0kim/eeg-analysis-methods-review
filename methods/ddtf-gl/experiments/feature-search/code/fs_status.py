"""Finished runs of the feature search: target, blocks, seconds, input features, validation and test kappa."""
import glob, json, sys
from fs_common import RUNS
part = sys.argv[1] if len(sys.argv) > 1 else 'search'
for f in sorted(glob.glob(f'{RUNS}/*/{part}/*/metrics.json')):
    m = json.load(open(f))
    print('{:17s} {:28s} {:6s} f{} s{} {:6.0f} s  in {:6d}  val k {:.4f}  test k {:.4f}'.format(
        m['target'], m['feat'], m['norm'], m['fold'], m['seed'], m['seconds']['run'], m['n_features']['input'], m['val']['kappa'], m['test']['kappa']))
