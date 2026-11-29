"""Loaded by Python at start-up when tools/folds/site is on PYTHONPATH: installs tools/folds/fold_shim.py if FOLD_DATASET is set
(LOSO / K-fold splits for the LMDB pipelines; see that file). Without FOLD_DATASET it does nothing."""
import os

if os.environ.get('FOLD_DATASET'):
    import sys
    _d = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, _d)
    import fold_shim  # noqa: F401
    sys.path.remove(_d)
