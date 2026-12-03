#!/bin/bash
# The dDTF-GL feature search. Code: this folder (fs_*.py) on top of methods/ddtf-gl/code (gl_plus.py, protocols.py, run_gl.py,
# datasets.py, spectral.py), which it imports and does not change.
#
#   code/reproduce.sh collect   every result in results/ recomputed from logs/ and the pipeline experiments' committed dDTF-GL /
#                               dDTF-GL+ runs (numpy, scipy, scikit-learn; no data): results_rerun/, compared with results/; then the
#                               rank grids (results/ranking*.{json,txt}, from tools/compare_*.py) and the figures of the 2026-11-29
#                               and 2026-11-30 reports (results/figures/, matplotlib); then the subject K-fold ranking of the new settings
#                               with every model's exported subject-cv runs (results/cv.{json,txt}; tools/folds/collect.py, summary_tables.py)
#   code/reproduce.sh report    the 2026-11-29 report and deck (built on the 2026-11-20 review-paper ones) and the 2026-11-30 report
#                               and deck (built on the 2026-11-29 ones) from results/ (python-docx, python-pptx); written to
#                               results_rerun/ to compare with docs/reports/ddtf-gl
#   code/reproduce.sh train     the new feature blocks, the screen, both greedy searches and the final runs (CPU; needs the dDTF /
#                               spec / spect caches of the feature-tuning experiment in $GL_WORK, the datasets and the ddtf-gl
#                               environment); writes $FS_WORK (features 15 GB, runs, results), then copy $FS_WORK/runs/* into logs/
set -e
EXP=$(cd "$(dirname "$0")/.." && pwd)
C=$EXP/code
PY=${PYTHON:-python}
case "$1" in
  collect)
    "$PY" "$C/fs_collect.py" "$EXP/results_rerun"
    diff "$EXP/results_rerun/results.txt" "$EXP/results/results.txt" && echo "results.txt reproduced"
    "$PY" "$C/fs_rank.py" > /dev/null && "$PY" "$C/fs_rank.py" --perds > /dev/null && echo "results/ranking*.json, ranking*.txt written"
    "$PY" "$C/fs_figs.py"
    "$PY" "$C/fs_cv_report.py" > /dev/null && echo "results/cv.json, cv.txt written" ;;
  report)
    T=$EXP/../../../../docs/reports/review-paper/2026-11-20_review-paper_weekly; mkdir -p "$EXP/results_rerun"
    "$PY" "$C/report/make_report.py" "$T-report.docx" "$EXP/results_rerun/2026-11-29_ddtf-gl_weekly-report.docx"
    "$PY" "$C/report/make_deck.py" "$T-slides.pptx" "$EXP/results_rerun/2026-11-29_ddtf-gl_weekly-slides.pptx"
    T=$EXP/../../../../docs/reports/ddtf-gl/2026-11-29_ddtf-gl_weekly
    "$PY" "$C/report/make_report_perds.py" "$T-report.docx" "$EXP/results_rerun/2026-11-30_ddtf-gl_weekly-report.docx" 11/30/2026
    "$PY" "$C/report/make_deck_perds.py" "$T-slides.pptx" "$EXP/results_rerun/2026-11-30_ddtf-gl_weekly-slides.pptx" ;;
  train)
    export FS_WORK=${FS_WORK:-~/gl-feature-search} GL_WORK=${GL_WORK:-~/repro-gl} PYTHONDONTWRITEBYTECODE=1
    W="--workers 3 --threads 3"
    # 1. the ten new blocks for every dataset, then every block alone on every target (validation only)
    for d in BCIC-IV-2a PhysioNet-MI Mumtaz2016 MentalArithmetic STEW SleepEDF SEED; do "$PY" "$C/fs_features.py" $d --workers 12; done
    "$PY" "$C/fs_search.py" screen --workers 5 --threads 3
    # 2. greedy forward selection: motor imagery (all 14 blocks), then all seven targets (the blocks that lead or come close somewhere)
    "$PY" "$C/fs_search.py" greedy --objective mi --min-gain 0.005 --workers 6 --threads 3
    "$PY" "$C/fs_search.py" greedy --objective all --min-gain 0.01 --pool wav,wava,wavt,spec,spect,stat,statt,coh,graph,asym,rtime --workers 6 --threads 3
    # 3. final runs, seeds 0-4, scored on the test subjects
    MI=BCIC-IV-2a,PhysioNet-MI
    "$PY" "$C/fs_search.py" final --label mi_wava --feat wava --targets $MI $W
    "$PY" "$C/fs_search.py" final --label mi_greedy --feat wava+rtime+asym --targets $MI $W
    "$PY" "$C/fs_search.py" final --label mi_greedy_rest --feat wava+rtime+asym --targets Mumtaz2016,MentalArithmetic,STEW-rest,SleepEDF,SEED $W
    "$PY" "$C/fs_search.py" final --label univ_wav_wava --feat wav+wava $W
    # 4. validation of the union of the shared and motor-imagery sets (it scored below wav+wava+asym+statt, so it has no final runs)
    "$PY" "$C/fs_val.py" wav+wava+rtime+asym wav+wava wava+rtime+asym $W
    "$PY" "$C/fs_search.py" final --label univ_greedy2 --feat wav+wava+asym $W
    "$PY" "$C/fs_search.py" final --label univ_greedy3 --feat wav+wava+asym+statt $W
    # dDTF-GL / dDTF-GL+ rows from the committed runs, then the test report
    "$PY" "$C/fs_baselines.py" "$EXP/../../../.." "$FS_WORK/results/baselines.json"
    # 5. the per-dataset search (2026-11-30): each target's own greedy over its blocks, dDTF-GL+'s chain stages, final runs of both;
    #    the server is shared, so 4 runs at a time + 1 for SEED, each started only when its memory estimate + 24 GB is free
    FS_MEM_MARGIN_GB=24 "$PY" "$C/fs_perds.py" --workers 4 --seed-workers 1 --threads 3 --min-gain 0.005 --max-steps 6
    # 6. the shared and per-dataset settings under subject K-fold (2026-12-02): runs/<target>/cv/, the names tools/folds/collect.py reads
    FS_MEM_MARGIN_GB=24 "$PY" "$C/fs_cv.py" --workers 4 --threads 3
    "$PY" "$C/fs_report.py"
    echo "copy $FS_WORK/runs/* into $EXP/logs/ (without stdout.txt, a copy of log.txt) and $FS_WORK/results/*.json into $EXP/results/;"
    echo "then code/reproduce.sh collect (it also writes sleepedf_common.json)" ;;
  *) echo "usage: $0 collect|report|train"; exit 1 ;;
esac
