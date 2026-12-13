#!/bin/bash
# Full reproduction on a 4-core CPU (about 3 hours). Run from the repository root.
set -e
bash code/download_data.sh
mkdir -p data/proc results paper/figs
python3 code/load_data.py data/raw data/proc
python3 code/arenaA.py data/proc results                      # Arena A, real data (~15 min)
bash code/run_placeboA.sh                                      # Arena A, 20 null worlds (~40 min)
python3 code/analyze_A.py results/arenaA_real.pkl results
python3 code/regime_A.py data/proc results
python3 code/placebo_A_summary.py results
NJ=4 python3 code/arenaB.py data/proc results                 # Arena B, real data (~55 min)
bash code/run_placeboB.sh                                      # Arena B, 2 full null worlds (~70 min)
for s in 2 3 4; do ONLY_NOALIGN=1 NJ=4 python3 code/arenaB.py data/proc results $s; done   # 3 more, subtle channels only
python3 code/placebo_B_summary.py results
for t in real placebo0 placebo1; do python3 code/analyze_B.py results/arenaB_$t.pkl results; python3 code/extra_B.py data/proc results $t; done
python3 code/robust_B.py results
python3 code/placebo_B_ext.py results
python3 code/bootstrap_A.py results/arenaA_real.pkl results; python3 code/tab_bootA.py
python3 code/graphical_abstract.py
python3 code/fig_design.py; python3 code/figs_A.py results paper/figs; python3 code/figs_B.py results paper/figs; python3 code/fig_placebo.py results paper/figs
python3 code/tables.py results paper; python3 code/make_tab_placeboA.py; python3 code/fit_tables.py paper/tab_*.tex
cd paper && latexmk -pdf main.tex && latexmk -pdf main_jof.tex
