#!/bin/bash
# Full reproduction on a 4-core CPU (about 4 hours). Run from the repository root.
set -e
bash code/download_data.sh
mkdir -p data/proc results results/arms paper/figs
python3 code/load_data.py data/raw data/proc
# --- Arena A
python3 code/arenaA.py data/proc results                                   # real data, 32 configurations (~15 min)
DETREND=none ONLY_CLEAN=1 python3 code/arenaA.py data/proc results/arms    # clean control arm: no detrending
DETREND=hamilton ONLY_CLEAN=1 python3 code/arenaA.py data/proc results/arms # clean control arm: Hamilton (2018) filter
M=ols,ridge,lasso,enet,pcr,lgbm,comb
for s in $(seq 0 99); do python3 code/arenaA.py data/proc results $s $M; done   # 100 null worlds, 28-point grid (~2 h)
python3 code/analyze_A.py results/arenaA_real.pkl results
python3 code/regime_A.py data/proc results
python3 code/cer_diag.py results/arenaA_real.pkl results
python3 code/inference_A.py results/arenaA_real.pkl results                 # bootstrap, CW/DM, SPA, control arms
python3 code/placebo_A_summary.py results
mkdir -p results/upstream; for s in $(seq 0 99); do UPSTREAM=1 ONLY_HP_FSEL=1 python3 code/arenaA.py data/proc results/upstream $s $M; done   # upstream placebo (~40 min)
python3 code/placebo_A_upstream.py results/upstream results; python3 code/upstream_subperiod_A.py results/upstream results
# --- Arena B
NJ=4 python3 code/arenaB.py data/proc results                               # real data (~55 min)
bash code/run_placeboB.sh                                                    # 2 full null worlds (~70 min)
for s in 2 3 4; do ONLY_NOALIGN=1 NJ=4 python3 code/arenaB.py data/proc results $s; done   # 3 more, subtle channels only
python3 code/placebo_B_summary.py results
for t in real placebo0 placebo1; do python3 code/analyze_B.py results/arenaB_$t.pkl results; python3 code/extra_B.py data/proc results $t; done
python3 code/robust_B.py results
python3 code/placebo_B_ext.py results
python3 code/inference_B.py results                                          # 28 trials, paired block bootstrap
python3 code/dsr_moments.py results
python3 code/regime_auc.py data/proc results                                 # regime-uniformity scores and AUC, both arenas
# --- Arena C (needs: pip install torch vmdpy)
for s in Mkt Agric Hlth Mach Util Trans; do NJ=4 python3 code/arenaC.py data/proc results/arenaC $s; done   # six real series (~4 min each)
for k in $(seq 0 19); do NJ=4 python3 code/arenaC.py data/proc results/arenaC Mkt $k; done               # 20 null worlds (~80 min)
for s in Mkt Agric Hlth Mach Util Trans; do NJ=4 python3 code/arenaC_matched.py data/proc results/arenaC $s; done   # matched-window control (~3 min each)
python3 code/analyze_C_matched.py results/arenaC results
mkdir -p results/arenaC_sign; for k in $(seq 0 19); do NULL=sign NJ=4 python3 code/arenaC.py data/proc results/arenaC_sign Mkt $k; done   # null that keeps volatility clustering (~90 min)
python3 code/analyze_C_sign.py results/arenaC_sign results
python3 code/analyze_C.py results/arenaC results                             # cells, Shapley, block bootstrap, placebo summary
# --- Audit
python3 code/audit_pass2.py                                                  # counts, Wilson intervals, test-retest agreement
# --- Figures and tables
python3 code/fig_design.py; python3 code/figs_A.py results paper/figs; python3 code/figs_B.py results paper/figs; python3 code/fig_placebo.py results paper/figs; python3 code/tab_fig_C.py results paper; python3 code/tab_matchedC.py results paper; python3 code/tab_upstreamA.py results paper
python3 code/tables.py results paper; python3 code/tab_bootA.py; python3 code/tab_nohpA.py; python3 code/tables_new.py; python3 code/make_tab_placeboA.py; python3 code/fit_tables.py paper/tab_*.tex; python3 code/rotate_tables.py paper/tab_bootA.tex paper/tab_cleanA.tex paper/tab_bootB.tex paper/tab_cerdiag.tex
