#!/bin/bash
# Extends the Arena A placebo from 20 to 100 null worlds (seeds 20-99); skips seeds already done.
for s in $(seq 20 99); do
  [ -f results/arenaA_placebo$s.pkl ] && continue
  python3 code/arenaA.py data/proc results $s ols,ridge,lasso,enet,pcr,lgbm,comb >> results/arenaA_placebo.log 2>&1
done
