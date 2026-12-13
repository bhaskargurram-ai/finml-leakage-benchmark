#!/bin/bash
for s in $(seq 0 19); do
  python3 code/arenaA.py data/proc results $s ols,ridge,lasso,enet,pcr,lgbm,comb >> results/arenaA_placebo.log 2>&1
done
