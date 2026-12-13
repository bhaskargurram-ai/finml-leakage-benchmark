#!/bin/bash
for s in 0 1; do NJ=4 python3 code/arenaB.py data/proc results $s >> results/arenaB_placebo.log 2>&1; done
