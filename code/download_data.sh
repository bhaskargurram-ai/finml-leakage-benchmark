#!/bin/bash
# Downloads all public inputs into data/raw. Checksums of the files used in the paper: data/proc/provenance_sha256.json
set -e; mkdir -p data/raw; cd data/raw
FF=https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp
for f in 49_Industry_Portfolios_CSV 49_Industry_Portfolios_daily_CSV F-F_Research_Data_Factors_CSV F-F_Research_Data_Factors_daily_CSV F-F_Momentum_Factor_daily_CSV 25_Portfolios_5x5_CSV 25_Portfolios_5x5_Daily_CSV; do
  curl -sSfL -o $f.zip $FF/$f.zip; done
for s in USREC VIXCLS DGS10 DTB3 AAA BAA; do curl -sSfL -o fred_$s.csv "https://fred.stlouisfed.org/graph/fredgraph.csv?id=$s"; done
# Goyal-Welch-Zafirov (2024) monthly predictors: download PredictorData2024 (monthly sheet) from Amit Goyal's website
# (https://sites.google.com/view/agoyal145) and save the monthly sheet as data/raw/gw2024.csv.
echo "Remember to place gw2024.csv in data/raw (see comment above)."
