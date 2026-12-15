"""Summary of the upstream (R10-compliant) placebo of Arena A. Usage: python3 code/placebo_A_upstream.py results/upstream results
Null worlds: months of the market return shuffled, price index and dp, dy, ep rebuilt, filters re-run (see arenaA.py, UPSTREAM)."""
import sys, os, glob, pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from analyze_A import load, all_cells
IN, OUT = sys.argv[1], sys.argv[2]; rows = []
for p in sorted(glob.glob(f'{IN}/arenaA_upstream*.pkl')):
    df = all_cells(load(p)); df['seed'] = int(p.split('upstream')[-1].split('.')[0]); rows.append(df)
D = pd.concat(rows); D = D[D.fam != 'best']; D['cfg'] = D.HP.astype(str) + D.FSEL.astype(str) + D.TUNE.astype(str)
D.drop(columns=['cer']).to_csv(f'{OUT}/arenaA_upstream_cells.csv', index=False)
lab = {'000': 'clean', '100': 'HP', '010': 'FSEL', '001': 'TUNE', '110': 'HP+FSEL', '101': 'HP+TUNE', '011': 'FSEL+TUNE', '111': 'HP+FSEL+TUNE'}; D['label'] = D.cfg.map(lab)
g = D.groupby(['fam', 'label']); S = pd.DataFrame({'n': g.r2.size(), 'mean_r2': g.r2.mean(), 'p05_r2': g.r2.quantile(.05), 'p95_r2': g.r2.quantile(.95), 'frac_r2_pos': g.r2.apply(lambda x: (x > 0).mean()), 'frac_cw_sig': g.cw_p.apply(lambda x: (x < .05).mean())}).reset_index()
# paired effect of HP within each null world
w = D.pivot_table(index=['seed', 'fam'], columns='label', values='r2'); w['d_hp'] = w['HP'] - w['clean']
E2 = w.groupby('fam').d_hp.agg(mean_d_hp='mean', p05='quantile', frac_pos=lambda x: (x > 0).mean()).reset_index(); E2['p05'] = w.groupby('fam').d_hp.quantile(.05).values; E2['p95'] = w.groupby('fam').d_hp.quantile(.95).values
S.to_csv(f'{OUT}/arenaA_upstream_summary.csv', index=False); E2.to_csv(f'{OUT}/arenaA_upstream_hp_effect.csv', index=False)
pd.set_option('display.width', 200); print(S[S.label.isin(['clean', 'HP', 'FSEL', 'HP+FSEL+TUNE'])].round(3).to_string()); print(E2.round(3).to_string())
