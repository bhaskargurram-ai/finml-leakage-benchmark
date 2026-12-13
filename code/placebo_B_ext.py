# Cells for placebo runs that contain only the ALIGN=0 configurations (seeds 2-4), then a 5-seed summary of the subtle channels.
import sys, os, glob, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from analyze_B import load, all_cells
RES = sys.argv[1]
for s in [2, 3, 4]:
    p = f'{RES}/arenaB_placebo{s}.pkl'
    if os.path.exists(p) and not os.path.exists(f'{RES}/arenaB_placebo{s}_cells.csv'):
        R, ex = load(p); df, _ = all_cells(R, ex); df.to_csv(f'{RES}/arenaB_placebo{s}_cells.csv', index=False); print('cells', s)
CB = ['ALIGN', 'ENTITY', 'FSEL', 'CVSHUF', 'TUNE']
pick = {'00000': 'clean', '01000': 'ENTITY', '00100': 'FSEL', '00010': 'CVSHUF', '00001': 'TUNE', '01111': 'four subtle'}
rows = []
for p in sorted(glob.glob(f'{RES}/arenaB_placebo[0-9]_cells.csv')):
    d = pd.read_csv(p); d['seed'] = int(p.split('placebo')[1][0]); rows.append(d)
D = pd.concat(rows); D['cfg'] = D[CB].astype(int).astype(str).agg(''.join, axis=1)
S = D[D.cfg.isin(pick)].copy(); S['label'] = S.cfg.map(pick)
g = S.groupby(['fam', 'label'])
out = pd.DataFrame({'sr_gross_mean': g.sr_gross.mean(), 'sr_gross_min': g.sr_gross.min(), 'sr_gross_max': g.sr_gross.max(),
                    'sr_net_mean': g.sr_net.mean(), 'ic_mean': g.ic.mean(), 'n_seeds': g.seed.nunique()}).reset_index()
out.to_csv(f'{RES}/arenaB_placebo_summary5.csv', index=False); print(out.round(3).to_string())
nz = D[D.ALIGN == 0]; print('max gross SR over all non-ALIGN cells per seed:', nz.groupby('seed').sr_gross.max().round(3).to_dict())
