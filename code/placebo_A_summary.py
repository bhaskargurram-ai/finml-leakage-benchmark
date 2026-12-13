import sys, os, glob, pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from analyze_A import load, all_cells
RES = sys.argv[1]; rows = []
for p in sorted(glob.glob(f'{RES}/arenaA_placebo*.pkl')):
    seed = int(p.split('placebo')[1].split('.')[0]); df = all_cells(load(p)); df['seed'] = seed; rows.append(df)
D = pd.concat(rows); D.to_csv(f'{RES}/arenaA_placebo_cells.csv', index=False)
CH = ['SCALE', 'PUB', 'HP', 'FSEL', 'TUNE']
D['n_on'] = D[CH].sum(1)
print('seeds', D.seed.nunique())
# clean vs each solo channel vs all
def cfg(row): return ''.join(str(int(row[c])) for c in CH)
D['cfg'] = D.apply(cfg, axis=1)
pick = {'00000': 'clean', '10000': 'SCALE', '01000': 'PUB', '00100': 'HP', '00010': 'FSEL', '00001': 'TUNE', '00011': 'FSEL+TUNE', '11111': 'all'}
S = D[D.cfg.isin(pick)].copy(); S['label'] = S.cfg.map(pick)
g = S.groupby(['fam', 'label'])
out = pd.DataFrame({'mean_r2': g.r2.mean(), 'p95_r2': g.r2.quantile(0.95), 'frac_r2_pos': g.r2.apply(lambda x: (x > 0).mean()),
                    'frac_cw_sig': g.cw_p.apply(lambda x: (x < 0.05).mean()), 'mean_cer': g.cer.mean()}).reset_index()
out.to_csv(f'{RES}/arenaA_placebo_summary.csv', index=False); print(out.round(3).to_string())
