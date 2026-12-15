"""Sub-period R2_OS of the clean and HP-only configurations in the upstream placebo of Arena A (stored forecasts; no refit).
Usage: python3 code/upstream_subperiod_A.py results/upstream results"""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from analyze_A import load, series, r2_os
IN, OUT = sys.argv[1], sys.argv[2]; rows = []
ERA = [('1957-89', 1957, 1989), ('1990-07', 1990, 2007), ('2008-24', 2008, 2100), ('all', 1957, 2100)]
for p in sorted(glob.glob(f'{IN}/arenaA_upstream*.pkl')):
    R = load(p); seed = int(p.split('upstream')[-1].split('.')[0])
    for fam in ['ols', 'ridge', 'lasso', 'enet', 'pcr', 'lgbm', 'comb']:
        for nm, key in [('clean', (0, 0, 0, 0)), ('HP', (0, 0, 1, 0))]:
            r = R[key]; y, ha = r['y'], r['ha']; yr = r['index'].year.values
            if fam == 'comb': continue
            f, _ = series(r, fam, 0)
            for era, a, b in ERA:
                m = (yr >= a) & (yr <= b); rows.append(dict(seed=seed, fam=fam, config=nm, era=era, r2=100 * r2_os(y[m], f[m], ha[m])))
D = pd.DataFrame(rows); w = D.pivot_table(index=['seed', 'fam', 'era'], columns='config', values='r2'); w['d_hp'] = w.HP - w.clean
S = w.groupby(['fam', 'era']).agg(clean=('clean', 'mean'), hp=('HP', 'mean'), d_mean=('d_hp', 'mean'), d_p05=('d_hp', lambda x: x.quantile(.05)), d_min=('d_hp', 'min'), d_max=('d_hp', 'max'), frac_pos=('d_hp', lambda x: (x > 0).mean()), n=('d_hp', 'size')).reset_index()
S.to_csv(f'{OUT}/arenaA_upstream_subperiod.csv', index=False); pd.set_option('display.width', 200); print(S.round(2).to_string())
