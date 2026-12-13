import sys, glob, json, pandas as pd, numpy as np
RES = sys.argv[1]; CB = ['ALIGN', 'ENTITY', 'FSEL', 'CVSHUF', 'TUNE']
pick = {'00000': 'clean', '01000': 'ENTITY', '00100': 'FSEL', '00010': 'CVSHUF', '00001': 'TUNE', '01111': 'four subtle', '10000': 'ALIGN', '11111': 'all'}
rows = []
for p in sorted(glob.glob(f'{RES}/arenaB_placebo[0-9]*_cells.csv')):
    s = int(p.split('placebo')[1].split('_')[0]); d = pd.read_csv(p); d['seed'] = s; rows.append(d)
D = pd.concat(rows); D['cfg'] = D[CB].astype(int).astype(str).agg(''.join, axis=1)
S = D[D.cfg.isin(pick)].copy(); S['label'] = S.cfg.map(pick)
out = S.groupby(['fam', 'label'])[['sr_gross', 'sr_net', 'ic', 'turnover']].mean().reset_index(); out['n_seeds'] = D.seed.nunique()
out.to_csv(f'{RES}/arenaB_placebo_summary.csv', index=False); print(out.round(3).to_string())
ex = {}
for p in sorted(glob.glob(f'{RES}/arenaB_placebo[0-9]*_extra.json')):
    e = json.load(open(p)); ex[p.split('_')[-2]] = {k: e[k] for k in e if k.startswith(('align', 'noalign'))}
bl = {p.split('_')[-2]: json.load(open(p)) for p in sorted(glob.glob(f'{RES}/arenaB_placebo[0-9]*_baselines.json'))}
json.dump({'dsr_pbo': ex, 'baselines': bl}, open(f'{RES}/arenaB_placebo_extra_summary.json', 'w'), indent=1); print(json.dumps(bl))
