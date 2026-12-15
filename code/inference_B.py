"""Arena B inference: (1) the 28 no-ALIGN trials and the reconciliation of the best fixed trial with the best
selected composite; (2) moving-block bootstrap (13-week blocks, 2,000 draws) of paired Sharpe-ratio differences
between each subtle channel and the clean configuration."""
import sys, os, json, itertools, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
from analyze_B import load, select, portfolio, sr, CH, FAM, PPY
RES = sys.argv[1]; R, ex = load(f'{RES}/arenaB_real.pkl')
# (1) fixed trials: 4 non-ALIGN data states x 7 grid points
rows = []
for key in [k for k in R if k[0] == 0]:
    r = R[key]
    for i, g in enumerate(r['grid']):
        gr, n, to = portfolio(r['preds'][i], ex['fwd_raw'], ex['ok']); rows.append(dict(ENTITY=key[1], FSEL=key[2], model=g[0], params=str(g[1]), sr_gross=sr(gr), sr_net=sr(n), turnover=to.mean()))
T = pd.DataFrame(rows); T.to_csv(f'{RES}/arenaB_trials28.csv', index=False)
cells = pd.read_csv(f'{RES}/arenaB_real_cells.csv'); na = cells[cells.ALIGN == 0]
distinct = cells.drop_duplicates(subset=['ALIGN', 'ENTITY', 'FSEL', 'TUNE', 'fam', 'sr_net']).groupby('fam').size().to_dict()
eq = (cells[(cells.TUNE == 1) & (cells.CVSHUF == 0)].set_index(['ALIGN', 'ENTITY', 'FSEL', 'fam']).sr_net - cells[(cells.TUNE == 1) & (cells.CVSHUF == 1)].set_index(['ALIGN', 'ENTITY', 'FSEL', 'fam']).sr_net).abs().max()
b = T.loc[T.sr_net.idxmax()]; c = na.loc[na.sr_net.idxmax()]
out = dict(n_trials=len(T), best_fixed_trial=dict(b), best_fixed_gross=dict(T.loc[T.sr_gross.idxmax()]), best_selected_composite_noalign={k: (v.item() if hasattr(v, 'item') else v) for k, v in dict(c).items()},
           tune_overrides_cvshuf_max_abs_diff=float(eq), distinct_settings_per_family=24, n_cells_per_family=32)
print(json.dumps(out, indent=1, default=str)); json.dump(out, open(f'{RES}/arenaB_trials28.json', 'w'), indent=1, default=str)
# (2) paired block bootstrap of Sharpe differences vs clean
def strat(key, scheme, fam):
    r = R[key]; cache = {i: portfolio(r['preds'][i], ex['fwd_raw'], ex['ok']) for i in range(len(r['grid']))}
    g, n, _ = portfolio(select(r, fam, scheme, ex, cache), ex['fwd_raw'], ex['ok']); return g, n
Tn = len(R[(0, 0, 0)]['dates']); B, BL = 2000, 13; rng = np.random.default_rng(7); nb = int(np.ceil(Tn / BL))
st = rng.integers(0, Tn - BL + 1, size=(B, nb)); IDX = (st[:, :, None] + np.arange(BL)).reshape(B, -1)[:, :Tn]
srb = lambda x: np.sqrt(PPY) * x[IDX].mean(1) / x[IDX].std(1, ddof=1)
cfg = {'ENTITY': ((0, 1, 0), 'ts'), 'FSEL': ((0, 0, 1), 'ts'), 'CVSHUF': ((0, 0, 0), 'cv'), 'TUNE': ((0, 0, 0), 'test'), 'all four': ((0, 1, 1), 'test'), 'ALIGN': ((1, 0, 0), 'ts')}
rows = []
for fam in FAM:
    g0, n0 = strat((0, 0, 0), 'ts', fam)
    for lab, x0 in [('gross', g0), ('net', n0)]:
        a = srb(x0); rows.append(dict(fam=fam, channel='clean (level)', metric=lab, point=sr(x0), lo=np.percentile(a, 2.5), hi=np.percentile(a, 97.5), p_le0=(a <= 0).mean()))
    for ch, (key, sch) in cfg.items():
        g1, n1 = strat(key, sch, fam)
        for lab, x0, x1 in [('gross', g0, g1), ('net', n0, n1)]:
            d = srb(x1) - srb(x0); rows.append(dict(fam=fam, channel=ch, metric=lab, point=sr(x1) - sr(x0), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p_le0=(d <= 0).mean()))
D = pd.DataFrame(rows); D.to_csv(f'{RES}/arenaB_bootstrap.csv', index=False); print(D.round(3).to_string())
