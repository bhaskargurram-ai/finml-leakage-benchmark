"""Arena A inference on the real data.
(1) Moving-block bootstrap (12-month blocks, 2,000 draws) of R2_OS, the total inflation and the Shapley shares for every
    family, with the test-set winner RE-SELECTED INSIDE EACH DRAW whenever TUNE is on.
(2) Hansen (2005) SPA test of the clean forecasts against the historical average (35 grid points, the 28 shared with the
    placebo, and the 9 validation-tuned family forecasts), with Diebold-Mariano and Clark-West statistics per family.
(3) Clean-pipeline detrending arms: one-sided HP (baseline), no detrending, real-time Hamilton (2018) regression filter.
(4) Diagnostics for the HP channel switched on alone."""
import sys, os, itertools, pickle, json, numpy as np, pandas as pd
from math import factorial
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(__file__))
from analyze_A import load, series, metrics, fam_idx, CH, FAM
from common import r2_os, clark_west
R = load(sys.argv[1]); OUT = sys.argv[2]; B, BL = 2000, 12
r0 = R[(0, 0, 0, 0)]; y, ha = r0['y'], r0['ha']; T = len(y); G = r0['grid']
rng = np.random.default_rng(7); nb = int(np.ceil(T / BL))
starts = rng.integers(0, T - BL + 1, size=(B, nb)); IDX = (starts[:, :, None] + np.arange(BL)).reshape(B, -1)[:, :T]
den = ((y - ha) ** 2)[IDX].sum(1)
# ---------- (1) bootstrap
R2B = {c: np.stack([100 * (1 - ((y - r['preds'][i]) ** 2)[IDX].sum(1) / den) for i in range(len(G))]) for c, r in R.items()}  # (35, B)
rows = []
for fam in FAM:
    idx = fam_idx(G, fam); v = {}; vc = {}
    for bits in itertools.product([0, 1], repeat=5):
        r = R[tuple(bits[:4])]; S = frozenset(i for i, b in enumerate(bits) if b)
        f, _ = series(r, fam, bits[4]); cond = 100 * (1 - ((y - f) ** 2)[IDX].sum(1) / den)
        v[S] = R2B[tuple(bits[:4])][idx].max(0) if bits[4] else cond      # winner re-selected in each draw
        vc[S] = cond                                                      # winner fixed at the full-sample choice
    def summarise(v, suffix):
        full, base = v[frozenset(range(5))], v[frozenset()]; phis = []
        for i in range(5):
            acc = 0
            for S in [frozenset(c) for r_ in range(5) for c in itertools.combinations([j for j in range(5) if j != i], r_)]:
                acc = acc + factorial(len(S)) * factorial(4 - len(S)) / factorial(5) * (v[S | {i}] - v[S])
            phis.append(acc)
        nohp = v[frozenset([0, 1, 3, 4])]                                   # SCALE, PUB, FSEL, TUNE on; HP off
        st = {'clean': base, 'all': full, 'total': full - base, 'nohp': nohp, 'total_nohp': nohp - base, **{f'phi_{c}': p for c, p in zip(CH, phis)}}
        for k, a in st.items():
            rows.append(dict(fam=fam, stat=k + suffix, lo=np.percentile(a, 2.5), hi=np.percentile(a, 97.5), mean=a.mean(), p_le0=(a <= 0).mean()))
    summarise(v, '')
    if fam in ('best', 'best28'): summarise(vc, '_fixedwinner')
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/arenaA_bootstrap.csv', index=False)
print(D[D.stat.isin(['clean', 'all', 'total', 'total_fixedwinner'])].round(2).to_string())
fam9 = FAM[:9]; cl = D[(D.stat == 'clean') & D.fam.isin(fam9)]; al = D[(D.stat == 'all') & D.fam.isin(fam9)]
summ = {'clean_excl0': int(((cl.lo > 0) | (cl.hi < 0)).sum()), 'clean_pos_excl0': int((cl.lo > 0).sum()), 'all_pos_excl0': int((al.lo > 0).sum()), 'n_fam': 9,
        'clean_pos_excl0_fams': list(cl.fam[cl.lo > 0]), 'all_pos_excl0_fams': list(al.fam[al.lo > 0]),
        'total_pos_excl0_fams': list(D[(D.stat == 'total') & (D.lo > 0)].fam)}
print(summ)
# ---------- (2) SPA / DM / CW on the clean configuration
def stationary_idx(T, B, q, rng):
    idx = np.empty((B, T), int); idx[:, 0] = rng.integers(0, T, B)
    for t in range(1, T):
        new = rng.random(B) < q; idx[:, t] = np.where(new, rng.integers(0, T, B), (idx[:, t - 1] + 1) % T)
    return idx
SB = stationary_idx(T, 5000, 1 / 12, np.random.default_rng(11))
def spa(d):
    """d: (K, T) loss differentials benchmark minus model (positive = model better). Returns Hansen's consistent, lower, upper p-values and White's RC p."""
    keep = d.std(1) > 0; kept = np.flatnonzero(keep); dropped = np.flatnonzero(~keep); d = d[keep]             # drop forecasts identical to the benchmark (lasso/elastic net shrunk to zero)
    K, n = d.shape; dbar = d.mean(1); db = d[:, SB].mean(2)                 # (K, B)
    om = np.sqrt(n * ((db - dbar[:, None]) ** 2).mean(1)); t = max((np.sqrt(n) * dbar / om).max(), 0.0)
    thr = -np.sqrt(2 * np.log(np.log(n))); out = {}
    for nm, g in [('consistent', np.where(np.sqrt(n) * dbar / om >= thr, dbar, 0.0)), ('lower', np.maximum(dbar, 0.0)), ('upper', dbar)]:
        tb = np.maximum((np.sqrt(n) * (db - g[:, None]) / om[:, None]).max(0), 0.0); out['spa_p_' + nm] = float((tb > t).mean())
    out['rc_p'] = float(((np.sqrt(n) * (db - dbar[:, None])).max(0) > (np.sqrt(n) * dbar).max()).mean()); out['t_spa'] = float(t); out['best_k'] = int(kept[np.argmax(np.sqrt(n) * dbar / om)]); out['n_models'] = int(K); out['dropped'] = [int(i) for i in dropped]
    return out
def dm(y, f, b):
    d = (y - b) ** 2 - (y - f) ** 2; n = len(d); u = d - d.mean(); L = int(np.floor(n ** (1 / 3))); v = np.mean(u * u)
    for l in range(1, L + 1): v += 2 * (1 - l / (L + 1)) * np.mean(u[l:] * u[:-l])
    t = d.mean() / np.sqrt(v / n); return t, 1 - norm.cdf(t)
e0 = (y - ha) ** 2; d35 = np.stack([e0 - (y - r0['preds'][i]) ** 2 for i in range(len(G))])
i28 = fam_idx(G, 'best28'); famser = {fam: series(r0, fam, 0)[0] for fam in FAM}
dfam = np.stack([e0 - (y - famser[f]) ** 2 for f in fam9])
S = {'grid35': spa(d35), 'grid28': spa(d35[i28]), 'families9': spa(dfam)}
S['grid35']['dropped_labels'] = [str(G[i]) for i in S['grid35']['dropped']]; S['grid35']['best_label'] = str(G[S['grid35']['best_k']]); S['grid28']['best_label'] = str(G[i28[S['grid28']['best_k']]]); S['families9']['best_label'] = fam9[S['families9']['best_k']]
print(json.dumps(S, indent=1)); json.dump(S, open(f'{OUT}/spa_A.json', 'w'), indent=1)
rows = []
for fam in FAM:
    f = famser[fam]; t, p = dm(y, f, ha); ct, cp = clark_west(y, f, ha); m = metrics(r0, f)
    b = D[(D.fam == fam) & (D.stat == 'clean')].iloc[0]
    rows.append(dict(fam=fam, r2=m['r2'], boot_lo=b.lo, boot_hi=b.hi, cw_t=ct, cw_p=cp, dm_t=t, dm_p=p, cer=m['cer']))
C = pd.DataFrame(rows); C.to_csv(f'{OUT}/clean_inference_A.csv', index=False); print(C.round(3).to_string())
# ---------- (3) detrending arms (clean configuration only)
rows = []
for arm, path in [('one-sided HP', None), ('none', f'{OUT}/arms/arenaA_real_detrend-none.pkl'), ('Hamilton', f'{OUT}/arms/arenaA_real_detrend-hamilton.pkl')]:
    r = r0 if path is None else pickle.load(open(path, 'rb'))[0]
    assert np.allclose(r['y'], y)
    for fam in FAM:
        f, _ = series(r, fam, 0); rows.append(dict(arm=arm, fam=fam, **metrics(r, f)))
A = pd.DataFrame(rows); A.to_csv(f'{OUT}/detrend_arms_A.csv', index=False)
print(A.pivot(index='fam', columns='arm', values='r2').loc[FAM].round(2).to_string()); print(A.pivot(index='fam', columns='arm', values='cw_p').loc[FAM].round(3).to_string())
# ---------- (4) HP switched on alone: what changes for the linear models
rh = R[(0, 0, 1, 0)]; idxd = r0['index']; rows = []
for fam in ['ols', 'ridge', 'lasso', 'enet', 'pcr', 'rf', 'lgbm']:
    for nm, r in [('clean', r0), ('HP only', rh)]:
        f, ch = series(r, fam, 0); row = dict(fam=fam, config=nm, r2=100 * r2_os(y, f, ha), sd_forecast=100 * f.std(), corr_fy=np.corrcoef(f, y)[0, 1])
        for era, m in [('1957-89', idxd.year <= 1989), ('1990-07', (idxd.year >= 1990) & (idxd.year <= 2007)), ('2008-24', idxd.year >= 2008)]: row[era] = 100 * r2_os(y[m], f[m], ha[m])
        pv = [list(r['grid'][c][1].values())[0] for c in ch] if fam not in ('ols',) else [np.nan]
        row['median_hyper'] = float(np.median(pv)); row['best_fixed_point_r2'] = max(100 * r2_os(y, r['preds'][i], ha) for i in fam_idx(G, fam)); row['worst_fixed_point_r2'] = min(100 * r2_os(y, r['preds'][i], ha) for i in fam_idx(G, fam))
        rows.append(row)
H = pd.DataFrame(rows); H.to_csv(f'{OUT}/hp_solo_diag_A.csv', index=False); print(H.round(3).to_string())
json.dump(summ, open(f'{OUT}/bootstrap_summary_A.json', 'w'), indent=1)
