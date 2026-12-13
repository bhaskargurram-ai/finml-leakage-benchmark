import sys, os, pickle, itertools, json
import numpy as np, pandas as pd
from scipy.stats import norm, skew, kurtosis
sys.path.insert(0, os.path.dirname(__file__))
from common import shapley
CH = ['ALIGN', 'ENTITY', 'FSEL', 'CVSHUF', 'TUNE']
FAM = ['ridge', 'lgbm', 'best']
PPY = 252 / 5; COST = 0.0010; NLS = 10

def portfolio(pred, fwd, ok, cost=COST):
    T, N = pred.shape; w_prev = np.zeros(N); gross = np.zeros(T); net = np.zeros(T); to = np.zeros(T)
    for t in range(T):
        m = ok[t] & np.isfinite(pred[t]); w = np.zeros(N)
        if m.sum() >= 2 * NLS:
            idx = np.where(m)[0]; order = idx[np.argsort(pred[t, idx])]
            w[order[-NLS:]] = 1 / NLS; w[order[:NLS]] = -1 / NLS
        gross[t] = np.nansum(w * np.nan_to_num(fwd[t])); to[t] = np.abs(w - w_prev).sum(); net[t] = gross[t] - cost * to[t]; w_prev = w
    return gross, net, to

def ic_series(pred, tgt, ok):
    out = []
    for t in range(pred.shape[0]):
        m = ok[t] & np.isfinite(pred[t])
        if m.sum() > 10: out.append(pd.Series(pred[t, m]).corr(pd.Series(tgt[t, m]), method='spearman'))
        else: out.append(np.nan)
    return np.array(out)

def sr(x): x = np.asarray(x); return np.sqrt(PPY) * x.mean() / x.std(ddof=1)

def deflated_sr(ret, trials_sr_pp, n_trials):
    """Bailey & Lopez de Prado (2014). ret: per-period returns of selected strategy; trials_sr_pp: per-period SRs of all trials."""
    T = len(ret); s = ret.mean() / ret.std(ddof=1); g3 = skew(ret); g4 = kurtosis(ret, fisher=False)
    v = np.var(trials_sr_pp, ddof=1); em = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - em) * norm.ppf(1 - 1 / n_trials) + em * norm.ppf(1 - 1 / (n_trials * np.e)))
    z = (s - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * s + (g4 - 1) / 4 * s ** 2)
    return norm.cdf(z), sr0 * np.sqrt(PPY)

def pbo_cscv(M, S=16):
    """Probability of backtest overfitting via CSCV (Bailey et al. 2017). M: T x N matrix of trial returns."""
    T, N = M.shape; blocks = np.array_split(np.arange(T), S); logits = []
    for comb in itertools.combinations(range(S), S // 2):
        IS = np.concatenate([blocks[i] for i in comb]); OS = np.concatenate([blocks[i] for i in range(S) if i not in comb])
        sis = M[IS].mean(0) / M[IS].std(0); sos = M[OS].mean(0) / M[OS].std(0)
        n = np.argmax(sis); rank = (sos < sos[n]).mean() + 0.5 / N
        w = min(max(rank, 1e-6), 1 - 1e-6); logits.append(np.log(w / (1 - w)))
    logits = np.array(logits); return (logits <= 0).mean()

def load(path):
    D = pickle.load(open(path, 'rb')); R = {(r['align'], r['entity'], r['fsel']): r for r in D['res']}; return R, D['extra']

def select(r, fam, scheme, ex, cache):
    G = r['grid']; idx = [i for i, g in enumerate(G) if fam == 'best' or g[0] == fam]
    if scheme == 'test':
        best = max(idx, key=lambda i: sr(cache[i][1])); return r['preds'][best]
    yrs = r['dates'].year.values; out = np.full_like(r['preds'][idx[0]], np.nan)
    sc = r['val_ts'] if scheme == 'ts' else r['val_cv']
    for k, Y in enumerate(r['years']):
        b = max(idx, key=lambda i: sc[i][k]); m = yrs == Y; out[m] = r['preds'][b][m]
    return out

def all_cells(R, ex):
    rows, keep = [], {}
    for key, r in R.items():
        cache = {i: portfolio(r['preds'][i], ex['fwd_raw'], ex['ok']) for i in range(len(r['grid']))}
        for scheme, (cv, tu) in [('ts', (0, 0)), ('cv', (1, 0)), ('test', (0, 1)), ('test', (1, 1))]:
            for fam in FAM:
                p = select(r, fam, scheme, ex, cache)
                g, n, to = portfolio(p, ex['fwd_raw'], ex['ok']); ic = ic_series(p, ex['tgt'], ex['ok'])
                rows.append(dict(zip(CH, list(key) + [cv, tu]), fam=fam, sr_gross=sr(g), sr_net=sr(n), ann_net=100 * PPY * n.mean(), ic=100 * np.nanmean(ic), turnover=to.mean()))
                keep[(key, cv, tu, fam)] = n
    return pd.DataFrame(rows), keep

def shapley_table(df, metric):
    out = []
    for fam in FAM:
        sub = df[df.fam == fam].set_index(CH)[metric]; vals = {}
        for bits in itertools.product([0, 1], repeat=5): vals[frozenset(i for i, b in enumerate(bits) if b)] = sub.loc[bits]
        base, full = vals[frozenset()], vals[frozenset(range(5))]; phi = shapley(vals, 5)
        out.append(dict(fam=fam, clean=base, all_leaks=full, total=full - base, **{f'phi_{c}': v for c, v in zip(CH, phi)},
                        **{f'solo_{c}': vals[frozenset([i])] - base for i, c in enumerate(CH)}))
    return pd.DataFrame(out)

if __name__ == '__main__':
    path, outdir = sys.argv[1], sys.argv[2]; tag = os.path.basename(path).replace('.pkl', '')
    R, ex = load(path); df, keep = all_cells(R, ex); df.to_csv(f'{outdir}/{tag}_cells.csv', index=False)
    pickle.dump(keep, open(f'{outdir}/{tag}_netseries.pkl', 'wb'))
    for met in ['sr_net', 'ic']:
        st = shapley_table(df, met); st.to_csv(f'{outdir}/{tag}_shapley_{met}.csv', index=False); print('\n===', met); print(st.round(3).to_string())
    # baselines
    base = {}
    for nm, sig in [('momentum', ex['mom']), ('reversal', -ex['r5'])]:
        g, n, to = portfolio(sig, ex['fwd_raw'], ex['ok']); base[nm] = dict(sr_gross=sr(g), sr_net=sr(n), ic=100 * np.nanmean(ic_series(sig, ex['tgt'], ex['ok'])))
    print(base); json.dump(base, open(f'{outdir}/{tag}_baselines.json', 'w'))
    # DSR and PBO over the clean grid (data config 000)
    r0 = R[(0, 0, 0)]; M = np.column_stack([portfolio(r0['preds'][i], ex['fwd_raw'], ex['ok'])[1] for i in range(len(r0['grid']))])
    trial_sr = M.mean(0) / M.std(0, ddof=1)
    # researcher who searched over all 8 data configs x 7 grid points = 56 trials
    allM = np.column_stack([portfolio(R[k]['preds'][i], ex['fwd_raw'], ex['ok'])[1] for k in R for i in range(len(R[k]['grid']))])
    best = allM[:, np.argmax(allM.mean(0) / allM.std(0))]
    dsr, sr0 = deflated_sr(best, allM.mean(0) / allM.std(0, ddof=1), allM.shape[1])
    dsr_clean, sr0c = deflated_sr(M[:, np.argmax(trial_sr)], trial_sr, M.shape[1])
    out = dict(pbo_clean_grid=pbo_cscv(M), pbo_all_configs=pbo_cscv(allM), dsr_best_all=dsr, sr0_all=sr0, best_all_sr=sr(best),
               dsr_best_clean=dsr_clean, sr0_clean=sr0c, best_clean_sr=sr(M[:, np.argmax(trial_sr)]))
    print(out); json.dump(out, open(f'{outdir}/{tag}_dsr_pbo.json', 'w'))
