import sys, os, pickle, json, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import r2_os, clark_west, cer_gain, shapley

CH = ['SCALE', 'PUB', 'HP', 'FSEL', 'TUNE']
FAM = ['ols', 'ridge', 'lasso', 'enet', 'pcr', 'rf', 'lgbm', 'mlp', 'comb', 'best', 'best28']
PROC = os.environ.get('PROC', 'data/proc')
NO_RF_MLP = ('rf', 'mlp')   # 'best28': selection over the 28 grid points shared with the placebo runs
_PRE = {}

def fam_idx(G, fam):
    if fam == 'best': return list(range(len(G)))
    if fam == 'best28': return [i for i, g in enumerate(G) if g[0] not in NO_RF_MLP]
    return [i for i, g in enumerate(G) if g[0] == fam]

def load(path):
    res = pickle.load(open(path, 'rb'))
    return {(r['scale'], r['pub'], r['hp'], r['fsel']): r for r in res}

def series(r, fam, tune):
    G = r['grid']; idx = fam_idx(G, fam)
    y, ha = r['y'], r['ha']
    if tune:   # ex-post selection on the test period
        best = max(idx, key=lambda i: r2_os(y, r['preds'][i], ha)); return r['preds'][best], [best]
    yrs = r['index'].year.values; out = np.full(len(y), np.nan); chosen = []
    for k, Y in enumerate(r['years']):
        b = min(idx, key=lambda i: r['valmse'][i][k]); m = yrs == Y; out[m] = r['preds'][b][m]; chosen.append(b)
    return out, chosen

def var_hat_from(r):
    """Variance forecast for month t: sample variance of the 60 monthly excess returns ending in t-1.
    The pre-1957 history comes from the real data, so no out-of-sample return enters its own variance forecast.
    (In placebo runs the first 60 months blend the real pre-1957 history with the permuted series.)"""
    if 'pre' not in _PRE:
        gw = pd.read_pickle(f'{PROC}/gw_monthly.pkl'); _PRE['pre'] = (gw.CRSP_SPvw - gw.Rfree).loc['1927-01':'1956-12'].values
    s = pd.Series(np.r_[_PRE['pre'], r['rex']])
    return s.rolling(60).var().shift(1).values[-len(r['rex']):]

def metrics(r, f):
    y, ha, rex, rf = r['y'], r['ha'], r['rex'], r['rf']
    var_hat = var_hat_from(r)
    # forecasts are log excess returns; convert to simple returns for the CER: e^{f}-1
    t, p = clark_west(y, f, ha)
    return dict(r2=100 * r2_os(y, f, ha), cw_t=t, cw_p=p, cer=cer_gain(rex, np.expm1(f), np.expm1(ha), rf, var_hat))

def all_cells(R):
    rows = []
    for key, r in R.items():
        fams = [f for f in FAM if f in ('best', 'best28') or any(g[0] == f for g in r['grid'])]
        for tune in [0, 1]:
            for fam in fams:
                f, _ = series(r, fam, tune)
                m = metrics(r, f); rows.append(dict(zip(CH, list(key) + [tune]), fam=fam, **m))
    return pd.DataFrame(rows)

def shapley_table(df, metric):
    out = []
    for fam in [f for f in FAM if f in set(df.fam)]:
        sub = df[df.fam == fam].set_index(CH)[metric]
        vals = {}
        for bits in itertools.product([0, 1], repeat=5):
            vals[frozenset(i for i, b in enumerate(bits) if b)] = sub.loc[bits]
        base = vals[frozenset()]; full = vals[frozenset(range(5))]
        phi = shapley(vals, 5)
        single = [vals[frozenset([i])] - base for i in range(5)]
        out.append(dict(fam=fam, clean=base, all_leaks=full, total=full - base, **{f'phi_{c}': v for c, v in zip(CH, phi)}, **{f'solo_{c}': v for c, v in zip(CH, single)}))
    return pd.DataFrame(out)

if __name__ == '__main__':
    path, outdir = sys.argv[1], sys.argv[2]; tag = os.path.basename(path).replace('.pkl', '')
    R = load(path); df = all_cells(R); df.to_csv(f'{outdir}/{tag}_cells.csv', index=False)
    for met in ['r2', 'cer']:
        st = shapley_table(df, met); st.to_csv(f'{outdir}/{tag}_shapley_{met}.csv', index=False)
        print('\n=== Shapley', met); print(st.round(3).to_string())
