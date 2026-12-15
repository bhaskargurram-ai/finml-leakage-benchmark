"""Arena A: monthly equity-premium prediction (Goyal-Welch-Zafirov 2024 data).
Full 2^5 factorial over leakage channels: SCALE, PUB, HP, FSEL (data-side, 16 combos) x TUNE (selection, post hoc).
Saves out-of-sample predictions for every grid point under both full-train fits, plus validation MSEs for clean tuning."""
import sys, os, itertools, pickle, warnings, time
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
from common import hp_cycle, hp_cycle_onesided
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import lightgbm as lgb
from joblib import Parallel, delayed

PROC, OUT = sys.argv[1], sys.argv[2]
PLACEBO_SEED = int(sys.argv[3]) if len(sys.argv) > 3 else -1   # >=0: permute target (null world)
MODELS = sys.argv[4].split(',') if len(sys.argv) > 4 else None
HP_LAM = 129600
DETREND = os.environ.get('DETREND', 'hp')   # 'hp' (default), 'none' or 'hamilton' (control arms for the clean pipeline)
OOS_START, VAL_YEARS, K_SEL = 1957, 10, 6
EST_START = '1931-12'   # first month with a one-sided filter value (60-month burn-in); every configuration and arm starts here

gw = pd.read_pickle(f'{PROC}/gw_monthly.pkl').loc['1926-12':'2024-12']
UPSTREAM = bool(os.environ.get('UPSTREAM')) and PLACEBO_SEED >= 0
if UPSTREAM:
    # Null world created before any transformation: the months of the market return are put in random order, the price index is
    # rebuilt from the permuted price changes, and dp, dy and ep are recomputed from it before the filters are run. Dividends,
    # earnings, the risk-free rate and all other predictors (including b/m, which cannot be rebuilt from the index) stay in place.
    gw = gw.copy(); _pm = 1 + np.random.default_rng(5000 + PLACEBO_SEED).permutation(len(gw) - 1)
    _g = (gw.Index / gw.Index.shift(1)).values
    gw.iloc[1:, gw.columns.get_loc('Index')] = gw.Index.iloc[0] * np.cumprod(_g[_pm])
    gw.iloc[1:, gw.columns.get_loc('CRSP_SPvw')] = gw.CRSP_SPvw.values[_pm]
d = pd.DataFrame(index=gw.index)
d['dp'] = np.log(gw.D12) - np.log(gw.Index)
d['dy'] = np.log(gw.D12) - np.log(gw.Index.shift(1))
d['ep'] = np.log(gw.E12) - np.log(gw.Index)
d['de'] = np.log(gw.D12) - np.log(gw.E12)
d['svar'] = gw.svar; d['bm'] = gw['b/m']; d['ntis'] = gw.ntis; d['tbl'] = gw.tbl; d['lty'] = gw.lty
d['ltr'] = gw.ltr; d['tms'] = gw.lty - gw.tbl; d['dfy'] = gw.BAA - gw.AAA; d['dfr'] = gw.corpr - gw.ltr
d['infl_raw'] = gw.infl
eq = np.log1p(gw.CRSP_SPvw) - np.log1p(gw.Rfree)       # log excess return in month t
d['rf'] = gw.Rfree; d['ret_simple_ex'] = gw.CRSP_SPvw - gw.Rfree
PERSIST = ['dp', 'dy', 'ep', 'bm', 'tbl', 'lty', 'dfy']
# HP variants (computed on the feature series itself; one-sided = real-time)
hp2 = {c: pd.Series(hp_cycle(d[c].ffill().bfill().values, HP_LAM), index=d.index) for c in PERSIST}
hp1 = {c: pd.Series(hp_cycle_onesided(d[c].ffill().bfill().values, HP_LAM, 60), index=d.index) for c in PERSIST}

def hamilton_onesided(x, h=24, p=12, min_obs=60):
    """Real-time Hamilton (2018) regression filter: at each t, regress x_s on (1, x_{s-h}, ..., x_{s-h-p+1}) for s <= t, keep the residual at t."""
    x = np.asarray(x, float); n = len(x); out = np.full(n, np.nan)
    L = np.column_stack([np.ones(n)] + [np.r_[np.full(h + j, np.nan), x[:n - h - j]] for j in range(p)])
    ok = np.isfinite(L).all(1)
    for t in range(max(min_obs - 1, h + p + p + 1), n):
        m = ok.copy(); m[t + 1:] = False
        b = np.linalg.lstsq(L[m], x[m], rcond=None)[0]; out[t] = x[t] - L[t] @ b
    return out
ham1 = {c: pd.Series(hamilton_onesided(d[c].ffill().bfill().values), index=d.index) for c in PERSIST} if DETREND == 'hamilton' else None

FEATS = ['dp', 'dy', 'ep', 'de', 'svar', 'bm', 'ntis', 'tbl', 'lty', 'ltr', 'tms', 'dfy', 'dfr', 'infl']

def build(pub, hp):
    X = d[[c for c in FEATS if c != 'infl']].copy()
    X['infl'] = d.infl_raw if pub else d.infl_raw.shift(1)     # pub=1: ignore 1-month CPI release lag
    for c in PERSIST:
        if DETREND == 'none': continue
        X[c] = ham1[c] if DETREND == 'hamilton' else (hp2 if hp else hp1)[c]
    Xf = X.shift(1)                                           # features observed at end of t-1 predict month t
    df = Xf.copy(); df['y'] = eq; df['rf'] = d.rf; df['rex'] = d.ret_simple_ex
    df = df.loc['1927-01':].dropna().loc[EST_START:]   # same estimation sample whatever filter is used
    return df

def grid():
    G = [('ols', {})]
    G += [('ridge', {'alpha': a}) for a in np.logspace(-1, 3.5, 6)]
    G += [('lasso', {'alpha': a}) for a in np.logspace(-4, -1.5, 6)]
    G += [('enet', {'alpha': a}) for a in np.logspace(-4, -1.5, 6)]
    G += [('pcr', {'k': k}) for k in [1, 2, 3, 5]]
    G += [('rf', {'max_depth': m}) for m in [2, 4, 6]]
    G += [('lgbm', {'num_leaves': nl, 'n_estimators': ne}) for nl in [4, 8] for ne in [100, 300]]
    G += [('mlp', {'hidden': h, 'alpha': a}) for h in [(8,), (16, 8)] for a in [1e-3, 1e-1]]
    G += [('comb', {})]
    return G

def fit_predict(name, p, Xtr, ytr, Xte):
    if name == 'ols': m = LinearRegression()
    elif name == 'ridge': m = Ridge(alpha=p['alpha'])
    elif name == 'lasso': m = Lasso(alpha=p['alpha'], max_iter=5000)
    elif name == 'enet': m = ElasticNet(alpha=p['alpha'], l1_ratio=0.5, max_iter=5000)
    elif name == 'pcr':
        k = min(p['k'], Xtr.shape[1]); pca = PCA(k).fit(Xtr)
        lr = LinearRegression().fit(pca.transform(Xtr), ytr); return lr.predict(pca.transform(Xte))
    elif name == 'rf': m = RandomForestRegressor(n_estimators=150, max_depth=p['max_depth'], min_samples_leaf=20, max_features=0.5, random_state=0, n_jobs=1)
    elif name == 'lgbm': m = lgb.LGBMRegressor(num_leaves=p['num_leaves'], n_estimators=p['n_estimators'], learning_rate=0.02, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=1, deterministic=True, force_col_wise=True)
    elif name == 'mlp': m = MLPRegressor(hidden_layer_sizes=p['hidden'], alpha=p['alpha'], max_iter=400, learning_rate_init=1e-3, random_state=0)
    elif name == 'comb':
        preds = [LinearRegression().fit(Xtr[:, [j]], ytr).predict(Xte[:, [j]]) for j in range(Xtr.shape[1])]
        return np.mean(preds, axis=0)
    if name == 'mlp':  # scale target for NN stability
        mu, sd = ytr.mean(), ytr.std(); m.fit(Xtr, (ytr - mu) / sd); return m.predict(Xte) * sd + mu
    m.fit(Xtr, ytr); return m.predict(Xte)

def run_config(scale, pub, hp, fsel):
    df = build(pub, hp)
    if PLACEBO_SEED >= 0 and not UPSTREAM:
        rng = np.random.default_rng(PLACEBO_SEED); perm = rng.permutation(len(df))
        df[['y', 'rex']] = df[['y', 'rex']].values[perm]
    feats = [c for c in df.columns if c not in ('y', 'rf', 'rex')]
    years = sorted(set(df.index.year)); years = [y for y in years if y >= OOS_START]
    G = [g for g in grid() if (MODELS is None or g[0] in MODELS)]
    full_X = df[feats].values; full_y = df.y.values
    oos_mask = df.index.year >= OOS_START
    # full-sample statistics (leaky variants)
    mu_full, sd_full = full_X.mean(0), full_X.std(0)
    corr_full = np.abs([np.corrcoef(full_X[:, j], full_y)[0, 1] for j in range(len(feats))])
    preds = {i: np.full(len(df), np.nan) for i in range(len(G))}
    valmse = {i: [] for i in range(len(G))}
    ha = np.full(len(df), np.nan)
    for Y in years:
        tr = (df.index.year < Y); te = (df.index.year == Y)
        va_tr = (df.index.year < Y - VAL_YEARS); va_te = tr & ~va_tr
        def prep(mask_fit):
            Xa = full_X[mask_fit]; ya = full_y[mask_fit]
            if fsel: cols = np.argsort(-corr_full)[:K_SEL]
            else:
                c = np.abs([np.corrcoef(Xa[:, j], ya)[0, 1] for j in range(Xa.shape[1])]); cols = np.argsort(-c)[:K_SEL]
            if scale: mu, sd = mu_full, sd_full
            else: mu, sd = Xa.mean(0), Xa.std(0)
            return cols, mu, sd
        cols, mu, sd = prep(tr)
        Z = (full_X - mu) / sd
        ha[te] = full_y[tr].mean()
        colsv, muv, sdv = prep(va_tr)
        Zv = (full_X - muv) / sdv
        for i, (name, p) in enumerate(G):
            # LightGBM gets unstandardised inputs: its histogram binning anchors a bin edge at zero, so centring changes the
            # split candidates and the fit is not exactly invariant to standardisation (the random forest is, and keeps Z).
            A, Av = (full_X, full_X) if name == 'lgbm' else (Z, Zv)
            preds[i][te] = fit_predict(name, p, A[tr][:, cols], full_y[tr], A[te][:, cols])
            pv = fit_predict(name, p, Av[va_tr][:, colsv], full_y[va_tr], Av[va_te][:, colsv])
            valmse[i].append(np.mean((full_y[va_te] - pv) ** 2))
    return dict(scale=scale, pub=pub, hp=hp, fsel=fsel, grid=G, index=df.index[oos_mask], y=full_y[oos_mask],
                rf=df.rf.values[oos_mask], rex=df.rex.values[oos_mask], ha=ha[oos_mask],
                preds={i: v[oos_mask] for i, v in preds.items()}, valmse={i: np.array(v) for i, v in valmse.items()}, years=years)

if __name__ == '__main__':
    t0 = time.time()
    combos = list(itertools.product([0, 1], repeat=4))
    if os.environ.get('ONLY_NOSCALE'): combos = [c for c in combos if c[0] == 0]
    if os.environ.get('ONLY_CLEAN'): combos = [(0, 0, 0, 0)]
    if os.environ.get('ONLY_HP1'): combos = [c for c in combos if c[2] == 1]
    if os.environ.get('ONLY_HP_FSEL'): combos = [c for c in combos if c[0] == 0 and c[1] == 0]
    if os.environ.get('ONLY_HP0_NOSCALE'): combos = [c for c in combos if c[2] == 0 and c[0] == 0]
    res = Parallel(n_jobs=4)(delayed(run_config)(*c) for c in combos)
    tag = 'real' if PLACEBO_SEED < 0 else f'{"upstream" if UPSTREAM else "placebo"}{PLACEBO_SEED}'
    if DETREND != 'hp': tag += f'_detrend-{DETREND}'
    pickle.dump(res, open(f'{OUT}/arenaA_{tag}.pkl', 'wb'))
    print('done', tag, round(time.time() - t0), 's')
