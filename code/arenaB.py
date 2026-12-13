"""Arena B: daily cross-section of 49 Fama-French industry portfolios, weekly long-short.
Data-side leakage channels (2^3): ALIGN (one-day timestamp misalignment), ENTITY (full-sample entity target statistic),
FSEL (full-sample feature screening). Selection channels: CVSHUF (shuffled K-fold, no purge) and TUNE (test-set selection), post hoc.
Saves weekly OOS predictions for every grid point plus validation scores under purged-TS and shuffled-KFold schemes."""
import sys, os, itertools, pickle, warnings, time
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
import lightgbm as lgb
from joblib import Parallel, delayed
from scipy.stats import spearmanr

PROC, OUT = sys.argv[1], sys.argv[2]
PLACEBO_SEED = int(sys.argv[3]) if len(sys.argv) > 3 else -1
H, WIN_YEARS, VAL_YEARS, OOS_START, K_SEL, NJ = 5, 10, 3, 1991, 7, int(os.environ.get('NJ', 4))

ind = pd.read_pickle(f'{PROC}/ind49_daily.pkl').loc['1969-01-01':]
ff = pd.read_pickle(f'{PROC}/ff3_daily.pkl').loc[ind.index]
R = ind.sub(ff.RF, axis=0)                     # industry excess returns
if PLACEBO_SEED >= 0:                          # null world: shuffle the order of trading days (destroys all time-series predictability)
    rng = np.random.default_rng(PLACEBO_SEED); perm = rng.permutation(len(R))
    R = pd.DataFrame(R.values[perm], index=R.index, columns=R.columns)
    mkt = pd.Series(ff['Mkt-RF'].values[perm], index=R.index)
else:
    mkt = ff['Mkt-RF']
dates = R.index; N = R.shape[1]
lr = np.log1p(R.fillna(0.0))
def roll_sum(x, w): return x.rolling(w, min_periods=w).sum()
F = {}
F['r1'] = lr; F['r5'] = roll_sum(lr, 5); F['r21'] = roll_sum(lr, 21); F['r63'] = roll_sum(lr, 63)
F['mom'] = roll_sum(lr, 252) - F['r21']
F['vol21'] = R.rolling(21).std(); F['vol63'] = R.rolling(63).std()
cov = R.rolling(63).cov(mkt); F['beta63'] = cov.div(mkt.rolling(63).var(), axis=0)
mr21 = np.log1p(mkt).rolling(21).sum(); mv21 = mkt.rolling(21).std()
F['mkt_r21'] = pd.DataFrame(np.repeat(mr21.values[:, None], N, 1), index=dates, columns=R.columns)
F['mkt_vol21'] = pd.DataFrame(np.repeat(mv21.values[:, None], N, 1), index=dates, columns=R.columns)
FEATS = list(F)
# target: cross-sectionally demeaned log excess return over t+1..t+H
fwd = sum(lr.shift(-k) for k in range(1, H + 1))
valid = R.notna() & ind.notna()
for k in range(1, H + 1): valid &= ind.shift(-k).notna() | (np.arange(len(dates)) >= len(dates) - k)[:, None]
fwd = fwd.where(valid); tgt = fwd.sub(fwd.mean(1), axis=0)
fwd_raw = sum(R.fillna(0).shift(-k) for k in range(1, H + 1))   # simple-sum approx used only for portfolio P&L
def to_cs_rank(df):                       # per-date cross-sectional rank in [-0.5, 0.5]
    return df.rank(axis=1, pct=True) - 0.5

def build(align):
    Xs = []
    for f in FEATS:
        x = F[f].shift(-1) if align else F[f]   # align=1: feature stamped t actually contains information through t+1
        Xs.append(to_cs_rank(x).values if not f.startswith('mkt') else x.values)
    X = np.stack(Xs, -1)                     # D x N x K
    return X

def grid():
    G = [('ridge', {'alpha': a}) for a in [1.0, 100.0, 1e4]]
    G += [('lgbm', {'num_leaves': nl, 'n_estimators': ne}) for nl in [8, 32] for ne in [100, 300]]
    return G

def fit_predict(name, p, Xtr, ytr, Xte):
    if name == 'ridge':
        m = Ridge(alpha=p['alpha'])
    else:
        m = lgb.LGBMRegressor(num_leaves=p['num_leaves'], n_estimators=p['n_estimators'], learning_rate=0.05, min_child_samples=200,
                              subsample=0.5, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=1)
    m.fit(Xtr, ytr); return m.predict(Xte)

def ic_score(y, p, d_idx):
    df = pd.DataFrame({'y': y, 'p': p, 'd': d_idx})
    g = df.groupby('d')
    df['ry'] = g.y.rank(); df['rp'] = g.p.rank()
    g = df.groupby('d')
    df['ry'] -= g.ry.transform('mean'); df['rp'] -= g.rp.transform('mean')
    df['xy'] = df.ry * df.rp; df['xx'] = df.ry ** 2; df['yy'] = df.rp ** 2
    s = df.groupby('d')[['xy', 'xx', 'yy']].sum()
    c = s.xy / np.sqrt(s.xx * s.yy)
    return np.nanmean(c.values)

def run_config(align, entity, fsel):
    X = build(align)                          # D x N x K
    Y = tgt.values; D = len(dates)
    yrs = dates.year.values
    didx = np.repeat(np.arange(D)[:, None], N, 1); eidx = np.repeat(np.arange(N)[None, :], D, 0)
    ok = np.isfinite(X).all(-1) & np.isfinite(Y)
    # full-sample entity statistic (leaky) and full-sample feature IC (leaky)
    ent_full = np.nanmean(np.where(ok, Y, np.nan), axis=0)
    def feat_ic(mask):
        ics = []
        for k in range(X.shape[2]):
            a = X[..., k][mask]; b = Y[mask]
            ics.append(abs(spearmanr(a, b)[0]))
        return np.array(ics)
    ic_full = feat_ic(ok)
    G = grid(); test_years = [y for y in range(OOS_START, yrs.max() + 1)]
    reb = np.zeros(D, bool); first = np.where(yrs >= OOS_START)[0][0]; reb[first::H] = True   # weekly rebalance days
    out_pred = {i: np.full((D, N), np.nan) for i in range(len(G))}
    val_ts = {i: [] for i in range(len(G))}; val_cv = {i: [] for i in range(len(G))}
    rng = np.random.default_rng(0)
    for Yr in test_years:
        tr_days = (yrs >= Yr - WIN_YEARS) & (yrs < Yr)
        last_tr = np.where(tr_days)[0][-1]
        tr_days[last_tr - H + 1:last_tr + 1] = False          # drop rows whose labels extend into the test year (standard purge at refit boundary)
        te_days = (yrs == Yr) & reb
        trm = ok & tr_days[:, None]; tem = ok & te_days[:, None]
        # entity feature
        if entity: ent = ent_full
        else: ent = np.nanmean(np.where(trm, Y, np.nan), axis=0)
        cols = np.argsort(-(ic_full if fsel else feat_ic(trm)))[:K_SEL]
        def design(mask, ent_vec):
            Z = X[mask][:, cols]
            return np.column_stack([Z, ent_vec[eidx[mask]]])
        Xtr, ytr = design(trm, ent), Y[trm]; Xte = design(tem, ent)
        # purged time-series validation: train on first (WIN-VAL) yrs, purge H days, validate on last VAL yrs
        vtr_days = (yrs >= Yr - WIN_YEARS) & (yrs < Yr - VAL_YEARS); vte_days = (yrs >= Yr - VAL_YEARS) & (yrs < Yr) & tr_days
        lv = np.where(vtr_days)[0][-1]; vtr_days[lv - H + 1:lv + 1] = False
        vtrm = ok & vtr_days[:, None]; vtem = ok & vte_days[:, None]
        ent_v = ent if entity else np.nanmean(np.where(vtrm, Y, np.nan), axis=0)
        Xvtr, yvtr = design(vtrm, ent_v), Y[vtrm]; Xvte, yvte = design(vtem, ent_v), Y[vtem]
        # shuffled 3-fold CV on the full training window (no purge, no embargo; overlapping labels leak across folds)
        fold = rng.integers(0, 3, size=len(ytr))
        dtr = didx[trm]; dvte = didx[vtem]
        sub = rng.random(len(yvte)) < 1.0
        for i, (name, p) in enumerate(G):
            out_pred[i][tem] = fit_predict(name, p, Xtr, ytr, Xte)
            pv = fit_predict(name, p, Xvtr, yvtr, Xvte)
            val_ts[i].append(ic_score(yvte, pv, dvte))
            cvs = []
            for f in range(3):
                pf = fit_predict(name, p, Xtr[fold != f], ytr[fold != f], Xtr[fold == f])
                cvs.append(ic_score(ytr[fold == f], pf, dtr[fold == f]))
            val_cv[i].append(np.mean(cvs))
        print(align, entity, fsel, Yr, flush=True)
    keep = reb & (yrs >= OOS_START)
    return dict(align=align, entity=entity, fsel=fsel, grid=G, dates=dates[keep], years=test_years,
                preds={i: v[keep] for i, v in out_pred.items()}, val_ts={i: np.array(v) for i, v in val_ts.items()},
                val_cv={i: np.array(v) for i, v in val_cv.items()})

if __name__ == '__main__':
    t0 = time.time()
    combos = list(itertools.product([0, 1], repeat=3))
    if os.environ.get('ONLY_NOALIGN'): combos = [c for c in combos if c[0] == 0]  # placebo extension: subtle channels only
    res = Parallel(n_jobs=NJ)(delayed(run_config)(*c) for c in combos)
    reb_dates = res[0]['dates']
    loc = dates.get_indexer(reb_dates)
    extra = dict(tgt=tgt.values[loc], fwd_raw=fwd_raw.values[loc], ok=np.isfinite(tgt.values[loc]),
                 mom=F['mom'].values[loc], r5=F['r5'].values[loc], columns=list(R.columns), mkt=mkt, R_index=dates)
    tag = 'real' if PLACEBO_SEED < 0 else f'placebo{PLACEBO_SEED}'
    pickle.dump({'res': res, 'extra': extra}, open(f'{OUT}/arenaB_{tag}.pkl', 'wb'))
    print('done', tag, round(time.time() - t0), 's')
