"""Arena C: next-day return forecasts from a VMD decomposition of the log price index fed to an LSTM (and to ridge).
Channels (2^4 factorial):
  DECOMP  VMD fitted once on the full series (leaky) vs VMD refitted at every date on the trailing 256 days (clean)
  SCALE   features and target standardised with full-sample moments (leaky) vs training-window moments (clean)
  SHUF    validation block for early stopping and tuning drawn at random from the training window (leaky) vs its last 20% (clean)
  TUNE    grid point chosen by test-period R2 (leaky) vs validation loss at each refit (clean); applied in analyze_C.py
Usage: python3 code/arenaC.py data/proc results <series> [placebo_seed]
  series: 'Mkt' (market index) or a column of the 49-industry file. A placebo seed shuffles the order of the daily returns."""
import sys, os, pickle, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
PROC, OUT, SER = sys.argv[1], sys.argv[2], sys.argv[3]; SEED = int(sys.argv[4]) if len(sys.argv) > 4 else -1
K, W, LMAX, ALPHA = 5, 256, 20, 2000.0
TRAIN, VALFRAC, STEP_Y, T0, T1 = 2520, 0.2, 2, 2000, 2026
GRID = [('lstm', dict(h=h, L=L)) for h in (16, 32) for L in (10, 20)] + [('ridge', dict(alpha=a, L=20)) for a in (1.0, 100.0, 10000.0)]
NJ = int(os.environ.get('NJ', 4)); NULL = os.environ.get('NULL', 'shuffle'); PTAG = 'signnull' if NULL == 'sign' else 'placebo'

def load():
    ff = pd.read_pickle(f'{PROC}/ff3_daily.pkl').loc['1988-01-01':]
    if SER == 'Mkt': r = np.log1p(ff['Mkt-RF'] + ff['RF'])
    else: r = np.log1p(pd.read_pickle(f'{PROC}/ind49_daily.pkl').loc['1988-01-01':, SER])
    r = r.dropna(); r = r.iloc[:len(r) // 2 * 2]
    if SEED >= 0 and NULL == 'sign':   # null world that keeps volatility clustering: sizes stay in order, signs are shuffled
        r = pd.Series(np.abs(r.values) * np.random.default_rng(2000 + SEED).permutation(np.sign(r.values)), index=r.index)
    elif SEED >= 0: r = pd.Series(np.random.default_rng(1000 + SEED).permutation(r.values), index=r.index)   # null world: no time-series structure
    return r

def vmd(x):
    from vmdpy import VMD
    u, _, _ = VMD(x - x[0], ALPHA, 0., K, 0, 1, 1e-7); return u            # (K, len)

def causal_chunk(p, ts):
    out = np.empty((len(ts), LMAX, K), np.float32)
    for j, t in enumerate(ts):
        u = vmd(p[t - W + 1:t + 1]); d = np.diff(u, axis=1)                 # modes from data up to t only
        out[j] = d[:, -LMAX:].T
    return out

def features(r):
    p = np.cumsum(r.values); N = len(p); tag = f'{SER}_{"real" if SEED < 0 else PTAG + str(SEED)}'
    cache = f'{OUT}/arenaC_feat_{tag}.npz'
    if os.path.exists(cache): z = np.load(cache); return z['XC'], z['XF']
    ts = np.arange(W - 1, N); chunks = np.array_split(ts, NJ * 8)
    XC = np.full((N, LMAX, K), np.nan, np.float32)
    XC[W - 1:] = np.concatenate(Parallel(n_jobs=NJ)(delayed(causal_chunk)(p, c) for c in chunks))
    uf = vmd(p); dF = np.diff(uf, axis=1, prepend=uf[:, :1]).T.astype(np.float32)   # (N, K) from the full-sample decomposition
    XF = np.full((N, LMAX, K), np.nan, np.float32)
    for t in range(LMAX - 1, N): XF[t] = dF[t - LMAX + 1:t + 1]
    np.savez_compressed(cache, XC=XC, XF=XF); return XC, XF

def fit_task(X, y, tr, va, te, name, par, seed, mu, sd, ymu, ysd):
    """Returns (validation MSE in standardised units, test predictions in return units)."""
    L = par['L']; Z = (X[:, -L:, :] - mu) / sd; yz = (y - ymu) / ysd
    if name == 'ridge':
        from sklearn.linear_model import Ridge
        F = Z.reshape(len(Z), -1); m = Ridge(alpha=par['alpha']).fit(F[tr], yz[tr]); v = float(np.mean((m.predict(F[va]) - yz[va]) ** 2))
        m = Ridge(alpha=par['alpha']).fit(F[np.r_[tr, va]], yz[np.r_[tr, va]]); return v, m.predict(F[te]) * ysd + ymu
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed)
    class Net(nn.Module):
        def __init__(s): super().__init__(); s.l = nn.LSTM(K, par['h'], batch_first=True); s.o = nn.Linear(par['h'], 1)
        def forward(s, x): return s.o(s.l(x)[0][:, -1]).squeeze(-1)
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt = torch.tensor(Z[tr]), torch.tensor(yz[tr], dtype=torch.float32); Xv, yv = torch.tensor(Z[va]), torch.tensor(yz[va], dtype=torch.float32)
    g = torch.Generator().manual_seed(seed); best, state, bad = np.inf, None, 0
    for ep in range(30):
        net.train(); perm = torch.randperm(len(Xt), generator=g)
        for b in range(0, len(Xt), 64):
            i = perm[b:b + 64]; opt.zero_grad(); loss = ((net(Xt[i]) - yt[i]) ** 2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = float(((net(Xv) - yv) ** 2).mean())
        if v < best - 1e-6: best, bad, state = v, 0, {k: w.clone() for k, w in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 5: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): pr = net(torch.tensor(Z[te])).numpy()
    return best, pr * ysd + ymu

if __name__ == '__main__':
    t0 = time.time(); r = load(); XC, XF = features(r); print('features', round(time.time() - t0), 's', flush=True)
    idx = r.index; N = len(r); y = np.r_[r.values[1:], np.nan].astype(np.float64)          # y[t] = return of day t+1
    yrs = idx.year.values; ok = np.arange(N) >= W + LMAX; full = ok & (np.arange(N) < N - 1)
    blocks = []
    for Y in range(T0, T1 + 1, STEP_Y):
        te = np.where(ok & (yrs >= Y) & (yrs < Y + STEP_Y) & (np.arange(N) < N - 1))[0]
        if len(te) == 0: continue
        tr_all = np.arange(te[0] - 1 - TRAIN, te[0] - 1)                                   # targets end before the test block starts
        blocks.append((Y, tr_all, te))
    tasks = []
    for dec in (0, 1):
        X = XF if dec else XC
        for sc in (0, 1):
            for bi, (Y, tr_all, te) in enumerate(blocks):
                ref = np.where(full)[0] if sc else tr_all
                for sh in (0, 1):
                    nv = int(VALFRAC * len(tr_all))
                    if sh: pm = np.random.default_rng(bi).permutation(len(tr_all)); va = np.sort(tr_all[pm[:nv]]); tr = np.sort(tr_all[pm[nv:]])
                    else: tr, va = tr_all[:-nv], tr_all[-nv:]
                    for gi, (name, par) in enumerate(GRID):
                        L = par['L']; mu = X[ref][:, -L:, :].reshape(-1, K).mean(0); sd = X[ref][:, -L:, :].reshape(-1, K).std(0) + 1e-12
                        tasks.append(((dec, sc, sh, gi, bi), delayed(fit_task)(X, y, tr, va, te, name, par, 100 * gi + bi, mu, sd, y[ref].mean(), y[ref].std())))
    res = Parallel(n_jobs=NJ)(t for _, t in tasks)
    preds = {}; val = {}
    for (key, _), (v, pr) in zip(tasks, res):
        dec, sc, sh, gi, bi = key; te = blocks[bi][2]
        preds.setdefault((dec, sc, sh), np.full((len(GRID), N), np.nan))[gi, te] = pr
        val.setdefault((dec, sc, sh), np.full((len(GRID), len(blocks)), np.nan))[gi, bi] = v
    test = np.concatenate([b[2] for b in blocks]); bm = np.full(N, np.nan)
    for Y, tr_all, te in blocks: bm[te] = y[tr_all].mean()                                  # benchmark: training-window mean return
    tag = f'{SER}_{"real" if SEED < 0 else PTAG + str(SEED)}'
    out = dict(series=SER, seed=SEED, grid=GRID, dates=idx[test], y=y[test], bm=bm[test], block=np.concatenate([[bi] * len(b[2]) for bi, b in enumerate(blocks)]),
               preds={k: v[:, test] for k, v in preds.items()}, val=val, years=[b[0] for b in blocks])
    pickle.dump(out, open(f'{OUT}/arenaC_{tag}.pkl', 'wb')); print('done', tag, round(time.time() - t0), 's', flush=True)
