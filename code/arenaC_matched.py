"""Arena C matched-window control: a two-sided VMD on a 256-day window centred on the forecast date (127 days of look-ahead)
against the causal VMD on the 256 days ending at the forecast date. Window length is the same; only the look-ahead differs.
All other channels are off (training-window scaling, time-ordered validation, validation-loss selection).
Usage: python3 code/arenaC_matched.py data/proc results/arenaC <series>   -> results/arenaC/arenaC_matched_<series>.pkl"""
import sys, pickle, time, numpy as np
from joblib import Parallel, delayed
import arenaC as A
W, K, LMAX, NJ = A.W, A.K, A.LMAX, A.NJ; H = W // 2

def centred_chunk(p, ts):
    N = len(p); out = np.empty((len(ts), LMAX, K), np.float32)
    for j, t in enumerate(ts):
        s = min(t - H, N - W); c = t - s                                     # window [s, s+W); near the sample end it is the last W days
        d = np.diff(A.vmd(p[s:s + W]), axis=1); out[j] = d[:, c - LMAX:c].T  # changes of the modes on days t-19..t
    return out

if __name__ == '__main__':
    t0 = time.time(); r = A.load(); p = np.cumsum(r.values); N = len(p)
    ts = np.arange(W - 1, N); XM = np.full((N, LMAX, K), np.nan, np.float32)
    XM[W - 1:] = np.concatenate(Parallel(n_jobs=NJ)(delayed(centred_chunk)(p, c) for c in np.array_split(ts, NJ * 8)))
    idx = r.index; y = np.r_[r.values[1:], np.nan].astype(np.float64); yrs = idx.year.values; ok = np.arange(N) >= W + LMAX
    blocks = []
    for Y in range(A.T0, A.T1 + 1, A.STEP_Y):
        te = np.where(ok & (yrs >= Y) & (yrs < Y + A.STEP_Y) & (np.arange(N) < N - 1))[0]
        if len(te): blocks.append((Y, np.arange(te[0] - 1 - A.TRAIN, te[0] - 1), te))
    tasks = []
    for bi, (Y, tr_all, te) in enumerate(blocks):
        nv = int(A.VALFRAC * len(tr_all)); tr, va = tr_all[:-nv], tr_all[-nv:]
        for gi, (name, par) in enumerate(A.GRID):
            L = par['L']; mu = XM[tr_all][:, -L:, :].reshape(-1, K).mean(0); sd = XM[tr_all][:, -L:, :].reshape(-1, K).std(0) + 1e-12
            tasks.append(((gi, bi), delayed(A.fit_task)(XM, y, tr, va, te, name, par, 100 * gi + bi, mu, sd, y[tr_all].mean(), y[tr_all].std())))
    res = Parallel(n_jobs=NJ)(t for _, t in tasks)
    P = np.full((len(A.GRID), N), np.nan); V = np.full((len(A.GRID), len(blocks)), np.nan)
    for (k, _), (v, pr) in zip(tasks, res): P[k[0], blocks[k[1]][2]] = pr; V[k[0], k[1]] = v
    test = np.concatenate([b[2] for b in blocks])
    pickle.dump(dict(series=A.SER, preds=P[:, test], val=V, n_edge=int((test > N - 1 - (W - H - 1)).sum())), open(f'{A.OUT}/arenaC_matched_{A.SER}.pkl', 'wb'))
    print('done matched', A.SER, round(time.time() - t0), 's', flush=True)
