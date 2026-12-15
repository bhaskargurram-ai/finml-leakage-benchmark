"""Arena C analysis: cells, Shapley values, moving-block bootstrap (21-day blocks, 2,000 draws, test-set winner re-selected
inside each draw) and placebo summary. Usage: python3 code/analyze_C.py results/arenaC results"""
import sys, os, glob, pickle, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import shapley, clark_west
IN, OUT = sys.argv[1], sys.argv[2]; CH = ['DECOMP', 'SCALE', 'SHUF', 'TUNE']; FAM = ['lstm', 'ridge', 'best']; COST = 0.0005
def fidx(G, fam): return [i for i, g in enumerate(G) if fam == 'best' or g[0] == fam]
def r2(y, f, b): return 100 * (1 - ((y - f) ** 2).sum() / ((y - b) ** 2).sum())
def select(D, key, fam, tune):
    P, V, G, y, bm, blk = D['preds'][key], D['val'][key], D['grid'], D['y'], D['bm'], D['block']; idx = fidx(G, fam)
    if tune: return P[max(idx, key=lambda i: r2(y, P[i], bm))]
    out = np.empty(len(y))
    for b in range(V.shape[1]): m = blk == b; out[m] = P[min(idx, key=lambda i: V[i, b])][m]
    return out
def metrics(y, f, bm):
    pos = np.sign(f); g = pos * y; n = g - COST * np.abs(np.diff(pos, prepend=0)); t, p = clark_west(y, f, bm)
    return dict(r2=r2(y, f, bm), hit=100 * np.mean(np.sign(f) == np.sign(y)), sr_gross=np.sqrt(252) * g.mean() / g.std(ddof=1), sr_net=np.sqrt(252) * n.mean() / n.std(ddof=1), cw_p=p)
def cells(D):
    rows = []
    for bits in itertools.product([0, 1], repeat=4):
        for fam in FAM:
            f = select(D, bits[:3], fam, bits[3]); rows.append(dict(zip(CH, bits), fam=fam, **metrics(D['y'], f, D['bm'])))
    return pd.DataFrame(rows)
def shap(df, met):
    out = []
    for fam in FAM:
        s = df[df.fam == fam].set_index(CH)[met]; v = {frozenset(i for i, b in enumerate(bits) if b): s.loc[bits] for bits in itertools.product([0, 1], repeat=4)}
        phi = shapley(v, 4); base, full = v[frozenset()], v[frozenset(range(4))]
        out.append(dict(fam=fam, clean=base, all_on=full, total=full - base, nodecomp=v[frozenset([1, 2, 3])], total_nodecomp=v[frozenset([1, 2, 3])] - base,
                        **{f'phi_{c}': p for c, p in zip(CH, phi)}, **{f'solo_{c}': v[frozenset([i])] - base for i, c in enumerate(CH)}))
    return pd.DataFrame(out)
def bootstrap(D, B=2000, BL=21, seed=7):
    y, bm, G = D['y'], D['bm'], D['grid']; T = len(y); rng = np.random.default_rng(seed); nb = int(np.ceil(T / BL))
    IDX = (rng.integers(0, T - BL + 1, size=(B, nb))[:, :, None] + np.arange(BL)).reshape(B, -1)[:, :T]; den = ((y - bm) ** 2)[IDX].sum(1); rows = []
    R2B = {k: np.stack([100 * (1 - ((y - P[i]) ** 2)[IDX].sum(1) / den) for i in range(len(G))]) for k, P in D['preds'].items()}
    for fam in FAM:
        idx = fidx(G, fam); v = {}
        for bits in itertools.product([0, 1], repeat=4):
            S = frozenset(i for i, b in enumerate(bits) if b)
            v[S] = R2B[bits[:3]][idx].max(0) if bits[3] else 100 * (1 - ((y - select(D, bits[:3], fam, 0)) ** 2)[IDX].sum(1) / den)
        base, full, nod = v[frozenset()], v[frozenset(range(4))], v[frozenset([1, 2, 3])]
        for k, a in {'clean': base, 'all_on': full, 'total': full - base, 'nodecomp': nod, 'total_nodecomp': nod - base}.items():
            rows.append(dict(fam=fam, stat=k, lo=np.percentile(a, 2.5), hi=np.percentile(a, 97.5), p_le0=(a <= 0).mean()))
    return pd.DataFrame(rows)
if __name__ == '__main__':
    C, S, Bt = [], [], []
    for p in sorted(glob.glob(f'{IN}/arenaC_*_real.pkl')):
        D = pickle.load(open(p, 'rb')); df = cells(D); df.insert(0, 'series', D['series']); C.append(df)
        for met in ['r2', 'hit', 'sr_gross', 'sr_net']: s = shap(df, met); s.insert(0, 'metric', met); s.insert(0, 'series', D['series']); S.append(s)
        b = bootstrap(D); b.insert(0, 'series', D['series']); Bt.append(b)
    C = pd.concat(C); C.to_csv(f'{OUT}/arenaC_cells.csv', index=False); S = pd.concat(S); S.to_csv(f'{OUT}/arenaC_shapley.csv', index=False); pd.concat(Bt).to_csv(f'{OUT}/arenaC_bootstrap.csv', index=False)
    pd.set_option('display.width', 250); print(S[S.metric == 'r2'].round(2).to_string()); print(pd.concat(Bt).round(2).to_string())
    P = []
    for p in sorted(glob.glob(f'{IN}/arenaC_Mkt_placebo*.pkl')):
        D = pickle.load(open(p, 'rb')); df = cells(D); df.insert(0, 'seed', D['seed']); P.append(df)
    if P:
        P = pd.concat(P); P.to_csv(f'{OUT}/arenaC_placebo_cells.csv', index=False); P['cfg'] = P[CH].astype(str).agg(''.join, axis=1)
        g = P.groupby(['fam', 'cfg']); Q = pd.DataFrame({'n': g.r2.size(), 'mean_r2': g.r2.mean(), 'min_r2': g.r2.min(), 'max_r2': g.r2.max(), 'frac_pos': g.r2.apply(lambda x: (x > 0).mean()),
                                                        'frac_cw': g.cw_p.apply(lambda x: (x < 0.05).mean()), 'mean_hit': g.hit.mean(), 'mean_sr_gross': g.sr_gross.mean()}).reset_index()
        Q.to_csv(f'{OUT}/arenaC_placebo_summary.csv', index=False); print(Q.round(3).to_string())
