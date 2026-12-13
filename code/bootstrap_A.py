# Moving-block bootstrap (12-month blocks, 2,000 draws) for Arena A R2_OS, total inflation and Shapley contributions.
# Forecast series are held fixed (selection conditional), months are resampled jointly across configurations.
import sys, os, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from analyze_A import load, series, CH
from common import shapley
R = load(sys.argv[1]); OUT = sys.argv[2]; B, BL = 2000, 12
fams = ['ridge', 'lasso', 'enet', 'pcr', 'rf', 'lgbm', 'comb', 'best']
r0 = R[(0, 0, 0, 0)]; y, ha = r0['y'], r0['ha']; T = len(y)
rng = np.random.default_rng(7); nb = int(np.ceil(T / BL))
starts = rng.integers(0, T - BL + 1, size=(B, nb)); IDX = (starts[:, :, None] + np.arange(BL)).reshape(B, -1)[:, :T]
e_ha = (y - ha) ** 2; den = e_ha[IDX].sum(1)
rows = []
for fam in fams:
    v = {}
    for bits in itertools.product([0, 1], repeat=5):
        r = R[tuple(bits[:4])]; f, _ = series(r, fam, bits[4])
        assert np.allclose(r['y'], y)
        v[frozenset(i for i, b in enumerate(bits) if b)] = 100 * (1 - ((y - f) ** 2)[IDX].sum(1) / den)
    full, base = v[frozenset(range(5))], v[frozenset()]
    from math import factorial
    phis = []
    for i in range(5):
        acc = 0
        for S in [frozenset(c) for r_ in range(5) for c in itertools.combinations([j for j in range(5) if j != i], r_)]:
            acc = acc + factorial(len(S)) * factorial(4 - len(S)) / factorial(5) * (v[S | {i}] - v[S])
        phis.append(acc)
    stats = {'clean': base, 'all': full, 'total': full - base, **{f'phi_{c}': p for c, p in zip(CH, phis)}}
    for k, a in stats.items():
        rows.append(dict(fam=fam, stat=k, lo=np.percentile(a, 2.5), hi=np.percentile(a, 97.5), p_le0=(a <= 0).mean()))
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/arenaA_bootstrap.csv', index=False); print(D.round(2).to_string())
