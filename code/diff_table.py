"""Numerical diff: results before the IJF revision (results/_pre_ijf) against the current result files."""
import pandas as pd, numpy as np, json
O, N = 'results/_pre_ijf', 'results'; rows = []
def add(item, old, new, why): rows.append(dict(item=item, old=old, new=new, reason=why))
f2 = lambda x: 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.2f}'
so, sn = [pd.read_csv(f'{d}/arenaA_real_shapley_r2.csv').set_index('fam') for d in (O, N)]
co, cn = [pd.read_csv(f'{d}/arenaA_real_shapley_cer.csv').set_index('fam') for d in (O, N)]
NM = {'ols': 'OLS', 'ridge': 'Ridge', 'lasso': 'Lasso', 'enet': 'Elastic net', 'pcr': 'PCR', 'rf': 'Random forest', 'lgbm': 'LightGBM', 'mlp': 'MLP', 'comb': 'Combination', 'best': 'Best of grid (35)', 'best28': 'Best of grid (28)'}
W = {'clean': 'LightGBM input fix (M13)', 'all_leaks': 'estimation-sample alignment of HP=1 runs', 'total': 'both'}
for fam in NM:
    for col, lab in [('clean', 'clean R2_OS'), ('all_leaks', 'all-on R2_OS'), ('total', 'inflation'), ('phi_SCALE', 'Shapley SCALE'), ('phi_PUB', 'Shapley PUB'), ('phi_HP', 'Shapley HP'), ('phi_FSEL', 'Shapley FSEL'), ('phi_TUNE', 'Shapley TUNE')]:
        o = so.loc[fam, col] if fam in so.index else None; n = sn.loc[fam, col]
        if o is None or abs(o - n) >= 0.005: add(f'Arena A {NM[fam]}: {lab}', f2(o), f2(n), 'new row' if o is None else ('LightGBM unstandardised inputs' if col == 'clean' else 'HP=1 estimation sample aligned to Dec 1931' + ('; LightGBM inputs' if fam in ('lgbm', 'best') else '')))
    for col, lab in [('clean', 'clean CER gain'), ('all_leaks', 'all-on CER gain')]:
        o = co.loc[fam, col] if fam in co.index else None; n = cn.loc[fam, col]
        if o is None or abs(o - n) >= 0.005: add(f'Arena A {NM[fam]}: {lab}', f2(o), f2(n), 'new row' if o is None else 'variance forecast without look-ahead (P2)' + ('' if col == 'clean' else '; sample alignment'))
bo, bn = [pd.read_csv(f'{d}/arenaA_bootstrap.csv') for d in (O, N)]
for fam in NM:
    for st in ['clean', 'all', 'total']:
        a = bo[(bo.fam == fam) & (bo.stat == st)]; b = bn[(bn.fam == fam) & (bn.stat == st)]
        if len(b): add(f'Arena A {NM[fam]}: 95% CI of {st}', f'[{a.lo.iloc[0]:.2f}, {a.hi.iloc[0]:.2f}]' if len(a) else 'n/a', f'[{b.lo.iloc[0]:.2f}, {b.hi.iloc[0]:.2f}]', 'recomputed; selection repeated inside each draw')
ro, rn = [pd.read_csv(f'{d}/regimeA.csv') for d in (O, N)]
for (_, a), (_, b) in zip(ro.iterrows(), rn.iterrows()):
    for c in ro.columns[2:-1]:
        if abs(a[c] - b[c]) >= 0.005: add(f'Arena A regimes {a.fam} {a.case}: {c}', f2(a[c]), f2(b[c]), 'sample alignment / LightGBM inputs')
po, pn = [pd.read_csv(f'{d}/arenaA_placebo_summary.csv').set_index(['fam', 'label']) for d in (O, N)]
for k in pn.index:
    if k not in po.index or k[0] == 'best28': continue
    for c, lab, sc in [('mean_r2', 'mean R2_OS', 1), ('frac_r2_pos', '% positive', 100), ('frac_cw_sig', '% CW reject', 100), ('p95_r2', '95th pct R2_OS', 1)]:
        o, n = sc * po.loc[k, c], sc * pn.loc[k, c]
        if abs(o - n) >= (0.005 if sc == 1 else 0.5): add(f'Arena A placebo {k[0]} {k[1]}: {lab}', f2(o) if sc == 1 else f'{o:.0f}', f2(n) if sc == 1 else f'{n:.0f}', 'sample alignment (HP on) / LightGBM inputs')
add('Audit: papers with at least one high-risk code (first pass)', '14 of 26 (54%)', '13 of 26 (50%)', 'earlier count not reproducible from the stored codes; now computed by code/audit_pass2.py')
add('Arena B: validation-score inflation wording', '"about sevenfold" / "six to seven"', '6.6x realised IC, 7.6x purged validation IC', 'computed from arenaB_real_valinflation.csv')
add('Arena B: ALIGN gross Sharpe range across regimes', '8.1 to 10.1', '8.0 to 10.1', 'rounding of 8.05 (m1)')
D = pd.DataFrame(rows); D.to_csv('results/numerical_changes.csv', index=False)
open('results/numerical_changes.md', 'w').write('| Item | Before | After | Reason |\n|---|---|---|---|\n' + '\n'.join(f'| {r.item} | {r.old} | {r.new} | {r.reason} |' for r in D.itertuples()) + '\n')
print(len(D), 'changes'); print(D.head(40).to_string())
