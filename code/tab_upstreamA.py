"""Table S.9: upstream placebo of Arena A. Usage: python3 code/tab_upstreamA.py results paper"""
import sys, pandas as pd
RES, PAP = sys.argv[1], sys.argv[2]; S = pd.read_csv(f'{RES}/arenaA_upstream_summary.csv').set_index(['fam', 'label']); E = pd.read_csv(f'{RES}/arenaA_upstream_hp_effect.csv').set_index('fam')
FN = {'ols': 'OLS', 'ridge': 'Ridge', 'lasso': 'Lasso', 'enet': 'Elastic net', 'pcr': 'PCR', 'lgbm': 'LightGBM', 'comb': 'Combination', 'best28': 'Best of grid (28)'}
def F(x, k=2): v = round(float(x), k); v = 0.0 if v == 0 else v; return f'{v:.{k}f}'
def c3(f, l): r = S.loc[(f, l)]; return f"{F(r.mean_r2)} & {F(100 * r.frac_r2_pos, 0)} & {F(100 * r.frac_cw_sig, 0)}"
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena A: upstream placebo, 100 permutations. The months of the market return are permuted, the price index and the three valuation ratios that contain it are rebuilt, and the filters are re-run. Mean $R^2_{OS}$ (\%), share of null worlds with a positive $R^2_{OS}$ (\%) and share in which the Clark--West test rejects at the 5\% level (\%). ``HP effect'' is the mean within-world change in $R^2_{OS}$ when the two-sided filter replaces the one-sided one, with its 5th and 95th percentiles.}\label{tab:upstreamA}",
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}lrrrrrrrrrrrrr@{}}\toprule',
     r' & \multicolumn{3}{c}{Clean} & \multicolumn{3}{c}{HP alone} & \multicolumn{3}{c}{FSEL and TUNE} & \multicolumn{3}{c}{HP, FSEL and TUNE} & HP effect\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}\cmidrule(l){14-14}',
     r'Model & Mean & $>0$ & CW & Mean & $>0$ & CW & Mean & $>0$ & CW & Mean & $>0$ & CW & Mean [5\%, 95\%]\\\midrule']
for f in FN: L.append(f"{FN[f]} & {c3(f, 'clean')} & {c3(f, 'HP')} & {c3(f, 'FSEL+TUNE')} & {c3(f, 'HP+FSEL+TUNE')} & {F(E.loc[f, 'mean_d_hp'])} [{F(E.loc[f, 'p05'])}, {F(E.loc[f, 'p95'])}]" + r'\\')
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']
open(f'{PAP}/tab_upstreamA.tex', 'w').write('\n'.join(L)); print('\n'.join(L[6:-3]))
