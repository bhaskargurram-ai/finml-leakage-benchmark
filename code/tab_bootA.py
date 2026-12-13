import pandas as pd
D = pd.read_csv('results/arenaA_bootstrap.csv').set_index(['fam', 'stat'])
C = pd.read_csv('results/arenaA_real_shapley_r2.csv').set_index('fam')
NB = {'ridge': 'Ridge', 'lasso': 'Lasso', 'enet': 'Elastic net', 'pcr': 'PCR', 'rf': 'Random forest', 'lgbm': 'LightGBM', 'comb': 'Combination', 'best': 'Best of grid'}
def F(x): v = round(float(x), 2); v = 0.0 if v == 0 else v; return f'{v:.2f}'
def ci(f, s): return f"[{F(D.loc[(f, s), 'lo'])}, {F(D.loc[(f, s), 'hi'])}]"
L = [r'\begin{table}[t]\centering\small', r'\caption{Arena A: sampling uncertainty. Point estimates of $R^2_{OS}$ (\%) and of the inflation $\Delta$ from the clean to the all-channels configuration, with 95\% moving-block bootstrap intervals (12-month blocks, 2{,}000 draws; months resampled jointly across configurations, forecasts held fixed). The last columns give the share of draws in which $\Delta\le 0$ and the bootstrap intervals of the two largest Shapley contributions.}\label{tab:bootA}',
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}lrlrlrlrll@{}}\toprule',
     r'Model & Clean & 95\% CI & All on & 95\% CI & $\Delta$ & 95\% CI & $P(\Delta\le0)$ & \multicolumn{2}{l}{Largest channels: $\phi$ [95\% CI]}\\\midrule']
for f in NB:
    c = C.loc[f]; ph = sorted(['SCALE', 'PUB', 'HP', 'FSEL', 'TUNE'], key=lambda k: -abs(c['phi_' + k]))[:2]
    L.append(f"{NB[f]} & {F(c.clean)} & {ci(f,'clean')} & {F(c.all_leaks)} & {ci(f,'all')} & {F(c.total)} & {ci(f,'total')} & {D.loc[(f,'total'),'p_le0']:.3f} & "
             + ' & '.join(f"{k} {F(c['phi_'+k])} {ci(f,'phi_'+k)}" for k in ph) + r'\\')
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']
open('paper/tab_bootA.tex', 'w').write('\n'.join(L)); print('\n'.join(L[5:]))
