import pandas as pd
D = pd.read_csv('results/arenaA_bootstrap.csv').set_index(['fam', 'stat'])
C = pd.read_csv('results/arenaA_real_shapley_r2.csv').set_index('fam')
NB = {'ols': 'OLS (6 screened)', 'ridge': 'Ridge', 'lasso': 'Lasso', 'enet': 'Elastic net', 'pcr': 'PCR', 'rf': 'Random forest', 'lgbm': 'LightGBM', 'mlp': 'MLP', 'comb': 'Combination', 'best': 'Best of grid (35)', 'best28': 'Best of grid (28)'}
def F(x): v = round(float(x), 2); v = 0.0 if v == 0 else v; return f'{v:.2f}'
def ci(f, s): return f"[{F(D.loc[(f, s), 'lo'])}, {F(D.loc[(f, s), 'hi'])}]"
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena A: sampling uncertainty. Point estimates of $R^2_{OS}$ (\%) and of the inflation $\Delta$ from the clean to the all-channels configuration, with 95\% moving-block bootstrap intervals (12-month blocks, 2{,}000 draws; months resampled jointly across configurations). Validation-tuned forecasts are held fixed; whenever TUNE is on, the test-set winner is re-selected inside each bootstrap draw, so the intervals include the uncertainty of the selection step. $P(\Delta\le0)$ is the share of draws in which the all-channels configuration does not beat the clean one. The last three columns give the intervals of the Shapley contributions of HP, FSEL and TUNE.}\label{tab:bootA}",
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}lrlrlrlrlll@{}}\toprule',
     r' & \multicolumn{2}{c}{Clean} & \multicolumn{2}{c}{All channels on} & \multicolumn{3}{c}{Inflation $\Delta$} & \multicolumn{3}{c}{Shapley contribution, 95\% CI}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}',
     r'Model & $R^2_{OS}$ & 95\% CI & $R^2_{OS}$ & 95\% CI & $\Delta$ & 95\% CI & $P(\Delta\le0)$ & HP & FSEL & TUNE\\\midrule']
for f in NB:
    c = C.loc[f]
    L.append(f"{NB[f]} & {F(c.clean)} & {ci(f,'clean')} & {F(c.all_leaks)} & {ci(f,'all')} & {F(c.total)} & {ci(f,'total')} & {D.loc[(f,'total'),'p_le0']:.3f} & "
             + ' & '.join(ci(f, 'phi_' + k) for k in ['HP', 'FSEL', 'TUNE']) + r'\\' + (r'\midrule' if f == 'comb' else ''))
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']
open('paper/tab_bootA.tex', 'w').write('\n'.join(L)); print('\n'.join(L[6:]))
