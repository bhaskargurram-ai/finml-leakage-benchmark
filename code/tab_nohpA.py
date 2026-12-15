"""Arena A: inflation with all five channels on and with the four non-HP channels on (HP off), with bootstrap intervals."""
import pandas as pd
D = pd.read_csv('results/arenaA_bootstrap.csv').set_index(['fam', 'stat']); C = pd.read_csv('results/arenaA_real_cells.csv')
NB = {'ols': 'OLS (6 screened)', 'ridge': 'Ridge', 'lasso': 'Lasso', 'enet': 'Elastic net', 'pcr': 'PCR', 'rf': 'Random forest', 'lgbm': 'LightGBM', 'mlp': 'MLP', 'comb': 'Combination', 'best': 'Best of grid (35)', 'best28': 'Best of grid (28)'}
def cell(bits): return C[(C.SCALE == bits[0]) & (C.PUB == bits[1]) & (C.HP == bits[2]) & (C.FSEL == bits[3]) & (C.TUNE == bits[4])].set_index('fam').r2
cl, nh, al = cell((0, 0, 0, 0, 0)), cell((1, 1, 0, 1, 1)), cell((1, 1, 1, 1, 1))
def F(x): v = round(float(x), 2); v = 0.0 if v == 0 else v; return f'{v:.2f}'
def ci(f, s): return f"[{F(D.loc[(f, s), 'lo'])}, {F(D.loc[(f, s), 'hi'])}]"
rows = [dict(fam=f, clean=cl[f], all5=al[f], d_all5=al[f] - cl[f], d_all5_lo=D.loc[(f, 'total'), 'lo'], d_all5_hi=D.loc[(f, 'total'), 'hi'], nohp=nh[f], d_nohp=nh[f] - cl[f],
             d_nohp_lo=D.loc[(f, 'total_nohp'), 'lo'], d_nohp_hi=D.loc[(f, 'total_nohp'), 'hi'], p_le0_nohp=D.loc[(f, 'total_nohp'), 'p_le0']) for f in NB]
pd.DataFrame(rows).to_csv('results/nohp_A.csv', index=False)
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena A: inflation with and without two-sided detrending. $R^2_{OS}$ (\%) and its change $\Delta$ from the clean configuration (percentage points) when all five channels are on and when the four other channels (SCALE, PUB, FSEL and TUNE) are on with HP off, with 95\% moving-block bootstrap intervals (12-month blocks, 2{,}000 draws; the test-set winner is re-selected inside each draw). $P(\Delta\le0)$ is the share of draws in which the four-channel configuration does not beat the clean one.}\label{tab:nohpA}",
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}lrrrlrrlr@{}}\toprule',
     r' & & \multicolumn{3}{c}{All five channels on} & \multicolumn{4}{c}{HP off, four other channels on}\\\cmidrule(lr){3-5}\cmidrule(l){6-9}',
     r'Model & Clean & $R^2_{OS}$ & $\Delta$ & 95\% CI & $R^2_{OS}$ & $\Delta$ & 95\% CI & $P(\Delta\le0)$\\\midrule']
for f in NB:
    L.append(f"{NB[f]} & {F(cl[f])} & {F(al[f])} & {F(al[f]-cl[f])} & {ci(f,'total')} & {F(nh[f])} & {F(nh[f]-cl[f])} & {ci(f,'total_nohp')} & {D.loc[(f,'total_nohp'),'p_le0']:.3f}" + r'\\' + (r'\midrule' if f == 'comb' else ''))
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']
open('paper/tab_nohpA.tex', 'w').write('\n'.join(L)); print('\n'.join(L[6:]))
