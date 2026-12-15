import pandas as pd
S = pd.read_csv('results/arenaA_placebo_summary.csv')
import glob; NSEED = pd.read_csv('results/arenaA_placebo_cells.csv').seed.nunique()
order = ['clean', 'SCALE', 'PUB', 'HP', 'FSEL', 'TUNE', 'FSEL+TUNE', 'all']
NB = {'ridge': 'Ridge', 'lasso': 'Lasso', 'enet': 'Elastic net', 'pcr': 'PCR', 'lgbm': 'LightGBM', 'comb': 'Combination', 'best': 'Best of grid'}
def F(x, k=2): v = round(float(x), k); v = 0.0 if v == 0 else v; return f'{v:.{k}f}'
L = [r'\begin{table}[htbp]\centering\small', r'\caption{Arena A placebo world: ' + str(NSEED) + r' random permutations of the target relative to the predictors. For each configuration: mean $R^2_{OS}$ (\%), share of null worlds with $R^2_{OS}>0$ (\%), and share in which the one-sided \citet{clark2007} test rejects at 5\% (\%). Under the null the last two should be near 0 and 5.}\label{tab:placeboA}',
     r'\begin{tabular}{@{}ll' + 'r' * 8 + r'@{}}\toprule', 'Model & Statistic & ' + ' & '.join(['Clean', 'SCALE', 'PUB', 'HP', 'FSEL', 'TUNE', 'FSEL+TUNE', 'All']) + r'\\\midrule']
for f in NB:
    s = S[S.fam == f].set_index('label')
    L.append(NB[f] + ' & Mean $R^2_{OS}$ & ' + ' & '.join(F(s.loc[o, 'mean_r2']) for o in order) + r'\\')
    L.append(' & \\% positive & ' + ' & '.join(f"{100*s.loc[o,'frac_r2_pos']:.0f}" for o in order) + r'\\')
    L.append(' & \\% CW reject & ' + ' & '.join(f"{100*s.loc[o,'frac_cw_sig']:.0f}" for o in order) + r'\\' + ('\\addlinespace' if f != 'best' else ''))
L += [r'\bottomrule\end{tabular}\end{table}']
open('paper/tab_placeboA.tex', 'w').write('\n'.join(L))
