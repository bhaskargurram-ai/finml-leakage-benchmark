"""Table S.8: matched-window control of Arena C. Usage: python3 code/tab_matchedC.py results paper"""
import sys, pandas as pd
RES, PAP = sys.argv[1], sys.argv[2]; M = pd.read_csv(f'{RES}/arenaC_matched.csv').set_index(['series', 'fam', 'arm'])
NM = {'Mkt': 'Market index', 'Agric': 'Agriculture', 'Hlth': 'Healthcare', 'Mach': 'Machinery', 'Util': 'Utilities', 'Trans': 'Transportation'}; FN = {'lstm': 'LSTM', 'ridge': 'Ridge'}
def F(x, k): v = round(float(x), k); v = 0.0 if v == 0 else v; return f'{v:.{k}f}'
def cell(s, f, a, k): r = M.loc[(s, f, a)]; return f"{F(r.r2, k)} & [{F(r.lo, k)}, {F(r.hi, k)}] & {F(r.hit, 1)}"
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena C: matched-window control. $R^2_{OS}$ (\%) with 95\% moving-block bootstrap intervals (21-day blocks, 2{,}000 draws) and hit rate (\%) when the decomposition is run on the 256 days ending at the forecast date (causal, the clean arm), on a 256-day window centred on the forecast date (127 days of look-ahead) and once on the full series, 1988--2026. All other channels are off.}\label{tab:matchedC}",
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}llrlrrlrrlr@{}}\toprule',
     r' & & \multicolumn{3}{c}{Causal, 256 days} & \multicolumn{3}{c}{Centred, 256 days} & \multicolumn{3}{c}{Full series}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}',
     r'Series & Model & $R^2_{OS}$ & 95\% CI & Hit & $R^2_{OS}$ & 95\% CI & Hit & $R^2_{OS}$ & 95\% CI & Hit\\\midrule']
for s in NM:
    for j, f in enumerate(FN): L.append(f"{NM[s] if j == 0 else ''} & {FN[f]} & {cell(s, f, 'causal_256', 2)} & {cell(s, f, 'centred_256', 1)} & {cell(s, f, 'full_series', 1)}" + r'\\')
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']
open(f'{PAP}/tab_matchedC.tex', 'w').write('\n'.join(L)); print('\n'.join(L[6:-3]))
