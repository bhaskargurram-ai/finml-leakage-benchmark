import pandas as pd, numpy as np, json, sys, os
def F(x, k=2): v = round(float(x), k); v = 0.0 if v == 0 else v; return f'{v:.{k}f}'
RES, OUT = sys.argv[1], sys.argv[2]
NAMES = {'ols': 'OLS (6 screened)', 'ridge': 'Ridge', 'lasso': 'Lasso', 'enet': 'Elastic net', 'pcr': 'PCR', 'rf': 'Random forest', 'lgbm': 'LightGBM', 'mlp': 'MLP', 'comb': 'Combination', 'best': 'Best of grid (35 points)', 'best28': 'Best of grid (28 points)'}
CH = ['SCALE', 'PUB', 'HP', 'FSEL', 'TUNE']
def star(p): return '^{***}' if p < 0.01 else ('^{**}' if p < 0.05 else ('^{*}' if p < 0.1 else ''))
d = pd.read_csv(f'{RES}/arenaA_real_cells.csv'); d['cfg'] = d[CH].astype(int).astype(str).agg(''.join, axis=1)
st = pd.read_csv(f'{RES}/arenaA_real_shapley_r2.csv').set_index('fam')
c0 = d[d.cfg == '00000'].set_index('fam'); c1 = d[d.cfg == '11111'].set_index('fam')
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena A: equity premium prediction, 1957--2024. $R^2_{OS}$ (\%) relative to the recursive historical average with \citet{clark2007} significance ($^{*}$, $^{**}$, $^{***}$: 10\%, 5\%, 1\%, one-sided; indicative only for the non-linear models, see Section~\ref{sec:resA}); CER is the annualised certainty-equivalent gain (\%) over the historical-average strategy for $\gamma=3$ (\ref{app:metrics}). Shapley columns attribute the change from the clean to the all-channels configuration to each channel (percentage points of $R^2_{OS}$); they sum to $\Delta$. ``Best of grid'' selects among all 35 grid points, or among the 28 points that exclude the random forest and the MLP (the grid used in the placebo runs). Entries are rounded independently, so differences and sums of rounded entries can deviate from the reported $\Delta$ by up to 0.02; the unrounded Shapley values sum to $\Delta$ exactly.}\label{tab:arenaA}",
     r'\begin{tabular}{@{}lrrrrrrrrrr@{}}\toprule', r' & \multicolumn{2}{c}{Clean} & \multicolumn{2}{c}{All channels on} & & \multicolumn{5}{c}{Shapley decomposition of $\Delta R^2_{OS}$}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){7-11}',
     r'Model & $R^2_{OS}$ & CER & $R^2_{OS}$ & CER & $\Delta$ & SCALE & PUB & HP & FSEL & TUNE\\\midrule']
for f in NAMES:
    a, b, s = c0.loc[f], c1.loc[f], st.loc[f]
    L.append(f"{NAMES[f]} & ${F(a.r2)}{star(a.cw_p)}$ & {F(a.cer)} & ${F(b.r2)}{star(b.cw_p)}$ & {F(b.cer)} & {F(s.total)} & " + ' & '.join(F(s['phi_'+c]) for c in CH) + r'\\')
    if f == 'comb': L.append(r'\midrule')
L += [r'\bottomrule\end{tabular}\end{table}']
open(f'{OUT}/tab_arenaA.tex', 'w').write('\n'.join(L))
# regime table A
rg = pd.read_csv(f'{RES}/regimeA.csv')
cols = ['full', 'recession', 'expansion', 'high_vol', 'low_vol', '1957-1989', '1990-2007', '2008-2024']
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Regime signatures in Arena A. $R^2_{OS}$ (\%) by NBER recession and expansion months, by lagged stock-variance tercile (high = top tercile), and by era, for the clean configuration and with all five channels on. ``Top 5\%'' is the share of the cumulative squared-error gain over the historical average earned in the best 5\% of months; values above 100\% mean the remaining 95\% of months lose to the benchmark on net. A dash means that the cumulative gain is negative.}\label{tab:regimeA}",
     r'\begin{tabular}{@{}llrrrrrrrrr@{}}\toprule', r'Model & Config. & Full & Rec. & Exp. & High vol & Low vol & 1957--89 & 1990--07 & 2008--24 & Top 5\%\\\midrule']
for f in ['comb', 'ridge', 'lasso', 'pcr', 'rf', 'lgbm', 'best']:
    for case, lab in [('clean', 'Clean'), ('all_leaks', 'All on')]:
        r = rg[(rg.fam == f) & (rg.case == case)].iloc[0]
        sh = '---' if not np.isfinite(r.share_gain_top5pct) else f"{100*r.share_gain_top5pct:.0f}"
        L.append((NAMES[f].split(' (')[0] if case == 'clean' else '') + f" & {lab} & " + ' & '.join(F(r[c]) for c in cols) + f" & {sh}" + r'\\')
L += [r'\bottomrule\end{tabular}\end{table}']
open(f'{OUT}/tab_regimeA.tex', 'w').write('\n'.join(L))
print('ok')
# solo vs Shapley table (Arena A)
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena A: solo effects versus Shapley contributions (percentage points of $R^2_{OS}$). The solo effect switches one channel on with all others off; the Shapley value averages the channel's marginal effect over all combinations of the other channels. Differences indicate interactions.}\label{tab:solo}",
     r'\begin{tabular}{@{}l' + 'rr' * 5 + r'@{}}\toprule', ' & ' + ' & '.join(r'\multicolumn{2}{c}{' + c + '}' for c in CH) + r'\\',
     ''.join(r'\cmidrule(lr){%d-%d}' % (2 + 2 * i, 3 + 2 * i) for i in range(5)), 'Model' + ' & Solo & Shap.' * 5 + r'\\\midrule']
for f in NAMES:
    s = st.loc[f]; L.append(NAMES[f] + ' & ' + ' & '.join(F(s['solo_' + c]) + ' & ' + F(s['phi_' + c]) for c in CH) + r'\\')
L += [r'\bottomrule\end{tabular}\end{table}']
open(f'{OUT}/tab_soloA.tex', 'w').write('\n'.join(L))
# ---------------- Arena B tables ----------------
NB = {'ridge': 'Ridge', 'lgbm': 'LightGBM', 'best': 'Best of grid'}
CB = ['ALIGN', 'ENTITY', 'FSEL', 'CVSHUF', 'TUNE']
b = pd.read_csv(f'{RES}/arenaB_real_cells.csv'); b['cfg'] = b[CB].astype(int).astype(str).agg(''.join, axis=1)
bl = json.load(open(f'{RES}/arenaB_real_baselines.json'))
rc = pd.read_csv(f'{RES}/robustB_costs.csv').set_index('strategy'); rcn = {'momentum': 'Momentum 12-1', 'reversal': 'Reversal 5d'}
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena B: weekly long--short industry rotation, 49 Fama--French industries, 1991--2026. Annualised Sharpe ratios gross and net of 10\,bp one-way costs, mean daily cross-sectional rank IC (\%), and turnover, the mean weekly sum of absolute weight changes (gross exposure is two). ``Four subtle channels'' switches on ENTITY, FSEL, CVSHUF and TUNE with ALIGN off.}\label{tab:arenaB}",
     r'\begin{tabular}{@{}llrrrr@{}}\toprule', r'Model & Configuration & SR gross & SR net & IC & Turnover\\\midrule']
for f in NB:
    for cfg, lab in [('00000', 'Clean'), ('01111', 'Four subtle channels'), ('10000', 'ALIGN only'), ('11111', 'All five channels')]:
        r = b[(b.cfg == cfg) & (b.fam == f)].iloc[0]
        L.append((NB[f] if cfg == '00000' else '') + f' & {lab} & {F(r.sr_gross)} & {F(r.sr_net)} & {F(r.ic)} & ' + (F(r.turnover) if 'turnover' in r and np.isfinite(r.turnover) else '--') + r'\\')
    L.append(r'\midrule')
L.append(r'\multicolumn{6}{@{}l}{\emph{Non-ML baselines (no tuning)}}\\')
for k, lab in [('momentum', 'Industry momentum 12-1'), ('reversal', 'Short-term reversal (5 days)')]:
    L.append(f"{lab} & & {F(bl[k]['sr_gross'])} & {F(bl[k]['sr_net'])} & {F(bl[k]['ic'])} & {F(rc.loc[rcn[k], 'turnover'])}" + r'\\')
L += [r'\bottomrule\end{tabular}\end{table}']
open(f'{OUT}/tab_arenaB.tex', 'w').write('\n'.join(L))
s5 = pd.read_csv(f'{RES}/arenaB_real_shapley_sr_net.csv').set_index('fam')
s4g = pd.read_csv(f'{RES}/arenaB_real_shapley4_sr_gross.csv').set_index('fam')
s4i = pd.read_csv(f'{RES}/arenaB_real_shapley4_ic.csv').set_index('fam')
L = [r'\begin{table}[htbp]\centering\small', r'\caption{Arena B: solo effects versus Shapley contributions. Panel A decomposes the change in net Sharpe ratio from clean to all five channels. Panel B repeats the decomposition over the four subtle channels with ALIGN off, for the gross Sharpe ratio and the rank IC (percentage points).}\label{tab:soloB}',
     r'\begin{tabular}{@{}l' + 'rr' * 5 + r'@{}}\toprule', r'\multicolumn{11}{@{}l}{\emph{Panel A: net Sharpe ratio, five channels}}\\', ' & ' + ' & '.join(r'\multicolumn{2}{c}{' + c + '}' for c in CB) + r'\\',
     ''.join(r'\cmidrule(lr){%d-%d}' % (2 + 2 * i, 3 + 2 * i) for i in range(5)), 'Model' + ' & Solo & Shap.' * 5 + r'\\\midrule']
for f in NB:
    s = s5.loc[f]; L.append(NB[f] + ' & ' + ' & '.join(F(s['solo_' + c]) + ' & ' + F(s['phi_' + c]) for c in CB) + r'\\')
L += [r'\midrule', r'\multicolumn{11}{@{}l}{\emph{Panel B: ALIGN off, four channels}}\\', ' & & & ' + ' & '.join(r'\multicolumn{2}{c}{' + c + '}' for c in CB[1:]) + r'\\',
      ''.join(r'\cmidrule(lr){%d-%d}' % (4 + 2 * i, 5 + 2 * i) for i in range(4)), r'Model & Metric & Clean' + ' & Solo & Shap.' * 4 + r'\\\midrule']
for f in NB:
    for tb, met in [(s4g, 'SR gross'), (s4i, 'IC')]:
        s = tb.loc[f]; L.append((NB[f] if met == 'SR gross' else '') + f' & {met} & {F(s.clean)} & ' + ' & '.join(F(s['solo_' + c]) + ' & ' + F(s['phi_' + c]) for c in CB[1:]) + r'\\')
L += [r'\bottomrule\end{tabular}\end{table}']
open(f'{OUT}/tab_soloB.tex', 'w').write('\n'.join(L))
rb = pd.read_csv(f'{RES}/regimeB.csv')
cols = ['full_gross', 'full_net', 'recession', 'expansion', 'high_vix', 'low_vix', '1991-2007', '2008-2026']
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Regime signatures in Arena B. Annualised gross Sharpe ratios by NBER state, by VIX regime (high = days in the top tercile of the VIX close, 1991--2026) and by era. ``Full net'' is the full-sample Sharpe ratio net of 10\,bp one-way costs.}\label{tab:regimeB}",
     r'\begin{tabular}{@{}lrrrrrrrr@{}}\toprule', r'Strategy & Full & Full net & Rec. & Exp. & High VIX & Low VIX & 1991--07 & 2008--26\\\midrule']
for _, r in rb.iterrows():
    L.append(r.strategy + ' & ' + ' & '.join(F(r[c]) for c in cols) + r'\\')
L += [r'\bottomrule\end{tabular}\end{table}']
open(f'{OUT}/tab_regimeB.tex', 'w').write('\n'.join(L))
print('B ok')
