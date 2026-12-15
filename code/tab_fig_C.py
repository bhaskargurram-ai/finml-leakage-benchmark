"""Arena C table and figure. Usage: python3 code/tab_fig_C.py results paper"""
import sys, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
RES, PAP = sys.argv[1], sys.argv[2]
S = pd.read_csv(f'{RES}/arenaC_shapley.csv'); B = pd.read_csv(f'{RES}/arenaC_bootstrap.csv').set_index(['series', 'fam', 'stat'])
NM = {'Mkt': 'Market index', 'Agric': 'Agriculture', 'Hlth': 'Healthcare', 'Mach': 'Machinery', 'Util': 'Utilities', 'Trans': 'Transportation'}; FN = {'lstm': 'LSTM', 'ridge': 'Ridge'}
def F(x, k=2): v = round(float(x), k); v = 0.0 if v == 0 else v; return f'{v:.{k}f}'
def ci(s, f, st, k=2): return f"[{F(B.loc[(s, f, st), 'lo'], k)}, {F(B.loc[(s, f, st), 'hi'], k)}]"
def get(s, f, met): return S[(S.series == s) & (S.fam == f) & (S.metric == met)].iloc[0]
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena C: next-day return forecasts from a VMD decomposition of the log price index, 2000--2026 (6{,}746 trading days). $R^2_{OS}$ (\%) relative to the training-window mean return, with 95\% moving-block bootstrap intervals (21-day blocks, 2{,}000 draws), and the share of days on which the sign of the forecast is correct (hit rate, \%). ``DECOMP alone'' runs the decomposition once on the full series and leaves the other three channels off; ``All four on'' switches on DECOMP, SCALE, SHUF and TUNE; ``DECOMP off'' keeps the causal trailing-window decomposition and switches on the other three; $\Delta$ is the change from the clean configuration.}\label{tab:arenaC}",
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}llrlrrlrlrr@{}}\toprule',
     r' & & \multicolumn{2}{c}{Clean} & DECOMP alone & \multicolumn{2}{c}{All four on} & \multicolumn{2}{c}{DECOMP off, three on} & \multicolumn{2}{c}{Hit rate}\\\cmidrule(lr){3-4}\cmidrule(lr){5-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}',
     r'Series & Model & $R^2_{OS}$ & 95\% CI & $R^2_{OS}$ & $R^2_{OS}$ & 95\% CI & $\Delta$ & 95\% CI & Clean & All on\\\midrule']
for s in NM:
    if s not in set(S.series): continue
    for j, f in enumerate(FN):
        r, h = get(s, f, 'r2'), get(s, f, 'hit')
        L.append(f"{NM[s] if j == 0 else ''} & {FN[f]} & {F(r.clean)} & {ci(s, f, 'clean')} & {F(r.clean + r.solo_DECOMP, 1)} & {F(r.all_on, 1)} & {ci(s, f, 'all_on', 1)} & {F(r.total_nodecomp)} & {ci(s, f, 'total_nodecomp')} & {F(h.clean, 1)} & {F(h.all_on, 1)}" + r'\\')
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']
open(f'{PAP}/tab_arenaC.tex', 'w').write('\n'.join(L)); print('\n'.join(L[6:]))
# figure
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True})
C = pd.read_csv(f'{RES}/arenaC_cells.csv'); C['cfg'] = C[['DECOMP', 'SCALE', 'SHUF', 'TUNE']].astype(str).agg(''.join, axis=1)
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axes[0]; ser = [s for s in NM if s in set(C.series)]; x = np.arange(len(ser)); w = 0.2
for k, (f, cfg, col, hatch, lab) in enumerate([('lstm', '0000', '#257de0', None, 'LSTM, clean'), ('lstm', '1111', '#f47230', None, 'LSTM, all four on'), ('ridge', '0000', '#257de0', '////', 'Ridge, clean'), ('ridge', '1111', '#f47230', '////', 'Ridge, all four on')]):
    v = [C[(C.series == s) & (C.fam == f) & (C.cfg == cfg)].hit.values[0] for s in ser]
    ax.bar(x + (k - 1.5) * w, v, w * 0.92, color=col, hatch=hatch, edgecolor='white', lw=0.5, label=lab)
ax.axhline(50, color='#444', lw=0.8); ax.set_ylim(40, 100); ax.set_xticks(x); ax.set_xticklabels([{'Mkt': 'Market', 'Agric': 'Agric.', 'Hlth': 'Health', 'Mach': 'Mach.', 'Util': 'Util.', 'Trans': 'Transp.'}[s] for s in ser])
ax.set_ylabel('Days with correct sign (%)'); ax.set_title('(a) Hit rate by series', loc='left', fontsize=8.5, weight='bold'); ax.legend(frameon=False, ncol=2, loc='upper left', columnspacing=1.0, handlelength=1.3)
ax = axes[1]
try:
    P = pd.read_csv(f'{RES}/arenaC_placebo_cells.csv'); P['cfg'] = P[['DECOMP', 'SCALE', 'SHUF', 'TUNE']].astype(str).agg(''.join, axis=1); rng = np.random.default_rng(0)
    pick = [('0000', 'Clean'), ('0111', 'Other\nthree'), ('1000', 'DECOMP'), ('1111', 'All four')]
    for i, (c, lab) in enumerate(pick):
        v = P[(P.cfg == c) & (P.fam == 'lstm')].hit.values; ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=9, color='#9aa0a6', alpha=0.85, lw=0)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color='#257de0', lw=2); ax.scatter(i, C[(C.series == 'Mkt') & (C.fam == 'lstm') & (C.cfg == c)].hit.values[0], marker='D', s=26, color='#f47230', edgecolor='white', lw=0.8, zorder=5)
    ax.axhline(50, color='#444', lw=0.8); ax.set_ylim(40, 100); ax.set_xticks(range(len(pick))); ax.set_xticklabels([l for _, l in pick]); ax.set_ylabel('Days with correct sign (%)')
    ax.legend(handles=[Line2D([], [], marker='o', color='#9aa0a6', ls='', ms=4, label=f'Null world ({P.seed.nunique()})'), Line2D([], [], color='#257de0', lw=2, label='Null mean'), Line2D([], [], marker='D', color='#f47230', ls='', ms=5, label='Real data')], loc='upper left', frameon=False)
except FileNotFoundError: pass
ax.set_title('(b) LSTM, market index: real and placebo', loc='left', fontsize=8.5, weight='bold')
plt.tight_layout(); plt.savefig(f'{PAP}/figs/fig6_arenaC.pdf', bbox_inches='tight')
