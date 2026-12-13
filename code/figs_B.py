import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd, pickle, sys, json
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.linestyle': ':', 'grid.color': '#cccccc', 'axes.axisbelow': True})
RES, FIG = sys.argv[1], sys.argv[2]
PAL = {'ENTITY': '#f47230', 'FSEL': '#f2a600', 'CVSHUF': '#00b894', 'TUNE': '#6a4ce2'}
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7))
# (a) Shapley of gross Sharpe on ALIGN=0 slice
st = pd.read_csv(f'{RES}/arenaB_real_shapley4_sr_gross.csv'); ax = axes[0, 0]
names = {'ridge': 'Ridge', 'lgbm': 'LightGBM', 'best': 'Best of all'}; y = np.arange(len(st))[::-1]
for k, (_, r) in enumerate(st.iterrows()):
    pos = neg = 0
    for c, col in PAL.items():
        v = r[f'phi_{c}']
        if v >= 0: ax.barh(y[k], v, left=pos, color=col, height=0.55, edgecolor='white'); pos += v
        else: ax.barh(y[k], v, left=neg, color=col, height=0.55, edgecolor='white'); neg += v
    ax.plot(r.all4 - r.clean, y[k], 'D', color='black', ms=5)
ax.axvline(0, color='#444', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([names[f] for f in st.fam])
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(color=v, label=k) for k, v in PAL.items()] + [Line2D([], [], marker='D', color='black', ls='', label='Total')], fontsize=7, ncol=1, frameon=True, framealpha=0.9, loc='lower right', columnspacing=0.8, handletextpad=0.3)
ax.set_xlabel('Shapley contribution to gross Sharpe (ALIGN off)'); ax.set_title('(a) Subtle channels: small effects', loc='left', fontsize=9, weight='bold')
# (b) validation inflation
V = pd.read_csv(f'{RES}/arenaB_real_valinflation.csv'); ax = axes[0, 1]
lab = ['R 1', 'R 1e2', 'R 1e4', 'G 8/100', 'G 8/300', 'G 32/100', 'G 32/300']; x = np.arange(len(V)); w = 0.27
ax.bar(x - w, V.val_ts, w, color='#257de0', label='Purged time-series validation')
ax.bar(x, V.val_cv, w, color='#f47230', hatch='//', edgecolor='white', label='Shuffled 3-fold CV')
ax.bar(x + w, V.oos_ic, w, color='#7f7f7f', label='Realised out-of-sample')
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7.5); ax.set_ylabel('Mean daily rank IC (%)')
ax.legend(fontsize=7, frameon=False, loc='upper left'); ax.set_title('(b) Shuffled CV overstates skill of complex models', loc='left', fontsize=9, weight='bold')
ax.text(0.02, 0.76, 'R = ridge (penalty)\nG = LightGBM (leaves/trees)', transform=ax.transAxes, ha='left', va='top', fontsize=6.8, color='#555')
# (c) cumulative log gross returns
S = pickle.load(open(f'{RES}/regimeB_series.pkl', 'rb')); dates = S['dates']; ax = axes[1, 0]
cols = {'Clean (best)': '#257de0', 'ENTITY+TUNE (LightGBM)': '#f47230', 'Momentum 12-1': '#00b894'}
for nm, c in cols.items():
    g, n = S['series'][nm]; ax.plot(dates, 100 * np.cumsum(n), color=c, lw=1.3, label=nm)
al = 100 * np.sum(S['series']['ALIGN (best)'][1])
ax.text(0.02, 0.04, f'ALIGN (one-day misalignment), not shown:\ncumulative net return {al:,.0f}%', transform=ax.transAxes, fontsize=7, color='#6a4ce2')
ax.axhline(0, color='#444', lw=0.8); ax.set_ylabel('Cumulative net return (%, sum of weekly returns)')
ax.legend(fontsize=7, frameon=False, loc='upper left'); ax.set_title('(c) Net of 10 bp costs, 1991–2026', loc='left', fontsize=9, weight='bold')
# (d) regime Sharpe
T = pd.read_csv(f'{RES}/regimeB.csv').set_index('strategy'); ax = axes[1, 1]
regs = ['recession', 'expansion', 'high_vix', 'low_vix', '1991-2007', '2008-2026']; rl = ['Rec.', 'Exp.', 'High\nVIX', 'Low\nVIX', '1991–\n2007', '2008–\n2026']
x = np.arange(len(regs)); w = 0.27
for j, (nm, c, h) in enumerate([('Clean (best)', '#257de0', None), ('ENTITY+TUNE (LightGBM)', '#f47230', '//'), ('Momentum 12-1', '#00b894', None)]):
    ax.bar(x + (j - 1) * w, T.loc[nm, regs], w, color=c, hatch=h, edgecolor='white', label=nm)
ax.axhline(0, color='#444', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(rl, fontsize=7.5); ax.set_ylabel('Annualised gross Sharpe ratio')
ax.set_ylim(-0.25, 1.6); ax.legend(fontsize=7, frameon=False, loc='upper left', ncol=1); ax.set_title('(d) Gross Sharpe by regime (ALIGN ≈ 8–10 everywhere)', loc='left', fontsize=9, weight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/fig3_arenaB.pdf', bbox_inches='tight'); plt.savefig(f'{FIG}/fig3_arenaB.png', dpi=150, bbox_inches='tight')
