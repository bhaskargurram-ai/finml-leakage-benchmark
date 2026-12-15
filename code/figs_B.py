import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates, numpy as np, pandas as pd, pickle, sys, json
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.linestyle': ':', 'grid.color': '#cccccc', 'axes.axisbelow': True})
RES, FIG = sys.argv[1], sys.argv[2]
PAL = {'ENTITY': '#f47230', 'FSEL': '#f2a600', 'CVSHUF': '#00b894', 'TUNE': '#6a4ce2'}
fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.9))
st = pd.read_csv(f'{RES}/arenaB_real_shapley4_sr_gross.csv'); ax = axes[0, 0]
names = {'ridge': 'Ridge', 'lgbm': 'LightGBM', 'best': 'Best of\ngrid'}; y = np.arange(len(st))[::-1]
for k, (_, r) in enumerate(st.iterrows()):
    pos = neg = 0
    for c, col in PAL.items():
        v = r[f'phi_{c}']
        if v >= 0: ax.barh(y[k], v, left=pos, color=col, height=0.55, edgecolor='white'); pos += v
        else: ax.barh(y[k], v, left=neg, color=col, height=0.55, edgecolor='white'); neg += v
    ax.plot(r.all4 - r.clean, y[k], 'D', color='black', ms=4.5)
ax.axvline(0, color='#444', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([names[f] for f in st.fam])
ax.legend(handles=[Patch(color=v, label=k) for k, v in PAL.items()] + [Line2D([], [], marker='D', color='black', ls='', label='Total')], ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.2), columnspacing=0.9, handletextpad=0.3)
ax.set_xlabel('Shapley contribution to gross Sharpe'); ax.set_title('(a) Subtle channels (ALIGN off)', loc='left', fontsize=8.5, weight='bold')
V = pd.read_csv(f'{RES}/arenaB_real_valinflation.csv'); ax = axes[0, 1]
lab = ['R1', 'R2', 'R3', 'G1', 'G2', 'G3', 'G4']; x = np.arange(len(V)); w = 0.27
ax.bar(x - w, V.val_ts, w, color='#257de0', label='Purged validation'); ax.bar(x, V.val_cv, w, color='#f47230', hatch='//', edgecolor='white', label='Shuffled 3-fold CV'); ax.bar(x + w, V.oos_ic, w, color='#7f7f7f', label='Out of sample')
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel('Mean daily rank IC (%)'); ax.legend(frameon=False, loc='upper left'); ax.set_title('(b) Validation versus realised IC', loc='left', fontsize=8.5, weight='bold')
S = pickle.load(open(f'{RES}/regimeB_series.pkl', 'rb')); dates = S['dates']; ax = axes[1, 0]
cols = {'Clean (best)': ('#257de0', 'Clean (best of grid)'), 'ENTITY+TUNE (LightGBM)': ('#f47230', 'ENTITY+TUNE (LightGBM)'), 'Momentum 12-1': ('#00b894', 'Momentum 12-1')}
for nm, (c, l) in cols.items():
    g, n = S['series'][nm]; ax.plot(dates, 100 * np.cumsum(n), color=c, lw=1.2, label=l)
ax.axhline(0, color='#444', lw=0.8); ax.set_ylabel('Cumulative net return (%)'); ax.set_xlim(pd.Timestamp('1990-06-30'), pd.Timestamp('2027-06-30'))
ax.xaxis.set_major_locator(mdates.YearLocator(base=10, month=1, day=1)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.12), ncol=1); ax.set_title('(c) Net of 10 bp costs, 1991–2026', loc='left', fontsize=8.5, weight='bold')
T = pd.read_csv(f'{RES}/regimeB.csv').set_index('strategy'); ax = axes[1, 1]
regs = ['recession', 'expansion', 'high_vix', 'low_vix', '1991-2007', '2008-2026']; rl = ['Rec.', 'Exp.', 'High\nVIX', 'Low\nVIX', '1991–\n2007', '2008–\n2026']
x = np.arange(len(regs)); w = 0.27
for j, (nm, c, h) in enumerate([('Clean (best)', '#257de0', None), ('ENTITY+TUNE (LightGBM)', '#f47230', '//'), ('Momentum 12-1', '#00b894', None)]):
    ax.bar(x + (j - 1) * w, T.loc[nm, regs], w, color=c, hatch=h, edgecolor='white')
ax.axhline(0, color='#444', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(rl); ax.set_ylabel('Annualised gross Sharpe ratio'); ax.text(0.5, -0.3, 'Same colours as (c)', transform=ax.transAxes, ha='center'); ax.set_title('(d) Gross Sharpe by regime', loc='left', fontsize=8.5, weight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/fig3_arenaB.pdf', bbox_inches='tight'); plt.savefig(f'{FIG}/fig3_arenaB.png', dpi=200, bbox_inches='tight')
print('ALIGN cumulative net return (sum of weekly returns, %):', round(100 * np.sum(S['series']['ALIGN (best)'][1])))
