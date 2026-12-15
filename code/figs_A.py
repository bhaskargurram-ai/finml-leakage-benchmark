import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd, json, sys
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
# All figures are drawn at print width (6.5 in) with a minimum font size of 8 pt and saved as vector PDF.
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.linestyle': ':', 'grid.color': '#cccccc', 'axes.axisbelow': True})
RES, FIG = sys.argv[1], sys.argv[2]
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2']
NAMES = {'ols': 'OLS (6 screened)', 'ridge': 'Ridge', 'lasso': 'Lasso', 'enet': 'Elastic net', 'pcr': 'PCR', 'rf': 'Random forest', 'lgbm': 'LightGBM', 'mlp': 'MLP', 'comb': 'Combination', 'best': 'Best of grid (35)', 'best28': 'Best of grid (28)'}
# Fig 2: Shapley decomposition of R2 inflation
st = pd.read_csv(f'{RES}/arenaA_real_shapley_r2.csv'); CH = ['SCALE', 'PUB', 'HP', 'FSEL', 'TUNE']
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.9), gridspec_kw={'width_ratios': [1.15, 1]})
ax = axes[0]; y = np.arange(len(st))[::-1]
for k, (i, r) in enumerate(st.iterrows()):
    pos, neg = 0, 0
    for c, col in zip(CH, PAL):
        v = r[f'phi_{c}']
        if v >= 0: ax.barh(y[k], v, left=pos, color=col, height=0.62, edgecolor='white', linewidth=0.8); pos += v
        else: ax.barh(y[k], v, left=neg, color=col, height=0.62, edgecolor='white', linewidth=0.8); neg += v
    ax.plot(r.total, y[k], marker='D', color='black', ms=4, zorder=5)
ax.axvline(0, color='#444', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([NAMES[f] for f in st.fam])
ax.set_xlabel('Shapley contribution to $R^2_{OS}$ inflation (pp)'); ax.set_title('(a) Inflation by channel', loc='left', fontsize=8.5, weight='bold')
fig.legend(handles=[Patch(color=c, label=n) for n, c in zip(CH, PAL)] + [Line2D([], [], marker='D', color='black', ls='', label='Total')], ncol=6, loc='upper center', bbox_to_anchor=(0.5, 1.045), frameon=False, handletextpad=0.4, columnspacing=1.2)
ax = axes[1]
for k, (i, r) in enumerate(st.iterrows()):
    ax.plot([r.clean, r.all_leaks], [y[k], y[k]], color='#999', lw=1.2, zorder=1)
    ax.scatter(r.clean, y[k], color='white', edgecolor='#257de0', s=32, zorder=3, linewidth=1.5)
    ax.scatter(r.all_leaks, y[k], color='#f47230', s=32, zorder=3)
ax.axvline(0, color='#444', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([]); ax.set_xlabel('$R^2_{OS}$ (%), 1957–2024'); ax.set_xlim(-18.5, 5)
ax.set_title('(b) Clean (open) vs. all channels on (filled)', loc='left', fontsize=8.5, weight='bold')
plt.tight_layout(rect=(0, 0, 1, 0.97)); plt.savefig(f'{FIG}/fig2_arenaA_shapley.pdf', bbox_inches='tight'); plt.savefig(f'{FIG}/fig2_arenaA_shapley.png', dpi=200, bbox_inches='tight'); plt.close()
# Fig: regime profile, start date, fluctuation test
rg = pd.read_csv(f'{RES}/regimeA.csv')
fig = plt.figure(figsize=(6.5, 5.3)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1]); axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
ax = axes[0]; cols = ['recession', 'expansion', 'high_vol', 'low_vol', '1957-1989', '1990-2007', '2008-2024']
lab = ['Rec.', 'Exp.', 'High\nvol.', 'Low\nvol.', '’57–\n’89', '’90–\n’07', '’08–\n’24']
x = np.arange(len(cols)); w = 0.38
for j, (case, c, hatch) in enumerate([('clean', '#257de0', None), ('all_leaks', '#f47230', '//')]):
    v = rg[(rg.fam == 'comb') & (rg.case == case)][cols].values[0]
    ax.bar(x + (j - 0.5) * w, v, w, color=c, edgecolor='white', hatch=hatch, label={'clean': 'Clean', 'all_leaks': 'All channels on'}[case])
ax.axhline(0, color='#444', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel('$R^2_{OS}$ (%)')
ax.legend(frameon=False, loc='upper left', ncol=2, columnspacing=1.0, handlelength=1.2, borderaxespad=0.2); ax.set_ylim(-2.2, 7.4); ax.set_title('(a) Combination forecast by regime', loc='left', fontsize=8.5, weight='bold')
ws = pd.read_csv(f'{RES}/window_start_A.csv', index_col=0); ax = axes[1]
for f, c, m in [('comb', '#257de0', 'o'), ('ridge', '#00b894', 's'), ('pcr', '#6a4ce2', '^'), ('lgbm', '#f2a600', 'D')]:
    ax.plot(ws.index, ws[f], color=c, marker=m, ms=3, lw=1.3, markevery=4, label=NAMES[f])
ax.axhline(0, color='#444', lw=0.8); ax.set_xlabel('Out-of-sample start year (end 2024)'); ax.set_ylabel('$R^2_{OS}$ (%)')
ax.legend(frameon=False, ncol=2, loc='lower left'); ax.set_title('(b) Choice of start date (clean)', loc='left', fontsize=8.5, weight='bold')
gr = pd.read_csv(f'{RES}/gr_fluct_A.csv', index_col=0, parse_dates=True); cv = json.load(open(f'{RES}/gr_A.json'))['gr_cv_two_sided_5pct']; ax = axes[2]
for f, c in [('comb', '#257de0'), ('pcr', '#6a4ce2'), ('best', '#f47230')]:
    ax.plot(gr.index, gr[f], color=c, lw=1.2, label=NAMES[f])
for s in [cv, -cv]: ax.axhline(s, color='#c0392b', ls='--', lw=1)
ax.text(gr.index[-1], cv + 0.2, '5% critical value', color='#c0392b', ha='right'); ax.text(gr.index[-1], -cv - 0.2, '5% critical value', color='#c0392b', ha='right', va='top')
ax.axhline(0, color='#444', lw=0.8); ax.set_ylabel('Fluctuation statistic\n(120-month window)'); ax.set_ylim(-cv - 1.3, cv + 1.6)
ax.legend(frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.42, 1.0)); ax.set_title('(c) Giacomini–Rossi fluctuation statistic (clean)', loc='left', fontsize=8.5, weight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/fig4_arenaA_regimes.pdf', bbox_inches='tight'); plt.savefig(f'{FIG}/fig4_arenaA_regimes.png', dpi=200, bbox_inches='tight')
