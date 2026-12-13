import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd, json, sys
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.linestyle': ':', 'grid.color': '#cccccc', 'axes.axisbelow': True})
RES, FIG = sys.argv[1], sys.argv[2]
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2']
NAMES = {'ols': 'OLS', 'ridge': 'Ridge', 'lasso': 'Lasso', 'enet': 'Elastic net', 'pcr': 'PCR', 'rf': 'Random forest', 'lgbm': 'LightGBM', 'mlp': 'MLP', 'comb': 'Combination', 'best': 'Best of all'}
# Fig 2: Shapley decomposition of R2 inflation
st = pd.read_csv(f'{RES}/arenaA_real_shapley_r2.csv')
CH = ['SCALE', 'PUB', 'HP', 'FSEL', 'TUNE']
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axes[0]; y = np.arange(len(st))[::-1]
for k, (i, r) in enumerate(st.iterrows()):
    pos, neg = 0, 0
    for c, col in zip(CH, PAL):
        v = r[f'phi_{c}']
        if v >= 0: ax.barh(y[k], v, left=pos, color=col, height=0.62, edgecolor='white', linewidth=1); pos += v
        else: ax.barh(y[k], v, left=neg, color=col, height=0.62, edgecolor='white', linewidth=1); neg += v
    ax.plot(r.total, y[k], marker='D', color='black', ms=4.5, zorder=5)
ax.axvline(0, color='#444', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([NAMES[f] for f in st.fam])
ax.set_xlabel('Shapley contribution to $R^2_{OS}$ inflation (pp)')
ax.set_title('(a) Where the inflation comes from', loc='left', fontsize=9, weight='bold')
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(color=c, label=n) for n, c in zip(CH, PAL)] + [Line2D([], [], marker='D', color='black', ls='', label='Total')], ncol=6, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.17), frameon=False, handletextpad=0.3, columnspacing=0.8)
ax = axes[1]
for k, (i, r) in enumerate(st.iterrows()):
    ax.plot([r.clean, r.all_leaks], [y[k], y[k]], color='#999', lw=1.2, zorder=1)
    ax.scatter(r.clean, y[k], color='white', edgecolor='#257de0', s=36, zorder=3, linewidth=1.5)
    ax.scatter(r.all_leaks, y[k], color='#f47230', s=36, zorder=3)
ax.axvline(0, color='#444', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([])
ax.set_xlabel('$R^2_{OS}$ (%), 1957–2024'); ax.set_xlim(-18.5, 5)
ax.set_title('(b) Clean (○) vs. all channels on (●)', loc='left', fontsize=9, weight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/fig2_arenaA_shapley.pdf', bbox_inches='tight'); plt.savefig(f'{FIG}/fig2_arenaA_shapley.png', dpi=150, bbox_inches='tight')
# Fig 4: regime signature + start date + GR
rg = pd.read_csv(f'{RES}/regimeA.csv')
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
ax = axes[0]; cols = ['recession', 'expansion', 'high_vol', 'low_vol', '1957-1989', '1990-2007', '2008-2024']
lab = ['Rec.', 'Exp.', 'Hi\nvol', 'Lo\nvol', '57–\n89', '90–\n07', '08–\n24']
x = np.arange(len(cols)); w = 0.38
for j, (case, c, hatch) in enumerate([('clean', '#257de0', None), ('all_leaks', '#f47230', '//')]):
    v = rg[(rg.fam == 'comb') & (rg.case == case)][cols].values[0]
    ax.bar(x + (j - 0.5) * w, v, w, color=c, edgecolor='white', hatch=hatch, label={'clean': 'Clean', 'all_leaks': 'All channels on'}[case])
ax.axhline(0, color='#444', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(lab, rotation=0, fontsize=7.5); ax.set_ylabel('$R^2_{OS}$ (%)')
ax.legend(fontsize=7, frameon=False, loc='lower left'); ax.set_ylim(-2.2, 4.8); ax.set_title('(a) Combination forecast by regime', loc='left', fontsize=9, weight='bold')
ws = pd.read_csv(f'{RES}/window_start_A.csv', index_col=0)
ax = axes[1]
for f, c, m in [('comb', '#257de0', 'o'), ('ridge', '#00b894', 's'), ('pcr', '#6a4ce2', '^'), ('lgbm', '#f2a600', 'D')]:
    ax.plot(ws.index, ws[f], color=c, marker=m, ms=3, lw=1.3, markevery=4, label=NAMES[f])
ax.axhline(0, color='#444', lw=0.8); ax.set_xlabel('Out-of-sample start year (end = 2024)'); ax.set_ylabel('$R^2_{OS}$ (%)')
ax.legend(fontsize=7, frameon=False, ncol=2); ax.set_title('(b) Choice of start date (clean)', loc='left', fontsize=9, weight='bold')
gr = pd.read_csv(f'{RES}/gr_fluct_A.csv', index_col=0, parse_dates=True); cv = json.load(open(f'{RES}/gr_A.json'))['gr_cv_two_sided_5pct']
ax = axes[2]
for f, c in [('comb', '#257de0'), ('pcr', '#6a4ce2'), ('best', '#f47230')]:
    ax.plot(gr.index, gr[f], color=c, lw=1.2, label=NAMES[f])
for s in [cv, -cv]: ax.axhline(s, color='#c0392b', ls='--', lw=1)
ax.text(gr.index[130], cv + 0.15, '5% critical value', fontsize=7, color='#c0392b')
ax.axhline(0, color='#444', lw=0.8); ax.set_ylabel('Fluctuation statistic (120-month window)')
ax.legend(fontsize=7, frameon=False, loc='lower left'); ax.set_title('(c) Giacomini–Rossi test (clean)', loc='left', fontsize=9, weight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/fig4_arenaA_regimes.pdf', bbox_inches='tight'); plt.savefig(f'{FIG}/fig4_arenaA_regimes.png', dpi=150, bbox_inches='tight')
