import sys, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True})
RES, FIG = sys.argv[1], sys.argv[2]
CH = ['SCALE', 'PUB', 'HP', 'FSEL', 'TUNE']
pick = [('00000', 'Clean'), ('10000', 'SCALE'), ('01000', 'PUB'), ('00100', 'HP'), ('00010', 'FSEL'), ('00001', 'TUNE'), ('00011', 'FSEL+\nTUNE'), ('11111', 'All')]
P = pd.read_csv(f'{RES}/arenaA_placebo_cells.csv'); P['cfg'] = P[CH].astype(int).astype(str).agg(''.join, axis=1)
R = pd.read_csv(f'{RES}/arenaA_real_cells.csv'); R['cfg'] = R[CH].astype(int).astype(str).agg(''.join, axis=1)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
rng = np.random.default_rng(0)
for ax, fam, title in zip(axes, ['best', 'ridge'], ['(a) Best of 35 grid points', '(b) Ridge']):
    for i, (c, lab) in enumerate(pick):
        v = P[(P.cfg == c) & (P.fam == fam)].r2.values
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color='#9aa0a6', alpha=0.8, lw=0)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color='#257de0', lw=2, solid_capstyle='round')
        r = R[(R.cfg == c) & (R.fam == fam)].r2.values[0]
        ax.scatter(i, r, marker='D', s=26, color='#f47230', edgecolor='white', lw=0.8, zorder=5)
    ax.axhline(0, color='#555', lw=0.8); ax.set_xticks(range(len(pick))); ax.set_xticklabels([l for _, l in pick], fontsize=7.2)
    ax.set_title(title, loc='left', fontsize=9); ax.set_ylabel(r'$R^2_{OS}$ (%)')
axes[0].legend(handles=[Line2D([], [], marker='o', color='#9aa0a6', ls='', ms=4, label=f'Null world ({P.seed.nunique()} seeds)'), Line2D([], [], color='#257de0', lw=2, label='Null-world mean'),
               Line2D([], [], marker='D', color='#f47230', ls='', ms=5, label='Real data')], fontsize=7, loc='upper left', frameon=False)
plt.tight_layout(); plt.savefig(f'{FIG}/fig5_placebo.pdf', bbox_inches='tight'); plt.savefig(f'{FIG}/fig5_placebo.png', dpi=150, bbox_inches='tight')
